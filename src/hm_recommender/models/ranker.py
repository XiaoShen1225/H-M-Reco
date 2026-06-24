"""
LightGBM 排序模型封装（ONNX 推理 + raw_score 加速）
"""
import json
import os
import warnings
import numpy as np
import polars as pl
import lightgbm as lgb
from ..config import LGB_PARAMS, LGB_NUM_ROUNDS, LGB_EARLY_STOPPING, RANDOM_SEED, DROPPED_FEATURES
from ..utils import get_logger

logger = get_logger(__name__)


class LGBMRanker:
    """LightGBM 二分类排序器 — raw_score 推理跳过 sigmoid，支持 ONNX 导出"""

    def __init__(self, params=None):
        self.params = params or LGB_PARAMS.copy()
        self.model = None
        self.feature_columns = None
        self._eval_result = {}
        self._onnx_session = None

    def _to_numpy(self, df, cols=None):
        """将 Polars/pandas DataFrame 转为 float32 numpy array（C-contiguous）"""
        if cols is None:
            cols = [c for c in df.columns]
        if isinstance(df, pl.DataFrame):
            return df.select(cols).cast(pl.Float32).to_numpy(order="c")
        if isinstance(df, np.ndarray):
            return df.astype(np.float32, order="c", copy=False)
        arr = df[cols].values if hasattr(df[cols], 'values') else np.array(df[cols])
        return arr.astype(np.float32, order="c")

    def fit(self, train_df, valid_df=None, group_col="customer_id"):
        """训练 LambdaRank 模型。valid_df 为 None 时不启用 early stopping。

        Parameters
        ----------
        group_col : str — 查询分组列。多窗口联合训练时传带周后缀的列名。
        """
        exclude = {"customer_id", "article_id", "label"} | DROPPED_FEATURES
        feat_cols = [c for c in train_df.columns if c not in exclude]
        self.feature_columns = feat_cols

        train_df = train_df.sort(group_col)

        X_train = self._to_numpy(train_df, feat_cols)
        y_train = self._to_numpy(train_df, ["label"]).ravel()
        train_groups = train_df.group_by(group_col, maintain_order=True).len()["len"].to_list()
        del train_df

        dtrain = lgb.Dataset(
            X_train, label=y_train, group=train_groups, feature_name=feat_cols)

        has_valid = valid_df is not None
        if has_valid:
            valid_df = valid_df.sort(group_col)
            X_valid = self._to_numpy(valid_df, feat_cols)
            y_valid = self._to_numpy(valid_df, ["label"]).ravel()
            valid_groups = valid_df.group_by(group_col, maintain_order=True).len()["len"].to_list()
            del valid_df
            dvalid = lgb.Dataset(
                X_valid, label=y_valid, group=valid_groups, reference=dtrain)
            valid_sets = [dtrain, dvalid]
            valid_names = ["train", "valid"]
            callbacks = [
                lgb.early_stopping(LGB_EARLY_STOPPING),
                lgb.log_evaluation(50),
            ]
        else:
            valid_sets = [dtrain]
            valid_names = ["train"]
            callbacks = [lgb.log_evaluation(50)]

        self.model = lgb.train(
            self.params,
            dtrain,
            num_boost_round=LGB_NUM_ROUNDS,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )

        self._onnx_session = None

        if has_valid:
            valid_scores = self.model.best_score["valid"]
            logger.info(f"LightGBM valid metric keys: {sorted(valid_scores.keys())}")
            self._eval_result = {"best_iteration": self.model.best_iteration}
            for key, value in valid_scores.items():
                self._eval_result[f"valid_{key}"] = value
        else:
            self._eval_result = {
                "best_iteration": self.model.best_iteration,
                "valid_map@12": float(self.model.best_score["train"].get("map@12", 0)),
            }
        return self._eval_result

    def predict_proba(self, X):
        """预测分数（raw_score 跳过 sigmoid，仅排序场景）"""
        if self._onnx_session is not None:
            return self._predict_onnx(X)
        if self.model is None:
            raise RuntimeError("模型尚未训练")
        cols = self.feature_columns
        X_arr = self._to_numpy(X, cols) if not isinstance(X, np.ndarray) else X
        return self.model.predict(X_arr, raw_score=True, num_threads=-1)

    # ── ONNX 导入/导出 ──────────────────────────────────────

    def export_onnx(self, path, use_onnxmltools=True):
        """导出模型为 ONNX 格式。

        Parameters
        ----------
        path : str — 输出 .onnx 文件路径
        use_onnxmltools : bool — True 用 onnxmltools, False 用 hummingbird-ml
        """
        if self.model is None:
            raise RuntimeError("模型尚未训练")

        n_features = len(self.feature_columns)

        if use_onnxmltools:
            try:
                from onnxmltools import convert_lightgbm
                from onnxconverter_common.data_types import FloatTensorType
            except ImportError:
                raise ImportError(
                    "需要 onnxmltools + onnxconverter-common: pip install onnxmltools onnxconverter-common")

            initial_type = [("input", FloatTensorType([None, n_features]))]
            onnx_model = convert_lightgbm(
                self.model, initial_types=initial_type,
                target_opset=12,
            )
            with open(path, "wb") as f:
                f.write(onnx_model.SerializeToString())
        else:
            try:
                import hummingbird.ml as hml
            except ImportError:
                raise ImportError("需要 hummingbird-ml: pip install hummingbird-ml")
            hml_model = hml.convert(self.model, "onnx", extra_config={"n_features": n_features})
            hml_model.save(path)

        logger.info(f"ONNX 模型已保存: {path} ({os.path.getsize(path)/1024:.0f} KB)")

    def load_onnx(self, path):
        """加载 ONNX 模型到 _onnx_session（predict_proba 自动使用）"""
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("需要 onnxruntime: pip install onnxruntime")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._onnx_session = ort.InferenceSession(path, sess_options=opts)
        logger.info(f"ONNX 会话已加载: {path}")

    def _predict_onnx(self, X):
        """ONNX 推理（内部使用）"""
        cols = self.feature_columns
        X_arr = self._to_numpy(X, cols) if not isinstance(X, np.ndarray) else X
        input_name = self._onnx_session.get_inputs()[0].name
        out_name = self._onnx_session.get_outputs()[0].name
        return self._onnx_session.run([out_name], {input_name: X_arr})[0].ravel()

    def unload_onnx(self):
        """释放 ONNX 会话，回退到 LightGBM 原生 predict"""
        self._onnx_session = None

    # ── 持久化 ──────────────────────────────────────────────

    def save(self, path):
        """保存模型到文件"""
        if self.model is None:
            raise RuntimeError("模型尚未训练")
        self.model.save_model(path)
        meta_path = str(path).replace(".txt", "_meta.json")
        with open(meta_path, "w") as f:
            json.dump({"feature_columns": self.feature_columns}, f)

    def load(self, path):
        """从文件加载模型"""
        self.model = lgb.Booster(model_file=path)
        self._onnx_session = None
        meta_path = str(path).replace(".txt", "_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            self.feature_columns = meta["feature_columns"]
        else:
            self.feature_columns = self.model.feature_name()
        return self

    def feature_importance(self):
        """返回特征重要性（Gain 排序）"""
        if self.model is None:
            raise RuntimeError("模型尚未训练")
        imp = self.model.feature_importance(importance_type="gain")
        names = self.model.feature_name()
        idx = np.argsort(imp)[::-1]
        return pl.DataFrame({
            "feature": [names[i] for i in idx],
            "gain": [imp[i] for i in idx],
        })
