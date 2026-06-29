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
    """LightGBM 二分类排序器 — raw_score 推理跳过 sigmoid，支持 ONNX 导出 + Ensemble"""

    def __init__(self, params=None):
        self.params = params or LGB_PARAMS.copy()
        self.model = None      # 单模型 (向后兼容, 始终指向 models[0])
        self.models = []       # ensemble 模型列表
        self.feature_columns = None
        self._eval_result = {}
        self._onnx_session = None
        self._onnx_sessions = []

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

    def fit(self, train_df, valid_df=None, group_col="customer_id", n_models=1):
        """训练 LambdaRank 模型。n_models > 1 时训练 ensemble 平均。

        Parameters
        ----------
        group_col : str — 查询分组列。多窗口联合训练时传带周后缀的列名。
        n_models : int — ensemble 模型数 (不同 random_state)。
        """
        exclude = {"customer_id", "article_id", "label"} | DROPPED_FEATURES
        feat_cols = [c for c in train_df.columns if c not in exclude]
        self.feature_columns = feat_cols

        # ── 数据准备 (一次, 所有模型共享) ──
        train_df = train_df.sort(group_col)
        X_train = self._to_numpy(train_df, feat_cols)
        y_train = self._to_numpy(train_df, ["label"]).ravel()
        train_groups = train_df.group_by(group_col, maintain_order=True).len()["len"].to_list()
        del train_df

        has_valid = valid_df is not None
        if has_valid:
            valid_df = valid_df.sort(group_col)
            X_valid = self._to_numpy(valid_df, feat_cols)
            y_valid = self._to_numpy(valid_df, ["label"]).ravel()
            valid_groups = valid_df.group_by(group_col, maintain_order=True).len()["len"].to_list()
            del valid_df

        # ── 训练 N 个模型 (不同 seed) ──
        self.models = []
        base_seed = self.params.get("random_state", RANDOM_SEED)

        for m_idx in range(n_models):
            seed = base_seed + m_idx * 137
            params_i = {**self.params, "random_state": seed}

            dtrain = lgb.Dataset(
                X_train, label=y_train, group=train_groups, feature_name=feat_cols)

            if has_valid:
                dvalid = lgb.Dataset(
                    X_valid, label=y_valid, group=valid_groups, reference=dtrain)
                valid_sets = [dtrain, dvalid]
                valid_names = ["train", "valid"]
                callbacks = [
                    lgb.early_stopping(LGB_EARLY_STOPPING),
                    lgb.log_evaluation(period=50 if n_models == 1 else 0),
                ]
            else:
                valid_sets = [dtrain]
                valid_names = ["train"]
                callbacks = [lgb.log_evaluation(period=50 if n_models == 1 else 0)]

            if n_models > 1:
                print(f"  训练 model {m_idx+1}/{n_models} (seed={seed}) ...")

            model_i = lgb.train(
                params_i, dtrain,
                num_boost_round=LGB_NUM_ROUNDS,
                valid_sets=valid_sets,
                valid_names=valid_names,
                callbacks=callbacks,
            )
            self.models.append(model_i)

        self.model = self.models[0]
        self._onnx_session = None
        self._onnx_sessions = []

        if has_valid:
            valid_scores = self.models[0].best_score.get("valid", {})
            logger.info(f"LightGBM valid metric keys: {sorted(valid_scores.keys())}")
            self._eval_result = {"best_iteration": self.models[0].best_iteration}
            for key, value in valid_scores.items():
                self._eval_result[f"valid_{key}"] = value
        else:
            self._eval_result = {
                "best_iteration": self.models[0].best_iteration,
                "valid_map@12": float(self.models[0].best_score.get("train", {}).get("map@12", 0)),
            }
        return self._eval_result

    def predict_proba(self, X):
        """预测分数（raw_score 跳过 sigmoid）。ensemble 时取模型平均。"""
        if self._onnx_sessions:
            return self._predict_onnx(X)
        if not self.models:
            raise RuntimeError("模型尚未训练")
        cols = self.feature_columns
        X_arr = self._to_numpy(X, cols) if not isinstance(X, np.ndarray) else X

        if len(self.models) == 1:
            return self.models[0].predict(X_arr, raw_score=True, num_threads=-1)

        scores = np.zeros(len(X_arr), dtype=np.float64)
        for m in self.models:
            scores += m.predict(X_arr, raw_score=True, num_threads=-1)
        return scores / len(self.models)

    # ── ONNX 导入/导出 ──────────────────────────────────────

    def export_onnx(self, path, use_onnxmltools=True):
        """导出模型为 ONNX 格式。ensemble 时导出多个文件 (path_0.onnx, path_1.onnx, ...)

        Parameters
        ----------
        path : str — 输出 .onnx 文件路径（ensemble 时自动追加 _0, _1, ... 后缀）
        use_onnxmltools : bool — True 用 onnxmltools, False 用 hummingbird-ml
        """
        if not self.models:
            raise RuntimeError("模型尚未训练")

        n_features = len(self.feature_columns)
        base = str(path).replace(".onnx", "")

        for i, m in enumerate(self.models):
            if len(self.models) > 1:
                p = f"{base}_{i}.onnx"
            else:
                p = path

            if use_onnxmltools:
                try:
                    from onnxmltools import convert_lightgbm
                    from onnxconverter_common.data_types import FloatTensorType
                except ImportError:
                    raise ImportError(
                        "需要 onnxmltools + onnxconverter-common: pip install onnxmltools onnxconverter-common")
                initial_type = [("input", FloatTensorType([None, n_features]))]
                onnx_model = convert_lightgbm(
                    m, initial_types=initial_type, target_opset=12)
                with open(p, "wb") as f:
                    f.write(onnx_model.SerializeToString())
            else:
                try:
                    import hummingbird.ml as hml
                except ImportError:
                    raise ImportError("需要 hummingbird-ml: pip install hummingbird-ml")
                hml_model = hml.convert(m, "onnx", extra_config={"n_features": n_features})
                hml_model.save(p)

        logger.info(f"ONNX 模型已保存: {base}_*.onnx ({len(self.models)} 个)")

    def load_onnx(self, path):
        """加载 ONNX 模型。ensemble 时自动检测 path_0.onnx, path_1.onnx, ..."""
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("需要 onnxruntime: pip install onnxruntime")

        base = str(path).replace(".onnx", "")
        self._onnx_sessions = []

        # 检测 ensemble (_0, _1, ...) 或单模型
        p0 = f"{base}_0.onnx"
        if os.path.exists(p0):
            paths, i = [], 0
            while os.path.exists(f"{base}_{i}.onnx"):
                paths.append(f"{base}_{i}.onnx")
                i += 1
        elif os.path.exists(path):
            paths = [path]
        else:
            raise FileNotFoundError(f"ONNX 文件不存在: {p0} 或 {path}")

        for p in paths:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._onnx_sessions.append(ort.InferenceSession(p, sess_options=opts,
                                                              providers=['CPUExecutionProvider']))

        logger.info(f"ONNX 会话已加载: {len(self._onnx_sessions)} 个模型")

    def _predict_onnx(self, X):
        """ONNX 推理（内部使用）。ensemble 时并行跑多个 ONNX 会话取平均。"""
        cols = self.feature_columns
        X_arr = self._to_numpy(X, cols) if not isinstance(X, np.ndarray) else X
        if len(self._onnx_sessions) == 1:
            sess = self._onnx_sessions[0]
            input_name = sess.get_inputs()[0].name
            out_name = sess.get_outputs()[0].name
            return sess.run([out_name], {input_name: X_arr})[0].ravel()

        # 多模型 ensemble: 并行推理
        from concurrent.futures import ThreadPoolExecutor, as_completed
        scores = np.zeros(len(X_arr), dtype=np.float64)

        def _run_one(sess):
            input_name = sess.get_inputs()[0].name
            out_name = sess.get_outputs()[0].name
            return sess.run([out_name], {input_name: X_arr})[0].ravel()

        with ThreadPoolExecutor(max_workers=len(self._onnx_sessions)) as ex:
            futures = {ex.submit(_run_one, s): i for i, s in enumerate(self._onnx_sessions)}
            for fut in as_completed(futures):
                scores += fut.result()

        return scores / len(self._onnx_sessions)

    def unload_onnx(self):
        """释放 ONNX 会话，回退到 LightGBM 原生 predict"""
        self._onnx_session = None
        self._onnx_sessions = []

    # ── 持久化 ──────────────────────────────────────────────

    def save(self, path):
        """保存模型到文件。ensemble 时保存多个文件 (path_0, path_1, ...)"""
        if not self.models:
            raise RuntimeError("模型尚未训练")
        base = str(path).replace(".txt", "")
        for i, m in enumerate(self.models):
            p = f"{base}_{i}.txt" if len(self.models) > 1 else str(path)
            m.save_model(p)
        meta_path = str(path).replace(".txt", "_meta.json")
        with open(meta_path, "w") as f:
            json.dump({
                "feature_columns": self.feature_columns,
                "n_models": len(self.models),
            }, f)

    def load(self, path):
        """从文件加载模型。自动检测 ensemble (path_0, path_1, ...)"""
        base = str(path).replace(".txt", "")
        meta_path = str(path).replace(".txt", "_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            self.feature_columns = meta["feature_columns"]
            n_models = meta.get("n_models", 1)
        else:
            n_models = 1

        self.models = []
        for i in range(n_models):
            p = f"{base}_{i}.txt" if n_models > 1 else str(path)
            self.models.append(lgb.Booster(model_file=p))
        self.model = self.models[0]
        self._onnx_session = None
        self._onnx_sessions = []

        if not self.feature_columns:
            self.feature_columns = self.models[0].feature_name()
        return self

    def feature_importance(self):
        """返回特征重要性（Gain 排序，ensemble 取首模）"""
        if not self.models:
            raise RuntimeError("模型尚未训练")
        m = self.models[0]
        imp = m.feature_importance(importance_type="gain")
        names = m.feature_name()
        idx = np.argsort(imp)[::-1]
        return pl.DataFrame({
            "feature": [names[i] for i in idx],
            "gain": [imp[i] for i in idx],
        })
