"""
通道: Two-Tower 双塔召回模型

User Tower (用户特征 → embedding) + Item Tower (商品特征 → embedding)
InfoNCE 对比学习 + in-batch negatives，GPU 训练。
"""
import os as _os
import json as _json
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import polars as pl
from ..utils import get_logger

logger = get_logger(__name__)

from .base import AbstractRecallChannel


# ── 特征列定义 ──

# 用户侧: (列名, 是否 categorical, vocab_size)
# 仅使用 user_feat.parquet 直接有的列
_USER_FEATURES = [
    # categorical → embedding
    ("age_group_code", "cat", 8),
    ("fashion_news_frequency_code", "cat", 5),
    ("postal_region_clean_code", "cat", 105),
    # numerical → direct
    ("user_age", "num", 1),
    ("user_FN", "num", 1),
    ("user_Active", "num", 1),
    ("user_item_count", "num", 1),
    ("user_days_active", "num", 1),
    ("user_days_since_last", "num", 1),
    ("user_sales_7d", "num", 1),
    ("user_sales_30d", "num", 1),
    ("user_sales_60d", "num", 1),
    ("user_sales_90d", "num", 1),
    ("user_avg_interval", "num", 1),
    ("user_recency_score", "num", 1),
    ("user_activity_density", "num", 1),
]

# 商品侧: 仅使用 article_feat.parquet 直接有的列
_ITEM_FEATURES = [
    ("product_type_name_code", "cat", 133),
    ("index_group_name_code", "cat", 6),
    ("colour_group_name_code", "cat", 51),
    ("department_no_code", "cat", 300),
    ("garment_group_no_code", "cat", 22),
    ("product_group_name_code", "cat", 20),
    ("graphical_appearance_name_code", "cat", 31),
    ("perceived_colour_master_name_code", "cat", 22),
    ("section_no_code", "cat", 58),
    ("item_sales_7d", "num", 1),
    ("item_sales_14d", "num", 1),
    ("item_sales_30d", "num", 1),
    ("item_sales_60d", "num", 1),
    ("item_sales_90d", "num", 1),
    ("item_sales_count", "num", 1),
    ("item_unique_customers", "num", 1),
    ("item_days_since_last", "num", 1),
    ("item_active_span", "num", 1),
    ("item_rank_7d", "num", 1),
    ("item_rank_14d", "num", 1),
    ("item_rank_30d", "num", 1),
    ("keyword_match_count", "num", 1),
    ("desc_length", "num", 1),
    ("item_keyword_density", "num", 1),
]

EMBEDDING_DIM = 128
HIDDEN_DIM = 256


class TwoTowerModel(nn.Module):
    """双塔模型: User Tower + Item Tower → L2-normed embeddings"""

    def __init__(self, user_cat_sizes: dict[str, int], user_num_count: int,
                 item_cat_sizes: dict[str, int], item_num_count: int,
                 emb_dim=128, hidden=256):
        super().__init__()
        self.emb_dim = emb_dim

        # ── User Tower ──
        self.user_embeddings = nn.ModuleDict({
            name: nn.Embedding(vsize, emb_dim)
            for name, vsize in user_cat_sizes.items()
        })
        user_cat_dim = len(user_cat_sizes) * emb_dim
        user_in = user_cat_dim + user_num_count
        self.user_mlp = nn.Sequential(
            nn.Linear(user_in, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, emb_dim),
        )

        # ── Item Tower ──
        self.item_embeddings = nn.ModuleDict({
            name: nn.Embedding(vsize, emb_dim)
            for name, vsize in item_cat_sizes.items()
        })
        item_cat_dim = len(item_cat_sizes) * emb_dim
        item_in = item_cat_dim + item_num_count
        self.item_mlp = nn.Sequential(
            nn.Linear(item_in, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, emb_dim),
        )

    def forward_user(self, user_cat: dict[str, torch.Tensor],
                     user_num: torch.Tensor) -> torch.Tensor:
        parts = [self.user_embeddings[name](user_cat[name]) for name in self.user_embeddings]
        parts.append(user_num)
        x = torch.cat(parts, dim=-1)
        return F.normalize(self.user_mlp(x), dim=-1)

    def forward_item(self, item_cat: dict[str, torch.Tensor],
                     item_num: torch.Tensor) -> torch.Tensor:
        parts = [self.item_embeddings[name](item_cat[name]) for name in self.item_embeddings]
        parts.append(item_num)
        x = torch.cat(parts, dim=-1)
        return F.normalize(self.item_mlp(x), dim=-1)

    def forward(self, user_cat, user_num, item_cat, item_num):
        u = self.forward_user(user_cat, user_num)
        i = self.forward_item(item_cat, item_num)
        return u, i


def _build_feat_dict(feat_list, df, cat_sizes_out=None):
    """将 Polars DF 列拆分为 cat tensors 和 num tensor"""
    cat_names = [f[0] for f in feat_list if f[1] == "cat"]
    num_names = [f[0] for f in feat_list if f[1] == "num"]

    cat_dict = {}
    for name in cat_names:
        col = df[name].fill_null(0).cast(pl.Int32).to_numpy()
        cat_dict[name] = torch.tensor(col, dtype=torch.long)

    num_cols = []
    for name in num_names:
        col = df[name].fill_null(0).cast(pl.Float32).to_numpy()
        num_cols.append(col)
    num_tensor = torch.tensor(np.column_stack(num_cols) if num_cols else np.zeros((len(df), 0)),
                              dtype=torch.float32)

    if cat_sizes_out is not None:
        for name, vtype, vsize in feat_list:
            if vtype == "cat":
                cat_sizes_out[name] = vsize

    return cat_dict, num_tensor


class UserItemDataset(Dataset):
    """(user_id, article_id) 正样本对"""

    def __init__(self, pairs_df, user_df, item_df, user_id_map, item_id_map):
        self.user_ids = pairs_df["customer_id"].to_list()
        self.item_ids = pairs_df["article_id"].to_list()

        # 构建 user/item 特征 dict (保持 Polars 以便快速索引)
        self.user_df = user_df
        self.item_df = item_df
        # user_id → row index in user_df
        self.user_idx = {int(uid): i for i, uid in enumerate(user_df["customer_id"].to_list())}
        self.item_idx = {int(aid): i for i, aid in enumerate(item_df["article_id"].to_list())}

        # 预提取 numpy（针对存在的 user/item，用 get 回退）
        self._user_cat_names = [f[0] for f in _USER_FEATURES if f[1] == "cat"]
        self._user_num_names = [f[0] for f in _USER_FEATURES if f[1] == "num"]
        self._item_cat_names = [f[0] for f in _ITEM_FEATURES if f[1] == "cat"]
        self._item_num_names = [f[0] for f in _ITEM_FEATURES if f[1] == "num"]

        # 预存 numpy 数组用于快速 __getitem__
        self._user_cat_np = {}
        for n in self._user_cat_names:
            self._user_cat_np[n] = user_df[n].fill_null(0).cast(pl.Int32).to_numpy()
        self._user_num_np = {}
        for n in self._user_num_names:
            self._user_num_np[n] = user_df[n].fill_null(0).cast(pl.Float32).to_numpy()

        self._item_cat_np = {}
        for n in self._item_cat_names:
            self._item_cat_np[n] = item_df[n].fill_null(0).cast(pl.Int32).to_numpy()
        self._item_num_np = {}
        for n in self._item_num_names:
            self._item_num_np[n] = item_df[n].fill_null(0).cast(pl.Float32).to_numpy()

    def __len__(self):
        return len(self.user_ids)

    def __getitem__(self, idx):
        uid = str(self.user_ids[idx])
        aid = int(self.item_ids[idx])
        ui = self.user_idx.get(uid, 0)
        ii = self.item_idx.get(aid, 0)

        u_cat = {n: torch.tensor(self._user_cat_np[n][ui], dtype=torch.long)
                 for n in self._user_cat_names}
        u_num_np = np.array([self._user_num_np[n][ui] for n in self._user_num_names],
                            dtype=np.float32)
        i_cat = {n: torch.tensor(self._item_cat_np[n][ii], dtype=torch.long)
                 for n in self._item_cat_names}
        i_num_np = np.array([self._item_num_np[n][ii] for n in self._item_num_names],
                            dtype=np.float32)
        return u_cat, torch.tensor(u_num_np), i_cat, torch.tensor(i_num_np)


def collate_fn(batch):
    """将 batch 中的 dict 合并为 batched tensors"""
    B = len(batch)
    # user cat
    u_cat_batch = {}
    for key in batch[0][0]:
        u_cat_batch[key] = torch.stack([b[0][key] for b in batch])
    # user num
    u_num_batch = torch.stack([b[1] for b in batch])
    # item cat
    i_cat_batch = {}
    for key in batch[0][2]:
        i_cat_batch[key] = torch.stack([b[2][key] for b in batch])
    # item num
    i_num_batch = torch.stack([b[3] for b in batch])
    return u_cat_batch, u_num_batch, i_cat_batch, i_num_batch


def _log_norm(x):
    """safe log normalization"""
    return np.log1p(x) / np.log1p(x.max()) if x.max() > 0 else x


class TwoTowerRecall(AbstractRecallChannel):
    """双塔召回通道 — 训练 + 推理"""

    channel_name = "two_tower"

    def __init__(self, articles, history, user_feat_df=None, article_feat_df=None,
                 emb_dim=128, hidden=256, batch_size=4096, epochs=5, lr=1e-3,
                 temperature=0.07, weight_decay=1e-5, top_k=300, user_index=None,
                 device=None):
        self._emb_dim = emb_dim
        self._hidden = hidden
        self._batch_size = batch_size
        self._epochs = epochs
        self._lr = lr
        self._temperature = temperature
        self._weight_decay = weight_decay
        self._top_k = top_k
        self._user_index = user_index
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # 冷启动
        pop_counts = history["article_id"].value_counts()
        self._global_pop = [int(a) for a in pop_counts.head(300)["article_id"].to_list()]
        self._article_ids = np.array(articles["article_id"].to_list(), dtype=np.int32)

        self._model: TwoTowerModel | None = None
        self._item_embs: torch.Tensor | None = None  # (N_items, emb_dim)
        self._item_id_to_row: dict[int, int] = {}
        self._row_to_item_id: dict[int, int] = {}

        self._user_feat_df = user_feat_df
        self._article_feat_df = article_feat_df

        # 用户特征映射 (用于推理)
        self._user_id_to_row: dict[str, int] = {}
        self._user_cat_names = [f[0] for f in _USER_FEATURES if f[1] == "cat"]
        self._user_num_names = [f[0] for f in _USER_FEATURES if f[1] == "num"]
        self._item_cat_names = [f[0] for f in _ITEM_FEATURES if f[1] == "cat"]
        self._item_num_names = [f[0] for f in _ITEM_FEATURES if f[1] == "num"]

        # 预存 numpy（推理时用）
        if user_feat_df is not None:
            self._user_cat_np = {}
            for n in self._user_cat_names:
                self._user_cat_np[n] = user_feat_df[n].fill_null(0).cast(pl.Int32).to_numpy()
            self._user_num_np = {}
            for n in self._user_num_names:
                self._user_num_np[n] = user_feat_df[n].fill_null(0).cast(pl.Float32).to_numpy()
            for i, uid in enumerate(user_feat_df["customer_id"].to_list()):
                self._user_id_to_row[int(uid)] = i
        else:
            self._user_cat_np = {}
            self._user_num_np = {}

        if article_feat_df is not None:
            self._item_cat_np = {}
            for n in self._item_cat_names:
                self._item_cat_np[n] = article_feat_df[n].fill_null(0).cast(pl.Int32).to_numpy()
            self._item_num_np = {}
            for n in self._item_num_names:
                self._item_num_np[n] = article_feat_df[n].fill_null(0).cast(pl.Float32).to_numpy()
            for i, aid in enumerate(article_feat_df["article_id"].to_list()):
                self._item_id_to_row[int(aid)] = i
                self._row_to_item_id[i] = int(aid)
        else:
            self._item_cat_np = {}
            self._item_num_np = {}

    def _build_model(self):
        """构建模型（延迟初始化，等特征维度确定后调用）"""
        user_cat_sizes = {}
        for name, vtype, vsize in _USER_FEATURES:
            if vtype == "cat":
                user_cat_sizes[name] = vsize
        item_cat_sizes = {}
        for name, vtype, vsize in _ITEM_FEATURES:
            if vtype == "cat":
                item_cat_sizes[name] = vsize

        self._model = TwoTowerModel(
            user_cat_sizes, len(self._user_num_names),
            item_cat_sizes, len(self._item_num_names),
            emb_dim=self._emb_dim, hidden=self._hidden,
        ).to(self._device)
        logger.info(f"  TwoTower: {sum(p.numel() for p in self._model.parameters()):,} params")

    def fit(self, pairs_df: pl.DataFrame):
        """训练双塔模型"""
        if self._user_feat_df is None or self._article_feat_df is None:
            raise ValueError("需要 user_feat_df 和 article_feat_df 才能训练")

        if self._model is None:
            self._build_model()

        dataset = UserItemDataset(pairs_df, self._user_feat_df, self._article_feat_df,
                                  self._user_id_to_row, self._item_id_to_row)
        dataloader = DataLoader(dataset, batch_size=self._batch_size, shuffle=True,
                                collate_fn=collate_fn, num_workers=0, pin_memory=True,
                                drop_last=True)

        optimizer = torch.optim.AdamW(self._model.parameters(), lr=self._lr,
                                      weight_decay=self._weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, self._epochs)

        n_batches = len(dataloader)
        logger.info(f"  Training: {len(dataset):,} pairs, {n_batches} batches/epoch, "
                     f"{self._epochs} epochs, lr={self._lr}, τ={self._temperature}")

        for epoch in range(1, self._epochs + 1):
            total_loss = 0.0
            self._model.train()

            for batch_idx, (u_cat, u_num, i_cat, i_num) in enumerate(dataloader):
                # Move to GPU
                u_cat = {k: v.to(self._device, non_blocking=True) for k, v in u_cat.items()}
                u_num = u_num.to(self._device, non_blocking=True)
                i_cat = {k: v.to(self._device, non_blocking=True) for k, v in i_cat.items()}
                i_num = i_num.to(self._device, non_blocking=True)

                B = u_num.size(0)
                u_emb = self._model.forward_user(u_cat, u_num)   # (B, D)
                i_emb = self._model.forward_item(i_cat, i_num)   # (B, D)

                scores = u_emb @ i_emb.T / self._temperature     # (B, B)
                labels = torch.arange(B, device=self._device)
                loss = F.cross_entropy(scores, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

                if (batch_idx + 1) % max(1, n_batches // 5) == 0:
                    logger.info(f"    epoch {epoch}/{self._epochs} "
                                 f"batch {batch_idx+1}/{n_batches} loss={loss.item():.4f}")

            scheduler.step()
            avg_loss = total_loss / n_batches
            logger.info(f"  epoch {epoch}/{self._epochs} avg_loss={avg_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e}")

        # 预计算全部 item embeddings
        self._precompute_item_embs()

    def _precompute_item_embs(self):
        """预计算全量商品 embedding → (N_items, emb_dim)"""
        self._model.eval()
        all_i_cat = {k: torch.tensor(v, dtype=torch.long)
                     for k, v in self._item_cat_np.items()}
        all_i_num_np = np.column_stack([self._item_num_np[n] for n in self._item_num_names])
        all_i_num = torch.tensor(all_i_num_np, dtype=torch.float32)

        # 分批计算避免 OOM
        bs = 16384
        embs = []
        with torch.no_grad():
            for start in range(0, len(all_i_num), bs):
                end = min(start + bs, len(all_i_num))
                cat_batch = {k: v[start:end].to(self._device) for k, v in all_i_cat.items()}
                num_batch = all_i_num[start:end].to(self._device)
                emb = self._model.forward_item(cat_batch, num_batch)
                embs.append(emb.cpu())
        self._item_embs = torch.cat(embs, dim=0)  # (N_items, D)
        logger.info(f"  Precomputed item embeddings: {self._item_embs.shape}")

    def recall_one(self, user_id: str, k: int | None = None) -> list[int]:
        if k is None:
            k = self._top_k
        result = self.recall_many([user_id], k=k)
        return result.get(str(user_id), self._global_pop[:k])

    def recall_many(self, user_ids: list, k: int | None = None) -> dict[str, list[int]]:
        if k is None:
            k = self._top_k
        if self._item_embs is None:
            return {int(uid): self._global_pop[:k] for uid in user_ids}

        self._model.eval()
        result = {}

        # 批量推理用户
        bs = 4096
        with torch.no_grad():
            for start in range(0, len(user_ids), bs):
                end = min(start + bs, len(user_ids))
                batch_uids = [int(u) for u in user_ids[start:end]]

                u_cat, u_num_np = self._get_user_batch_features(batch_uids)

                u_cat_gpu = {k: v.to(self._device) for k, v in u_cat.items()}
                u_num_gpu = torch.tensor(u_num_np, dtype=torch.float32).to(self._device)
                u_emb = self._model.forward_user(u_cat_gpu, u_num_gpu)  # (B, D)

                scores = u_emb @ self._item_embs.T.to(self._device)  # (B, N_items)

                # 屏蔽已购
                for j, uid in enumerate(batch_uids):
                    if self._user_cat_np:  # 有特征数据才屏蔽
                        seeds = self._get_user_seeds(uid)
                        for idx in seeds:
                            if idx < scores.size(1):
                                scores[j, idx] = -float("inf")

                nk = min(k, scores.size(1))
                _, top_indices = torch.topk(scores, nk, dim=1)

                for j, uid in enumerate(batch_uids):
                    top = []
                    for idx in top_indices[j].cpu().tolist():
                        aid = self._row_to_item_id.get(idx)
                        if aid is not None:
                            top.append(aid)
                            if len(top) >= k:
                                break
                    result[uid] = top if top else self._global_pop[:k]

        return result

    def _get_user_batch_features(self, user_ids):
        """获取批量用户特征"""
        u_cat = {}
        u_num_list = []
        for uid in user_ids:
            row = self._user_id_to_row.get(uid, 0)
            for n in self._user_cat_names:
                u_cat.setdefault(n, []).append(self._user_cat_np[n][row])
            u_num_list.append([self._user_num_np[n][row] for n in self._user_num_names])

        u_cat_t = {k: torch.tensor(v, dtype=torch.long) for k, v in u_cat.items()}
        u_num_np = np.array(u_num_list, dtype=np.float32)
        return u_cat_t, u_num_np

    def _get_user_seeds(self, uid):
        """获取用户已购商品 index 列表"""
        seeds = []
        if self._user_index is not None:
            for aid in self._user_index.get_items(uid):
                idx = self._item_id_to_row.get(int(aid))
                if idx is not None:
                    seeds.append(idx)
        return seeds

    # ── 缓存 ──

    def save(self, cache_dir: str):
        import pathlib
        pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
        # 模型参数
        torch.save(self._model.state_dict(), _os.path.join(cache_dir, "two_tower_model.pt"))
        # Item embeddings
        np.save(_os.path.join(cache_dir, "item_embs.npy"), self._item_embs.cpu().numpy())
        # 映射
        meta = {
            "item_id_to_row": {str(k): v for k, v in self._item_id_to_row.items()},
            "row_to_item_id": {str(k): v for k, v in self._row_to_item_id.items()},
            "user_id_to_row": self._user_id_to_row,
            "global_pop": self._global_pop,
            "emb_dim": self._emb_dim,
            "hidden": self._hidden,
            "top_k": self._top_k,
            "temperature": self._temperature,
            "user_cat_names": self._user_cat_names,
            "user_num_names": self._user_num_names,
            "item_cat_names": self._item_cat_names,
            "item_num_names": self._item_num_names,
        }
        with open(_os.path.join(cache_dir, "two_tower_meta.json"), "w") as f:
            _json.dump(meta, f)
        logger.info(f"  TwoTower saved → {cache_dir}")

    @classmethod
    def from_cache(cls, cache_dir: str, user_index=None, device=None):
        obj = cls.__new__(cls)
        obj._user_index = user_index
        obj._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        obj._article_ids = None
        obj._user_feat_df = None
        obj._article_feat_df = None

        with open(_os.path.join(cache_dir, "two_tower_meta.json")) as f:
            m = _json.load(f)
        obj._emb_dim = m["emb_dim"]
        obj._hidden = m["hidden"]
        obj._top_k = m["top_k"]
        obj._temperature = m.get("temperature", 0.07)
        obj._global_pop = m["global_pop"]
        obj._item_id_to_row = {int(k): v for k, v in m["item_id_to_row"].items()}
        obj._row_to_item_id = {int(k): v for k, v in m["row_to_item_id"].items()}
        obj._user_id_to_row = m["user_id_to_row"]
        obj._user_cat_names = m.get("user_cat_names", [])
        obj._user_num_names = m.get("user_num_names", [])
        obj._item_cat_names = m.get("item_cat_names", [])
        obj._item_num_names = m.get("item_num_names", [])

        # 重建模型
        user_cat_sizes = {}
        for name, vtype, vsize in _USER_FEATURES:
            if vtype == "cat":
                user_cat_sizes[name] = vsize
        item_cat_sizes = {}
        for name, vtype, vsize in _ITEM_FEATURES:
            if vtype == "cat":
                item_cat_sizes[name] = vsize

        obj._model = TwoTowerModel(
            user_cat_sizes, len(obj._user_num_names),
            item_cat_sizes, len(obj._item_num_names),
            emb_dim=obj._emb_dim, hidden=obj._hidden,
        ).to(obj._device)
        obj._model.load_state_dict(torch.load(_os.path.join(cache_dir, "two_tower_model.pt"),
                                              map_location=obj._device, weights_only=True))
        obj._item_embs = torch.tensor(
            np.load(_os.path.join(cache_dir, "item_embs.npy")), dtype=torch.float32)
        # 空特征数组（仅推理用的缓存模式）
        obj._user_cat_np = {}
        obj._user_num_np = {}
        obj._item_cat_np = {}
        obj._item_num_np = {}
        return obj
