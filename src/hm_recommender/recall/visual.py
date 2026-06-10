"""
视觉相似召回通道：ResNet50 / ViT-B/16 + FAISS

支持多 backbone 和多检索策略，缓存按 backbone 自动隔离。
"""
import os, json, pathlib
import numpy as np
import polars as pl
import torch
import torchvision.transforms as T
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import faiss

from ..utils import get_logger
from .base import AbstractRecallChannel

logger = get_logger(__name__)

BATCH_SIZE = 128
SEARCH_BUFFER = 5

# ── 模型注册表 ──

def _resnet50_factory():
    m = models.resnet50(weights="IMAGENET1K_V1")
    m.fc = torch.nn.Identity()
    return m, 2048

def _vit_b16_factory():
    m = models.vit_b_16(weights="IMAGENET1K_V1")
    m.heads = torch.nn.Identity()
    return m, 768

_BACKBONE_REGISTRY = {
    "resnet50": _resnet50_factory,
    "vit_b16": _vit_b16_factory,
}

# ViT 特殊预处理（需要 resize 到 384 才能发挥全部性能，224 也可但略降精度）
VIT_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class ImageDataset(Dataset):
    """轻量 Dataset：路径列表 → 预处理后的 tensor"""
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)


RESNET_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class VisualRecall(AbstractRecallChannel):
    """视觉相似召回：ResNet50 或 ViT-B/16 + FAISS 余弦检索

    Parameters
    ----------
    backbone : str
        "resnet50" (默认) 或 "vit_b16"
    strategy : str
        "mean_pool" — 用户历史商品嵌入均值，一次 FAISS 查询
        "item_level" — 逐商品检索，时间衰减加权合并，保留多样性
    cache_dir : str or None
        缓存根目录，默认 output/cache/
    """

    channel_name = "visual"

    def __init__(self, articles=None, history=None, user_index=None,
                 backbone="resnet50", strategy="mean_pool", cache_dir=None):
        if backbone not in _BACKBONE_REGISTRY:
            raise ValueError(f"Unknown backbone: {backbone}. Choices: {list(_BACKBONE_REGISTRY)}")
        if strategy not in ("mean_pool", "item_level"):
            raise ValueError(f"Unknown strategy: {strategy}. Choices: mean_pool, item_level")

        self._user_index = user_index
        self._backbone = backbone
        self._strategy = strategy
        self._max_date = history["t_dat"].max() if history is not None else None

        if cache_dir is None:
            cache_dir = self._default_cache_dir()

        if not self._try_load_cache(cache_dir):
            self._build(articles, history)
            self._save_cache(cache_dir)

    # ── 缓存路径 ──

    @staticmethod
    def _default_cache_dir():
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))
        return os.path.join(project_root, "output", "cache")

    @staticmethod
    def _cache_path(cache_dir, backbone):
        return pathlib.Path(cache_dir) / f"visual_{backbone}"

    # ── 构建 ──

    def _build(self, articles, history):
        factory = _BACKBONE_REGISTRY[self._backbone]
        logger.info(f"  VisualRecall ({self._backbone}/{self._strategy}): building from scratch...")

        img_dir = self._find_image_dir()
        aid_to_path = self._scan_images(img_dir)
        self._img_aids = sorted(aid_to_path.keys())
        self._idx_to_aid = self._img_aids
        self._aid_to_idx = {aid: i for i, aid in enumerate(self._img_aids)}
        logger.info(f"    {len(self._img_aids):,} images found")

        # 提取嵌入
        transform = VIT_TRANSFORM if "vit" in self._backbone else RESNET_TRANSFORM
        paths = [aid_to_path[aid] for aid in self._img_aids]
        embeddings = self._extract_embeddings(paths, factory, transform)
        self._embed_dim = embeddings.shape[1]

        # FAISS 索引
        faiss.normalize_L2(embeddings)
        self._index = faiss.IndexFlatIP(self._embed_dim)
        self._index.add(embeddings)
        self._embeddings = embeddings

        # 用户-图片商品映射 + 购买时间
        self._user_img_items, self._user_item_days = \
            self._build_user_data(history, set(self._img_aids))
        logger.info(f"    {len(self._user_img_items):,} users with image-covered purchases")

        pop_counts = history["article_id"].value_counts()
        self._global_pop = [int(a) for a in pop_counts.head(300)["article_id"].to_list()]

    # ── 嵌入提取 ──

    def _extract_embeddings(self, paths, factory, transform):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, dim = factory()
        model = model.to(device)
        model.eval()

        dataset = ImageDataset(paths, transform)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        all_vecs = []
        n_total = len(paths)
        with torch.no_grad():
            for i, batch in enumerate(loader):
                batch = batch.to(device)
                vecs = model(batch).cpu().numpy().astype("float32")
                all_vecs.append(vecs)
                if (i + 1) % 100 == 0:
                    done = min((i + 1) * BATCH_SIZE, n_total)
                    logger.info(f"    embedding progress: {done:,}/{n_total:,}")

        result = np.concatenate(all_vecs, axis=0)
        del model, loader, dataset
        torch.cuda.empty_cache()
        return result

    # ── 用户数据构建 ──

    def _build_user_data(self, history, img_article_set):
        """构建用户→已购有图商品的嵌入索引和购买时间"""
        max_dt = history["t_dat"].max()
        ug = (
            history.lazy()
            .filter(pl.col("article_id").is_in(list(img_article_set)))
            .with_columns(((max_dt - pl.col("t_dat")).dt.total_days().cast(pl.Int32))
                          .alias("_days_ago"))
            .group_by("customer_id")
            .agg([pl.col("article_id"), pl.col("_days_ago")])
            .collect(streaming=True)
        )
        img_items = {}
        img_days = {}
        for row in ug.iter_rows(named=True):
            uid = str(row["customer_id"])
            idxs = []
            days_map = {}
            for a, d in zip(row["article_id"], row["_days_ago"]):
                aid = int(a)
                if aid in self._aid_to_idx:
                    idx = self._aid_to_idx[aid]
                    idxs.append(idx)
                    # 保留最近一次购买的天数
                    days_map[idx] = min(d, days_map.get(idx, 999))
            if idxs:
                img_items[uid] = np.array(idxs, dtype=np.int64)
                img_days[uid] = days_map
        return img_items, img_days

    # ── 缓存 I/O ──

    def _try_load_cache(self, cache_dir):
        d = self._cache_path(cache_dir, self._backbone)
        if not d.is_dir() or not (d / "faiss.index").exists():
            return False

        self._embeddings = np.load(str(d / "embeddings.npy"))
        self._embed_dim = self._embeddings.shape[1]
        self._index = faiss.read_index(str(d / "faiss.index"))
        self._img_aids = [int(a) for a in np.load(str(d / "id_map.npy"))]
        self._idx_to_aid = self._img_aids
        self._aid_to_idx = {aid: i for i, aid in enumerate(self._img_aids)}

        with open(d / "global_pop.json") as f:
            self._global_pop = json.load(f)

        df = pl.read_parquet(str(d / "user_img_items.parquet"))
        self._user_img_items = {
            row["customer_id"]: np.array(row["embedding_indices"], dtype=np.int64)
            for row in df.iter_rows(named=True)
        }

        # 加载购买时间（可选）
        dd_path = d / "user_item_days.json"
        if dd_path.exists():
            with open(dd_path) as f:
                raw = json.load(f)
            self._user_item_days = {uid: {int(k): v for k, v in items.items()}
                                    for uid, items in raw.items()}
        else:
            self._user_item_days = {}

        logger.info(f"  VisualRecall loaded from cache: {self._index.ntotal:,} items, "
                     f"{len(self._user_img_items):,} users, backbone={self._backbone}")
        return True

    def _save_cache(self, cache_dir):
        d = self._cache_path(cache_dir, self._backbone)
        d.mkdir(parents=True, exist_ok=True)
        np.save(str(d / "embeddings.npy"), self._embeddings)
        faiss.write_index(self._index, str(d / "faiss.index"))
        np.save(str(d / "id_map.npy"), np.array(self._idx_to_aid, dtype=np.int32))
        with open(d / "global_pop.json", "w") as f:
            json.dump(self._global_pop, f)
        rows = [{"customer_id": uid, "embedding_indices": idxs.tolist()}
                for uid, idxs in self._user_img_items.items()]
        pl.DataFrame(rows).write_parquet(str(d / "user_img_items.parquet"))
        # 保存购买时间
        if self._user_item_days:
            raw = {uid: {str(k): v for k, v in days.items()}
                   for uid, days in self._user_item_days.items()}
            with open(d / "user_item_days.json", "w") as f:
                json.dump(raw, f)
        logger.info(f"  VisualRecall cache saved to {d}")

    # ── 路径扫描 ──

    @staticmethod
    def _find_image_dir():
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))
        data_img = os.path.join(project_root, "data", "images")
        if os.path.isdir(data_img):
            return data_img
        raise FileNotFoundError(f"Image directory not found: {data_img}")

    @staticmethod
    def _scan_images(img_dir):
        aid_to_path = {}
        for root, dirs, files in os.walk(img_dir):
            for f in files:
                if f.endswith(".jpg"):
                    try:
                        aid = int(f.replace(".jpg", ""))
                    except ValueError:
                        continue
                    aid_to_path[aid] = os.path.join(root, f)
        return aid_to_path

    # ── 检索策略 ──

    def _recall_mean_pool_one(self, idxs, k):
        """均值池化：用户向量 = mean(已购商品嵌入)，单次 FAISS 查询"""
        user_vec = np.mean(self._embeddings[idxs], axis=0, keepdims=True)
        faiss.normalize_L2(user_vec)
        search_k = min(k * SEARCH_BUFFER, len(self._img_aids))
        _, neighbors = self._index.search(user_vec, search_k)
        return neighbors[0]

    def _recall_mean_pool_many(self, uid_to_idxs, k):
        """批量均值池化"""
        uids = list(uid_to_idxs.keys())
        user_vecs = np.zeros((len(uids), self._embed_dim), dtype="float32")
        for i, uid in enumerate(uids):
            user_vecs[i] = np.mean(self._embeddings[uid_to_idxs[uid]], axis=0)
        faiss.normalize_L2(user_vecs)
        search_k = min(k * SEARCH_BUFFER, len(self._img_aids))
        _, neighbors = self._index.search(user_vecs, search_k)
        return uids, neighbors

    def _recall_item_level_one(self, idxs, days_map, k):
        """逐商品检索 + 时间衰减加权合并

        每个已购商品查 top-M → 分数 = similarity × time_decay → 合并去重 → top-k
        time_decay = exp(-λ × days_ago), λ 控制衰减速度（半衰期 ~30 天）
        """
        M = max(k * 2, 50)  # 每个 seed item 查 2*k 个候选，至少 50
        lambda_decay = np.log(2) / 30  # 半衰期 30 天

        # 批量查询所有 seed items
        seed_vecs = self._embeddings[np.array(idxs)]
        search_k = min(M, len(self._img_aids))
        scores, neighbors = self._index.search(seed_vecs, search_k)

        # 合并分数
        accumulated = {}  # {aid: score}
        for i, idx in enumerate(idxs):
            time_weight = np.exp(-lambda_decay * days_map.get(idx, 0))
            for j in range(len(neighbors[i])):
                aid = self._idx_to_aid[neighbors[i][j]]
                if aid == self._idx_to_aid[idx]:  # 跳过 seed item 自身
                    continue
                sim = float(scores[i][j])
                accumulated[aid] = accumulated.get(aid, 0.0) + sim * time_weight

        # 排除已购
        purchased = set(self._idx_to_aid[i] for i in idxs)
        result = sorted(
            ((aid, s) for aid, s in accumulated.items() if aid not in purchased),
            key=lambda x: x[1], reverse=True
        )
        return [aid for aid, _ in result[:k]]

    # ── 召回接口 ──

    def recall_one(self, user_id: str, k: int = 300) -> list:
        uid = str(user_id)
        idxs = self._user_img_items.get(uid)
        if idxs is None or len(idxs) == 0:
            return self._global_pop[:k]

        if self._strategy == "item_level":
            days_map = self._user_item_days.get(uid, {})
            cands = self._recall_item_level_one(idxs, days_map, k)
        else:
            neighbors = self._recall_mean_pool_one(idxs, k)
            purchased_set = set(self._idx_to_aid[i] for i in idxs)
            cands = [self._idx_to_aid[n] for n in neighbors
                     if self._idx_to_aid[n] not in purchased_set][:k]

        return cands if cands else self._global_pop[:k]

    def recall_many(self, user_ids: list, k: int = 300) -> dict[str, list]:
        k = k or 300
        uid_to_idxs = {}
        cold_uids = []
        for uid in user_ids:
            uid_int = int(uid)
            idxs = self._user_img_items.get(uid_int)
            if idxs is not None and len(idxs) > 0:
                uid_to_idxs[uid_int] = idxs
            else:
                cold_uids.append(uid_int)

        result = {uid: self._global_pop[:k] for uid in cold_uids}
        if not uid_to_idxs:
            return result

        if self._strategy == "item_level":
            for uid, idxs in uid_to_idxs.items():
                days_map = self._user_item_days.get(uid, {})
                cands = self._recall_item_level_one(idxs, days_map, k)
                if cands:
                    result[uid] = cands
        else:
            uids_ordered, neighbors = self._recall_mean_pool_many(uid_to_idxs, k)
            for i, uid in enumerate(uids_ordered):
                purchased_set = set(self._idx_to_aid[int(idx)]
                                    for idx in uid_to_idxs[uid])
                cands = [self._idx_to_aid[n] for n in neighbors[i]
                         if self._idx_to_aid[n] not in purchased_set][:k]
                if cands:
                    result[uid] = cands

        return result
