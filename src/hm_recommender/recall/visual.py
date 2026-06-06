"""
视觉相似召回通道：ResNet50 + FAISS

对 105K 商品图片提取 2048-dim CNN 特征，构建 FAISS 余弦相似索引。
用户向量 = 历史有图商品嵌入的均值 → 检索 top-k 视觉相似商品。

缓存：首次构建后调用 save() 持久化嵌入+索引，后续用 from_cache() 秒级加载。
"""
import os
import json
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
EMBED_DIM = 2048
SEARCH_BUFFER = 5
CACHE_SUBDIR = "visual_channel"


class ImageDataset(Dataset):
    """轻量 Dataset：路径列表 → 预处理后的 tensor"""
    def __init__(self, paths):
        self.paths = paths
        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)


class VisualRecall(AbstractRecallChannel):
    """视觉相似召回：ResNet50 嵌入 + FAISS 余弦检索

    __init__ 自动检测缓存：有则秒级加载，无则构建并自动保存。
    cache_dir 默认 project_root/output/cache/。
    """

    channel_name = "visual"

    def __init__(self, articles=None, history=None, user_index=None, cache_dir=None):
        self._user_index = user_index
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
    def _cache_path(cache_dir):
        import pathlib
        return pathlib.Path(cache_dir) / CACHE_SUBDIR

    # ── 构建（无缓存时） ──

    def _build(self, articles, history):
        logger.info("  VisualRecall: building from scratch (~50 min on GPU)...")

        img_dir = self._find_image_dir()
        aid_to_path = self._scan_images(img_dir)
        self._img_aids = sorted(aid_to_path.keys())
        self._idx_to_aid = self._img_aids
        self._aid_to_idx = {aid: i for i, aid in enumerate(self._img_aids)}
        logger.info(f"    {len(self._img_aids):,} images found")

        embeddings = self._extract_embeddings([aid_to_path[aid] for aid in self._img_aids])
        faiss.normalize_L2(embeddings)
        self._index = faiss.IndexFlatIP(EMBED_DIM)
        self._index.add(embeddings)
        self._embeddings = embeddings

        self._user_img_items = self._build_user_img_items(history, set(self._img_aids))
        logger.info(f"    {len(self._user_img_items):,} users with image-covered purchases")

        pop_counts = history["article_id"].value_counts()
        self._global_pop = [int(a) for a in pop_counts.head(300)["article_id"].to_list()]

    # ── 缓存 I/O ──

    def _try_load_cache(self, cache_dir):
        """尝试从缓存加载，成功返回 True，失败返回 False"""
        d = self._cache_path(cache_dir)
        if not d.is_dir() or not (d / "faiss.index").exists():
            return False

        self._embeddings = np.load(str(d / "embeddings.npy"))
        self._index = faiss.read_index(str(d / "faiss.index"))
        self._img_aids = [int(a) for a in np.load(str(d / "id_map.npy"))]
        self._idx_to_aid = self._img_aids
        self._aid_to_idx = {aid: i for i, aid in enumerate(self._img_aids)}

        gp_path = d / "global_pop.json"
        with open(gp_path) as f:
            self._global_pop = json.load(f)

        uii_path = d / "user_img_items.parquet"
        df = pl.read_parquet(str(uii_path))
        self._user_img_items = {
            row["customer_id"]: np.array(row["embedding_indices"], dtype=np.int64)
            for row in df.iter_rows(named=True)
        }

        logger.info(f"  VisualRecall loaded from cache: {self._index.ntotal:,} items, "
                     f"{len(self._user_img_items):,} users")
        return True

    def _save_cache(self, cache_dir):
        d = self._cache_path(cache_dir)
        d.mkdir(parents=True, exist_ok=True)
        np.save(str(d / "embeddings.npy"), self._embeddings)
        faiss.write_index(self._index, str(d / "faiss.index"))
        np.save(str(d / "id_map.npy"), np.array(self._idx_to_aid, dtype=np.int32))
        with open(d / "global_pop.json", "w") as f:
            json.dump(self._global_pop, f)
        rows = [{"customer_id": uid, "embedding_indices": idxs.tolist()}
                for uid, idxs in self._user_img_items.items()]
        pl.DataFrame(rows).write_parquet(str(d / "user_img_items.parquet"))
        logger.info(f"  VisualRecall cache saved to {d}")

    # ── 路径扫描 ──

    @staticmethod
    def _find_image_dir():
        """查找图片目录（data/images/ 相对于项目根）"""
        # visual.py 在 src/hm_recommender/recall/ → 上溯 4 级到项目根
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))
        data_img = os.path.join(project_root, "data", "images")
        if os.path.isdir(data_img):
            return data_img
        raise FileNotFoundError(f"Image directory not found: {data_img}")

    @staticmethod
    def _scan_images(img_dir):
        """扫描目录树，返回 {article_id: image_path}"""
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

    # ── 嵌入提取 ──

    def _extract_embeddings(self, paths):
        """GPU 批量推理 ResNet50 → (n, 2048) float32 embedding"""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet50(weights="IMAGENET1K_V1")
        model.fc = torch.nn.Identity()
        model = model.to(device)
        model.eval()

        dataset = ImageDataset(paths)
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

    # ── 用户-图片商品映射 ──

    def _build_user_img_items(self, history, img_article_set):
        """构建 {user_id: np.array[embedding_indices]}，仅包含有图片的购买"""
        ug = (
            history.lazy()
            .filter(pl.col("article_id").is_in(list(img_article_set)))
            .group_by("customer_id")
            .agg(pl.col("article_id").unique())
            .collect(streaming=True)
        )
        result = {}
        for row in ug.iter_rows(named=True):
            uid = str(row["customer_id"])
            idxs = [self._aid_to_idx[int(a)] for a in row["article_id"] if int(a) in self._aid_to_idx]
            if idxs:
                result[uid] = np.array(idxs, dtype=np.int64)
        return result

    # ── 召回 ──

    def recall_one(self, user_id: str, k: int = 300) -> list:
        uid = str(user_id)
        idxs = self._user_img_items.get(uid)
        if idxs is None or len(idxs) == 0:
            return self._global_pop[:k]

        # 用户向量 = 历史有图商品嵌入的均值
        user_vec = np.mean(self._embeddings[idxs], axis=0, keepdims=True)
        faiss.normalize_L2(user_vec)

        # FAISS 检索 top-(k * buffer)，排除已购
        search_k = min(k * SEARCH_BUFFER, len(self._img_aids))
        scores, neighbors = self._index.search(user_vec, search_k)
        purchased_set = set(self._idx_to_aid[i] for i in idxs)

        result = []
        for nbr in neighbors[0]:
            aid = self._idx_to_aid[nbr]
            if aid not in purchased_set:
                result.append(aid)
                if len(result) >= k:
                    break

        return result

    def recall_many(self, user_ids: list, k: int = 300) -> dict[str, list]:
        """批量召回：构建用户嵌入矩阵 → 一次 FAISS 查询"""
        k = k or 300
        # 拆分有历史/无历史用户
        uid_to_idxs = {}
        cold_uids = []
        for uid in user_ids:
            uid_str = str(uid)
            idxs = self._user_img_items.get(uid_str)
            if idxs is not None and len(idxs) > 0:
                uid_to_idxs[uid_str] = idxs
            else:
                cold_uids.append(uid_str)

        result = {}
        # 冷启动用户
        for uid in cold_uids:
            result[uid] = self._global_pop[:k]

        if not uid_to_idxs:
            return result

        # 构建用户嵌入矩阵
        uids_ordered = list(uid_to_idxs.keys())
        user_vecs = np.zeros((len(uids_ordered), EMBED_DIM), dtype="float32")
        for i, uid in enumerate(uids_ordered):
            user_vecs[i] = np.mean(self._embeddings[uid_to_idxs[uid]], axis=0)
        faiss.normalize_L2(user_vecs)

        # 批量 FAISS 检索
        search_k = min(k * SEARCH_BUFFER, len(self._img_aids))
        scores, neighbors = self._index.search(user_vecs, search_k)

        # 去重已购
        for i, uid in enumerate(uids_ordered):
            purchased_set = set(self._idx_to_aid[int(idx)] for idx in uid_to_idxs[uid])
            cands = []
            for nbr in neighbors[i]:
                aid = self._idx_to_aid[nbr]
                if aid not in purchased_set:
                    cands.append(aid)
                    if len(cands) >= k:
                        break
            if cands:
                result[uid] = cands

        return result
