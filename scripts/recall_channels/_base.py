"""逐通道召回脚本共享基类 — 数据加载 + 缓存写入"""
import sys, os, time, argparse, pathlib

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "src"))

import polars as pl
from hm_recommender.data.loader import load_data, build_user_id_mapping, convert_customer_ids
from hm_recommender.data import TransactionCleaner
from hm_recommender.recall.user_index import UserIndex
from hm_recommender.cache import CacheLayout
from hm_recommender.config import RECALL_CANDIDATE_LIMIT, RANDOM_SEED


def _cache_paths(submit=False, cutoff=0):
    """解析缓存路径：submit=True → cache_full/, cutoff=N → cache_cv/cutoff_{N}d/"""
    if submit:
        layout = CacheLayout.submission()
    else:
        layout = CacheLayout.from_window(cutoff)
    return layout.channel_cache_dir, str(pathlib.Path(layout.cache_dir) / "channels")


def prepare_data(sample_frac=None, n_users=None, submit=False, cutoff=0):
    """加载数据 → 清洗 → customer_id Utf8→Int32 → 返回全部必要对象

    submit=False: history = max_date - cutoff - 7 天前, target users = 验证周买家
    submit=True:  history = 全部 transactions, target users = 全部 customers

    customer_id 在加载后立即转为 Int32，映射表保存到 channel_cache_dir。
    """
    articles, customers, transactions = load_data(sample_frac=sample_frac)

    # ── customer_id Utf8→Int32: 一次性转换，下游全链路使用 Int32 ──
    ch_cache_dir, _ = _cache_paths(submit=submit, cutoff=cutoff)
    int_to_str, str_to_int = build_user_id_mapping(customers, save_dir=ch_cache_dir)
    customers = convert_customer_ids(customers, str_to_int)
    transactions = convert_customer_ids(transactions, str_to_int)

    max_date = transactions["t_dat"].max()
    from datetime import timedelta

    # cutoff 参数: 将 max_date 前移 N 天，用于 CV 滑动窗口
    if cutoff > 0:
        max_date = max_date - timedelta(days=cutoff)

    if submit:
        # 生产模式: 全量数据构建通道, 全量用户召回
        tc = TransactionCleaner().fit(transactions)
        history_clean = tc.transform(transactions, filter_price=False)
        user_idx = UserIndex(history_clean)
        gt_users = sorted(customers["customer_id"].unique().to_list())
        import random
        random.seed(RANDOM_SEED)
        if n_users and n_users < len(gt_users):
            gt_users = sorted(random.sample(gt_users, n_users))
    else:
        # 评估模式: history/valid 时间切分
        valid_start = max_date - timedelta(days=7)
        history = transactions.filter(pl.col("t_dat") < valid_start)

        tc = TransactionCleaner().fit(history)
        history_clean = tc.transform(history, filter_price=False)
        user_idx = UserIndex(history_clean)

        valid_txn = transactions.filter(
            (pl.col("t_dat") >= valid_start) & (pl.col("t_dat") <= max_date)
        )
        gt_users = sorted(valid_txn["customer_id"].unique().to_list())
        import random
        random.seed(RANDOM_SEED)
        if n_users and n_users < len(gt_users):
            gt_users = sorted(random.sample(gt_users, n_users))

    return articles, customers, history_clean, user_idx, gt_users


def save_channel_cache(channel_name, cands_dict, submit=False, cutoff=0):
    """将单通道召回结果保存为 parquet (user_id, article_id, rank)"""
    cache_dir, _ = _cache_paths(submit=submit, cutoff=cutoff)
    pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)

    rows = []
    for uid, aids in cands_dict.items():
        for rank, aid in enumerate(aids):
            rows.append({"user_id": uid, "article_id": int(aid), "rank": rank})

    df = pl.DataFrame(rows) if rows else pl.DataFrame(
        {"user_id": [], "article_id": [], "rank": []},
        schema={"user_id": pl.Int32, "article_id": pl.Int32, "rank": pl.Int32})
    path = os.path.join(cache_dir, f"{channel_name}.parquet")
    df.write_parquet(path)
    return path


def channel_cache_exists(channel_name, submit=False, cutoff=0):
    cache_dir, _ = _cache_paths(submit=submit, cutoff=cutoff)
    return os.path.exists(os.path.join(cache_dir, f"{channel_name}.parquet"))


def channel_state_dir(channel_name, submit=False, cutoff=0):
    """通道构建状态缓存路径"""
    _, state_dir = _cache_paths(submit=submit, cutoff=cutoff)
    return os.path.join(state_dir, channel_name)


def save_channel_cache_streaming(channel_name, channel, test_users, k, submit=False, cutoff=0, chunk_size=50000):
    """分块召回 + numpy columnar write，避免 tuple-list 内存爆炸（840MB tuples→240MB arrays）。"""
    import tempfile, shutil, gc, numpy as np
    cache_dir, _ = _cache_paths(submit=submit, cutoff=cutoff)
    pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
    parquet_path = os.path.join(cache_dir, f"{channel_name}.parquet")

    tmpdir = tempfile.mkdtemp()
    part_paths = []
    total = 0

    for i in range(0, len(test_users), chunk_size):
        chunk = test_users[i:i + chunk_size]
        cands = channel.recall_many(chunk, k=k)
        if cands:
            total_n = sum(len(aids) for aids in cands.values())
            aid_arr = np.empty(total_n, dtype=np.int32)
            rank_arr = np.empty(total_n, dtype=np.int32)
            uid_list = [None] * total_n

            idx = 0
            for uid, aids in cands.items():
                n = len(aids)
                aid_arr[idx:idx+n] = np.asarray(aids, dtype=np.int32)
                rank_arr[idx:idx+n] = np.arange(n, dtype=np.int32)
                uid_list[idx:idx+n] = [int(uid)] * n
                idx += n

            part_df = pl.DataFrame({"user_id": uid_list, "article_id": aid_arr, "rank": rank_arr})
            part_path = os.path.join(tmpdir, f"part_{i//chunk_size:05d}.parquet")
            part_df.write_parquet(part_path)
            part_paths.append(part_path)
            del part_df, uid_list, aid_arr, rank_arr
        total += len(cands)
        if (i // chunk_size) % 5 == 0:
            print(f"  [{channel_name}] chunk {i//chunk_size + 1}: {len(chunk)} users → {len(cands)} 召回 ({total:,} total)")
        del cands, chunk; gc.collect()

    if part_paths:
        pl.scan_parquet(part_paths).sort(["user_id", "rank"]).sink_parquet(parquet_path, compression="zstd")
    else:
        pl.DataFrame({"user_id": [], "article_id": [], "rank": []},
                     schema={"user_id": pl.Int32, "article_id": pl.Int32, "rank": pl.Int32}
                     ).write_parquet(parquet_path)

    shutil.rmtree(tmpdir, ignore_errors=True)
    return parquet_path


def channel_state_exists(channel_name, submit=False, cutoff=0):
    """检查通道构建状态缓存是否存在"""
    d = channel_state_dir(channel_name, submit=submit, cutoff=cutoff)
    return os.path.exists(os.path.join(d, "state.json")) or \
           os.path.exists(os.path.join(d, "mappings.json"))


def common_args():
    p = argparse.ArgumentParser()
    p.add_argument("--users", "-n", type=int, default=None, help="用户数 (default: 全量)")
    p.add_argument("--force", "-f", action="store_true", help="强制重建缓存")
    p.add_argument("--sample", "-s", type=float, default=None, help="采样比例")
    p.add_argument("--cutoff", "-c", type=int, default=0, help="窗口天数 (默认 0)")
    p.add_argument("--submit", action="store_true", help="提交模式 (cache_full/)")
    return p
