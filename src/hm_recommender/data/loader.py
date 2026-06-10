"""
数据加载与时间切分（Polars 后端 + 内存优化）
- 用最小 dtype 减少内存占用
- 仅加载必要列
- 支持 cache 目录读取（从 data/ 或项目根）
- reduce_mem_usage: 自动将 int64→int32, float64→float32
- build_user_id_mapping: 构建 Utf8→Int32 用户 ID 映射
- convert_customer_ids: 将 DataFrame 的 customer_id 列转为 Int32
"""
import json
import os
import time
import pathlib
from datetime import timedelta
import numpy as np
import polars as pl
from ..config import DATA_DIR, RANDOM_SEED
from ..utils import get_logger

logger = get_logger(__name__)


def reduce_mem_usage(df):
    """自动降级数值列 dtype：Int64→Int32→Int16→Int8, Float64→Float32（节省 30-70% 内存）

    优化：批量收集所有 cast 表达式，一次 with_columns 完成，避免 N 次中间 DataFrame。
    """
    cast_exprs = []
    for col in df.columns:
        dtype = df[col].dtype
        if dtype in (pl.Int64, pl.Int32, pl.Int16):
            col_min, col_max = df[col].min(), df[col].max()
            if col_min is None or col_max is None:
                continue
            if col_min >= -128 and col_max <= 127:
                if dtype != pl.Int8:
                    cast_exprs.append(pl.col(col).cast(pl.Int8))
            elif col_min >= -32768 and col_max <= 32767:
                if dtype not in (pl.Int8, pl.Int16):
                    cast_exprs.append(pl.col(col).cast(pl.Int16))
            elif dtype == pl.Int64 and col_min >= -2147483648 and col_max <= 2147483647:
                cast_exprs.append(pl.col(col).cast(pl.Int32))
        elif dtype == pl.Float64:
            cast_exprs.append(pl.col(col).cast(pl.Float32))
    if cast_exprs:
        df = df.with_columns(cast_exprs)
    return df

# 列裁剪：各表只需这些列参与推荐管线
ARTICLE_COLS = [
    "article_id", "product_code", "product_type_name", "index_group_name",
    "colour_group_name", "section_no", "department_no",
    "garment_group_no", "product_group_name", "graphical_appearance_name",
    "perceived_colour_master_name", "detail_desc",
]
ARTICLE_DTYPES = {
    "article_id": pl.Int32,
    "section_no": pl.Int16,
    "department_no": pl.Int16,
    "garment_group_no": pl.Int16,
}

CUSTOMER_COLS = [
    "customer_id", "age", "FN", "Active",
    "club_member_status", "fashion_news_frequency", "postal_code",
]
CUSTOMER_DTYPES = {
    "age": pl.Float32,
}

TX_COLS = ["customer_id", "article_id", "t_dat", "price", "sales_channel_id"]
TX_DTYPES = {
    "article_id": pl.Int32,
    "price": pl.Float32,
    "sales_channel_id": pl.Int8,
}


def _find_file(name, data_dir):
    for ext in (".csv", ".csv.zip"):
        path = pathlib.Path(data_dir) / f"{name}{ext}"
        if path.exists():
            return str(path)
    return None


def load_data(data_dir=None, sample_frac=None):
    """加载 H&M 三张核心表（仅必要列 + 压缩 dtype）

    Parameters
    ----------
    data_dir : str, optional
    sample_frac : float, optional
        transactions 采样比例（调试用）

    Returns
    -------
    articles, customers, transactions : pl.DataFrame
    """
    if data_dir is None:
        data_dir = DATA_DIR

    t0 = time.time()

    articles_path = _find_file("articles", data_dir)
    customers_path = _find_file("customers", data_dir)
    tx_path = _find_file("transactions_train", data_dir)

    if None in (articles_path, customers_path, tx_path):
        missing = [n for n, p in [
            ("articles", articles_path), ("customers", customers_path),
            ("transactions_train", tx_path)] if p is None]
        raise FileNotFoundError(
            f"数据文件未找到: {missing}. 请将数据放入 {data_dir}/"
        )

    # articles: 仅加载必要列
    articles = pl.read_csv(
        articles_path,
        columns=ARTICLE_COLS,
        dtypes=ARTICLE_DTYPES,
    )
    articles = reduce_mem_usage(articles)
    logger.info(f"articles:    {articles.shape[0]:,} 行 × {articles.shape[1]} 列 | {time.time()-t0:.1f}s")

    # customers: 仅加载必要列
    t1 = time.time()
    customers = pl.read_csv(
        customers_path,
        columns=CUSTOMER_COLS,
        dtypes=CUSTOMER_DTYPES,
    )
    customers = reduce_mem_usage(customers)
    logger.info(f"customers:   {customers.shape[0]:,} 行 × {customers.shape[1]} 列 | {time.time()-t1:.1f}s")

    _validate_schema(articles, customers)

    # transactions: 仅加载必要列 + 压缩 dtype
    t1 = time.time()
    tx = pl.read_csv(
        tx_path,
        columns=TX_COLS,
        dtypes=TX_DTYPES,
        try_parse_dates=True,
    )
    tx = reduce_mem_usage(tx)
    if sample_frac is not None:
        n_total_users = tx["customer_id"].n_unique()
        n_sample = max(1, int(n_total_users * sample_frac))
        sample_uids = tx["customer_id"].unique().sample(n=n_sample, seed=RANDOM_SEED)
        tx = tx.lazy().join(sample_uids.to_frame().lazy(), on="customer_id", how="inner").collect(streaming=True)
        logger.info(f"用户级采样: {n_sample:,}/{n_total_users:,} 用户 ({sample_frac*100:.0f}%)")
    logger.info(f"transactions: {len(tx):,} 行 | {time.time()-t1:.1f}s")

    elapsed = time.time() - t0
    logger.info(f"数据加载完成 | 总耗时 {elapsed:.1f}s")
    return articles, customers, tx


def build_user_id_mapping(customers_df=None, save_dir=None):
    """从 customers 表构建 Utf8↔Int32 双向映射。

    用 Polars Categorical 编码为每个 customer_id 分配 0..N-1 的 Int32 码。
    与 convert_user_id.py 逻辑一致，可替代独立脚本。

    Parameters
    ----------
    customers_df : pl.DataFrame
        含 customer_id 列的 DataFrame。若为 None，从 DATA_DIR/customers.csv 加载。
    save_dir : str, optional
        保存 user_id_map.json + user_id_map.parquet 的目录。

    Returns
    -------
    int_to_str : dict   {str(int_code): original_hex_string}
    str_to_int : dict   {original_hex_string: int_code}
    """
    if customers_df is None:
        customers_df = pl.read_csv(
            os.path.join(DATA_DIR, "customers.csv"),
            columns=["customer_id"],
        )
    all_uids = customers_df["customer_id"].to_list()
    n_users = len(all_uids)
    # Polars Categorical: 按首次出现顺序分配 0..N-1 物理码
    uid_cat = pl.Series("customer_id", all_uids).cast(pl.Categorical)
    int_codes = uid_cat.to_physical().to_numpy().astype(np.int32)
    int_to_str = {str(k): v for k, v in zip(int_codes, all_uids)}
    str_to_int = {v: int(k) for k, v in int_to_str.items()}

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "user_id_map.json"), "w") as f:
            json.dump(int_to_str, f)
        uid_map = pl.DataFrame({
            "user_id": pl.Series("user_id", all_uids, dtype=pl.Utf8),
            "user_int": pl.Series("user_int", range(n_users), dtype=pl.Int32),
        })
        uid_map.write_parquet(os.path.join(save_dir, "user_id_map.parquet"))
        logger.info(f"user_id 映射已保存: {n_users:,} 条目 → {save_dir}")

    return int_to_str, str_to_int


def convert_customer_ids(df, str_to_int, col="customer_id"):
    """将 DataFrame 的 customer_id 列从 Utf8 转为 Int32。

    非映射中的用户被丢弃（应覆盖全部 customers.csv 用户）。

    Parameters
    ----------
    df : pl.DataFrame
    str_to_int : dict   {hex_string: int_code}
    col : str           列名 (默认 "customer_id")

    Returns
    -------
    pl.DataFrame  (customer_id 列变为 Int32)
    """
    if col not in df.columns or str_to_int is None:
        return df
    mapping_df = pl.DataFrame({
        col: pl.Series(col, list(str_to_int.keys()), dtype=pl.Utf8),
        "_int_uid": pl.Series("_int_uid", list(str_to_int.values()), dtype=pl.Int32),
    })
    result = df.join(mapping_df, on=col, how="inner")
    result = result.drop(col).rename({"_int_uid": col})
    n_dropped = len(df) - len(result)
    if n_dropped > 0:
        logger.warning(f"  convert_customer_ids: {n_dropped:,} 行无映射 → 丢弃")
    logger.info(f"  customer_id: Utf8 → Int32 ({len(result):,} 行)")
    return result


def load_user_id_mapping(cache_dir):
    """从 cache_dir 加载 user_id_map.json，返回 (int_to_str, str_to_int)。"""
    map_path = os.path.join(cache_dir, "user_id_map.json")
    if not os.path.exists(map_path):
        raise FileNotFoundError(
            f"未找到 {map_path}，请先调用 build_user_id_mapping() 或 convert_user_id.py"
        )
    with open(map_path) as f:
        int_to_str = json.load(f)
    str_to_int = {v: int(k) for k, v in int_to_str.items()}
    return int_to_str, str_to_int


def _validate_schema(articles, customers):
    issues = []
    if articles["article_id"].n_unique() != len(articles):
        issues.append(f"articles: article_id 不唯一 ({articles['article_id'].n_unique()}/{len(articles)})")
    if customers["customer_id"].n_unique() != len(customers):
        issues.append("customers: customer_id 不唯一")

    for col, tbl in [("article_id", articles), ("customer_id", customers)]:
        null_count = tbl[col].null_count()
        if null_count > 0:
            issues.append(f"{'articles' if tbl is articles else 'customers'}.{col}: {null_count} 个空值")

    if issues:
        logger.warning(f"Schema: {'; '.join(issues)}")
    else:
        logger.info("Schema 校验通过")


def split_train_valid(transactions, valid_weeks=1):
    transactions = transactions.sort("t_dat")
    max_date = transactions["t_dat"].max()
    valid_start = max_date - timedelta(weeks=valid_weeks)

    history = transactions.filter(pl.col("t_dat") < valid_start)
    valid = transactions.filter(pl.col("t_dat") >= valid_start)

    logger.info(
        f"时间切分: history={len(history):,}, valid={len(valid):,} "
        f"(切分点 {valid_start.strftime('%Y-%m-%d')})"
    )
    return history, valid, valid_start
