"""
数据加载与时间切分（Polars 后端 + 内存优化）
- 用最小 dtype 减少内存占用
- 仅加载必要列
- 支持 cache 目录读取（从 data/ 或项目根）
- reduce_mem_usage: 自动将 int64→int32, float64→float32
"""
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
