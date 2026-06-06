"""
数据清洗 Transformers（sklearn 兼容 + Polars 后端）
来源: EDA_Checkpoint.ipynb cell-6, midterm-work.ipynb cell-6

关键防泄漏原则：fit() 只从训练集学习参数，transform() 应用
"""
import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from ..config import TFIDF_MAX_FEATURES, RARE_CATEGORY_THRESHOLD
from ..utils import get_logger

logger = get_logger(__name__)


# ── 工具函数 ──────────────────────────────────────────

def _clean_text_vectorized(series):
    """向量化文本清洗（Polars）"""
    s = series.str.to_lowercase()
    s = s.str.replace_all(r"[^a-zA-Z0-9\s]", "")
    return s.str.replace_all(r"^\s+|\s+$", "")


# ── CustomerCleaner ───────────────────────────────────

class CustomerCleaner(BaseEstimator, TransformerMixin):
    """用户表清洗 Transformer"""

    def __init__(self):
        self.age_median_ = None
        self.rare_regions_ = None

    def fit(self, X, y=None):
        self.age_median_ = X["age"].median()

        postal_region = X["postal_code"].str.slice(0, 4)
        freq_df = postal_region.value_counts()
        total = freq_df["count"].sum()
        freq_df = freq_df.with_columns((pl.col("count") / total).alias("freq"))
        self.rare_regions_ = set(
            freq_df.filter(pl.col("freq") < RARE_CATEGORY_THRESHOLD)
            ["postal_code"].to_list()
        )
        return self

    def transform(self, X):
        age_med = self.age_median_
        rare = self.rare_regions_

        postal_region = pl.col("postal_code").str.slice(0, 4)

        df = X.with_columns(
            pl.col("age").fill_null(age_med).cast(pl.Float32),
            pl.col("FN").fill_null(0).cast(pl.Int8),
            pl.col("Active").fill_null(0).cast(pl.Int8),
            pl.col("club_member_status").fill_null("Unknown"),
            pl.col("fashion_news_frequency").fill_null("None"),
            pl.when(pl.col("age") <= 18).then(pl.lit("<18"))
              .when(pl.col("age") <= 25).then(pl.lit("18-25"))
              .when(pl.col("age") <= 35).then(pl.lit("26-35"))
              .when(pl.col("age") <= 45).then(pl.lit("36-45"))
              .when(pl.col("age") <= 60).then(pl.lit("46-60"))
              .otherwise(pl.lit("60+"))
              .alias("age_group"),
            pl.when(postal_region.is_in(rare))
              .then(pl.lit("Other"))
              .otherwise(postal_region)
              .alias("postal_region_clean"),
        )

        for col in [
            "club_member_status", "fashion_news_frequency",
            "postal_region_clean", "age_group",
        ]:
            df = df.with_columns(pl.col(col).cast(pl.Categorical))

        return df


# ── ArticleCleaner ────────────────────────────────────

class ArticleCleaner(BaseEstimator, TransformerMixin):
    """商品表清洗 Transformer"""

    def __init__(self, tfidf_max_features=TFIDF_MAX_FEATURES):
        self.tfidf_max_features = tfidf_max_features
        self.tfidf_ = None
        self.tfidf_keywords_ = None
        self.rare_product_types_ = None
        self.rare_colours_ = None

    def fit(self, X, y=None):
        self.rare_product_types_ = self._find_rare(X["product_type_name"])
        self.rare_colours_ = self._find_rare(X["colour_group_name"])

        desc = X["detail_desc"].fill_null("no description")
        cleaned = _clean_text_vectorized(desc)
        sample_desc = cleaned.sample(
            n=min(10000, len(cleaned)), seed=610
        )
        self.tfidf_ = TfidfVectorizer(
            max_features=self.tfidf_max_features, stop_words="english"
        )
        self.tfidf_.fit(sample_desc.to_list())
        self.tfidf_keywords_ = list(self.tfidf_.get_feature_names_out())
        return self

    def _find_rare(self, series):
        freq_df = series.value_counts()
        total = freq_df["count"].sum()
        freq_df = freq_df.with_columns((pl.col("count") / total).alias("freq"))
        rare_vals = freq_df.filter(pl.col("freq") < RARE_CATEGORY_THRESHOLD)
        return set(rare_vals[series.name].to_list())

    def transform(self, X):
        rare_pt = self.rare_product_types_
        rare_col = self.rare_colours_

        df = X.with_columns(
            pl.col("detail_desc").fill_null("no description"),
            pl.when(pl.col("product_type_name").is_in(rare_pt))
              .then(pl.lit("Other"))
              .otherwise(pl.col("product_type_name"))
              .alias("product_type_clean"),
            pl.when(pl.col("colour_group_name").is_in(rare_col))
              .then(pl.lit("Other"))
              .otherwise(pl.col("colour_group_name"))
              .alias("colour_group_clean"),
        )

        for col in ["product_type_clean", "colour_group_clean"]:
            df = df.with_columns(pl.col(col).cast(pl.Categorical))

        # 描述文本特征
        cleaned = _clean_text_vectorized(df["detail_desc"])
        df = df.with_columns(
            cleaned.str.len_chars().fill_null(0).cast(pl.Float32).alias("desc_length")
        )

        if self.tfidf_keywords_:
            pattern = "|".join(self.tfidf_keywords_)
            match_count = cleaned.str.count_matches(pattern).fill_null(0)
            df = df.with_columns(
                match_count.cast(pl.Float32).alias("keyword_match_count"),
                (match_count.cast(pl.Float32)
                 / pl.max_horizontal(cleaned.str.len_chars(), 1))
                .fill_null(0.0)
                .alias("keyword_density"),
            )

        return df

    def get_tfidf_keywords(self):
        return self.tfidf_keywords_


# ── TransactionCleaner ────────────────────────────────

class TransactionCleaner(BaseEstimator, TransformerMixin):
    """交易表清洗 Transformer"""

    def __init__(self):
        self.price_q01_ = None
        self.price_q99_ = None

    def fit(self, X, y=None):
        self.price_q01_ = X["price"].quantile(0.01)
        self.price_q99_ = X["price"].quantile(0.99)
        return self

    def transform(self, X, filter_price=True):
        season_map = {
            1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
            6: "Summer", 7: "Summer", 8: "Summer",
            9: "Autumn", 10: "Autumn", 11: "Autumn", 12: "Winter",
        }

        q01 = self.price_q01_
        q99 = self.price_q99_

        df = X.with_columns(
            pl.col("t_dat").dt.month()
              .replace_strict(season_map, default="Unknown")
              .cast(pl.Categorical)
              .alias("season"),
        )
        if filter_price:
            n_before = len(X)
            df = df.filter(
                (pl.col("price") >= q01) & (pl.col("price") <= q99)
            )
            n_dropped = n_before - len(df)
            if n_dropped > 0:
                logger.info(f"  TransactionCleaner: 过滤 {n_dropped:,} 行异常价格 "
                      f"({n_dropped/n_before*100:.2f}%), 范围 [{q01:.2f}, {q99:.2f}]")
        return df
