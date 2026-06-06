"""
通道 4: 用户画像召回（人口统计冷启动）

基于用户人口统计特征的画像召回，为每个用户找到同画像人群
（age_group + club_member_status）的热门商品，
解决冷启动用户无历史记录时的召回空白。
"""
import polars as pl
from datetime import timedelta
from collections import defaultdict

from .base import AbstractRecallChannel


class UserProfileRecall(AbstractRecallChannel):
    """基于用户人口统计特征的画像召回

    为每个用户找到同画像人群（age_group + club_member_status）的热门商品，
    解决冷启动用户无历史记录时的召回空白。
    """

    channel_name = "profile"

    def __init__(self, customers, history, articles=None, user_index=None):
        self.customers = customers
        self.history = history
        self.articles = articles

        self._profile_index = defaultdict(list)
        self._profile_pop = {}
        self._profile_trending = {}
        self._user_profiles = {}   # int_uid → int_profile
        self._profile_names = []   # int_profile → profile_key
        self._global_pop = []
        if user_index is not None:
            self._uid_map = user_index.uid_map
        else:
            self._uid_map = {}
        self._build(user_index)

    def _build(self, user_index=None):
        max_date = self.history["t_dat"].max()

        # 用原始列构建画像：age分桶 + 人口特征
        cust = self.customers.with_columns(
            pl.col("customer_id").cast(pl.Utf8),
            # age → 7 个桶
            pl.when(pl.col("age") < 18).then(pl.lit("0-17"))
            .when(pl.col("age") < 26).then(pl.lit("18-25"))
            .when(pl.col("age") < 36).then(pl.lit("26-35"))
            .when(pl.col("age") < 46).then(pl.lit("36-45"))
            .when(pl.col("age") < 56).then(pl.lit("46-55"))
            .when(pl.col("age") < 66).then(pl.lit("56-65"))
            .otherwise(pl.lit("66+")).alias("_age_bucket"),
            pl.col("FN").fill_null(0).cast(pl.Int8).cast(pl.Utf8).alias("_fn_str"),
            pl.col("Active").fill_null(0).cast(pl.Int8).cast(pl.Utf8).alias("_active_str"),
            pl.col("club_member_status").fill_null("Unknown").alias("_club_str"),
            pl.col("fashion_news_frequency").fill_null("Unknown").alias("_fashion_str"),
        )
        profile_cols = ["_age_bucket", "_club_str", "_fashion_str", "_fn_str", "_active_str"]
        history_uid_col = self.history["customer_id"].unique().cast(pl.Utf8)
        cust_df = cust.select(["customer_id"] + profile_cols).filter(
            pl.col("customer_id").is_in(history_uid_col))

        cust_df = cust_df.with_columns(
            pl.concat_str(profile_cols, separator="|").alias("_profile")
        )

        # profile key → int 编码
        unique_profiles = cust_df["_profile"].unique().to_list()
        self._profile_names = [str(p) for p in unique_profiles]
        profile_to_int = {str(pk): i for i, pk in enumerate(unique_profiles)}

        # 向量化处理：批量获取 customer_id 和 _profile
        cust_subset = cust_df.select(["customer_id", "_profile"])
        uids = [str(uid) for uid in cust_subset["customer_id"].to_list()]
        profiles = [str(pk) for pk in cust_subset["_profile"].to_list()]

        for uid_str, pk_str in zip(uids, profiles):
            if user_index is not None:
                int_uid = user_index.uid_map.get(uid_str)
                if int_uid is None:
                    continue
            else:
                int_uid = len(self._uid_map)
                self._uid_map[uid_str] = int_uid

            pk_int = profile_to_int[pk_str]
            self._user_profiles[int_uid] = pk_int
            self._profile_index[pk_int].append(int_uid)

        # ── 单次 group_by 计算所有画像分群的热门 ──
        h_with_profile = (
            self.history.lazy().select(["customer_id", "article_id", "t_dat"])
            .with_columns(pl.col("customer_id").cast(pl.Utf8))
            .join(cust_df.lazy().select(["customer_id", "_profile"]), on="customer_id", how="inner")
        )

        profile_pop_df = (
            h_with_profile.group_by(["_profile", "article_id"])
            .len()
            .sort(["_profile", "len"], descending=[False, True])
            .collect(streaming=True)
        )
        for pk, group in profile_pop_df.group_by("_profile"):
            if isinstance(group, pl.DataFrame):
                pk_int = profile_to_int.get(str(pk[0]) if isinstance(pk, tuple) else str(pk))
                aid_list = group["article_id"].to_list()
                if pk_int is not None:
                    self._profile_pop[pk_int] = aid_list[:200]

        profile_trend_df = (
            h_with_profile.filter(pl.col("t_dat") >= max_date - timedelta(days=30))
            .group_by(["_profile", "article_id"])
            .len()
            .sort(["_profile", "len"], descending=[False, True])
            .collect(streaming=True)
        )
        for pk, group in profile_trend_df.group_by("_profile"):
            if isinstance(group, pl.DataFrame):
                pk_int = profile_to_int.get(str(pk[0]) if isinstance(pk, tuple) else str(pk))
                if pk_int is not None:
                    self._profile_trending[pk_int] = group["article_id"].to_list()[:100]

        self._global_pop = (
            self.history["article_id"].value_counts().head(200)["article_id"].to_list()
        )

        self.customers = None
        self.history = None

    def recall_one(self, user_id: str, k: int = 200) -> list[int]:
        int_uid = self._uid_map.get(str(user_id))
        if int_uid is None:
            return self._global_pop[:k]
        profile = self._user_profiles.get(int_uid, -1)
        pop = self._profile_pop.get(profile, self._global_pop)
        trending = self._profile_trending.get(profile, self._global_pop)
        result = list(dict.fromkeys(trending + pop))
        return result[:k]

    def recall_many(self, user_ids: list, k: int = 200) -> dict[str, list[int]]:
        """批量召回：dict 查找 + 去重合并，按 profile 分组减少重复计算"""
        result = {}
        global_pop = self._global_pop
        for uid in user_ids:
            uid_str = str(uid)
            int_uid = self._uid_map.get(uid_str)
            if int_uid is None:
                result[uid_str] = global_pop[:k]
                continue
            profile = self._user_profiles.get(int_uid, -1)
            pop = self._profile_pop.get(profile, global_pop)
            trending = self._profile_trending.get(profile, global_pop)
            merged = list(dict.fromkeys(trending + pop))
            if merged:
                result[uid_str] = merged[:k]
        return result

    # ── 通道状态缓存 ──

    def save(self, cache_dir: str):
        import os, json, pathlib
        pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
        state = {
            "profile_pop": {str(k): v for k, v in self._profile_pop.items()},
            "profile_trending": {str(k): v for k, v in self._profile_trending.items()},
            "profile_index": {str(k): v for k, v in self._profile_index.items()},
            "user_profiles": {str(k): v for k, v in self._user_profiles.items()},
            "profile_names": self._profile_names,
            "global_pop": self._global_pop,
        }
        with open(os.path.join(cache_dir, "state.json"), "w") as f:
            json.dump(state, f)

    @classmethod
    def from_cache(cls, cache_dir: str, user_index=None):
        import os, json
        from collections import defaultdict
        obj = cls.__new__(cls)
        obj.customers = None
        obj.history = None
        obj.articles = None
        with open(os.path.join(cache_dir, "state.json")) as f:
            s = json.load(f)
        obj._profile_pop = {int(k): v for k, v in s["profile_pop"].items()}
        obj._profile_trending = {int(k): v for k, v in s["profile_trending"].items()}
        obj._profile_index = defaultdict(list)
        for k, v in s["profile_index"].items():
            obj._profile_index[int(k)] = v
        obj._user_profiles = {int(k): v for k, v in s["user_profiles"].items()}
        obj._profile_names = s["profile_names"]
        obj._global_pop = s["global_pop"]
        if user_index is not None:
            obj._uid_map = user_index.uid_map
        else:
            obj._uid_map = {}
        return obj
