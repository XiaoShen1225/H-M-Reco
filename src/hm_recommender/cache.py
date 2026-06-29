"""
缓存布局：窗口化路径管理，替代 get_cache_dirs(full=bool) 布尔二分法。

三种构造方式：
    CacheLayout.from_window(0)    → output/cache/            (eval)
    CacheLayout.from_window(7)    → output/cache_cv/cutoff_7d/ (CV)
    CacheLayout.submission()      → output/cache_full/       (全量提交)
    CacheLayout.from_env()        → 读 HM_CV_CUTOFF_DAYS 环境变量
"""
import os
import pathlib
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class CacheLayout:
    """不可变缓存目录布局。

    cutoff_days=None 表示无留出窗口（全量提交模式）。
    """
    cutoff_days: Optional[int]  # None=submission, 0/7/14/...=窗口天数
    cache_dir: str
    feat_store_dir: str
    recall_cache_dir: str
    channel_cache_dir: str
    sample_store_dir: str

    @classmethod
    def from_window(cls, cutoff_days: int = 0) -> "CacheLayout":
        """Eval/CV 模式：output/cache/ 或 output/cache_cv/cutoff_{N}d/"""
        from .config import OUTPUT_DIR
        if cutoff_days == 0:
            root = str(pathlib.Path(OUTPUT_DIR) / "cache")
        else:
            root = str(pathlib.Path(OUTPUT_DIR) / f"cache_cv/cutoff_{cutoff_days}d")
        return cls._build(root, cutoff_days)

    @classmethod
    def submission(cls) -> "CacheLayout":
        """全量提交模式：output/cache_full/"""
        from .config import OUTPUT_DIR
        root = str(pathlib.Path(OUTPUT_DIR) / "cache_full")
        return cls._build(root, None)

    @classmethod
    def from_env(cls) -> "CacheLayout":
        """从环境变量 HM_CV_CUTOFF_DAYS 决定布局。未设置时默认 eval。"""
        cv = os.environ.get("HM_CV_CUTOFF_DAYS")
        if cv is not None:
            return cls.from_window(int(cv))
        return cls.from_window(0)

    @classmethod
    def _build(cls, root: str, cutoff_days: Optional[int]) -> "CacheLayout":
        return cls(
            cutoff_days=cutoff_days,
            cache_dir=root,
            feat_store_dir=str(pathlib.Path(root) / "features"),
            recall_cache_dir=str(pathlib.Path(root) / "recall"),
            channel_cache_dir=str(pathlib.Path(root) / "recall_channels"),
            sample_store_dir=str(pathlib.Path(root) / "samples"),
        )

    def ensure_dirs(self):
        """创建所有子目录。"""
        for d in [self.cache_dir, self.feat_store_dir, self.recall_cache_dir,
                  self.channel_cache_dir, self.sample_store_dir]:
            pathlib.Path(d).mkdir(parents=True, exist_ok=True)

    @property
    def is_submission(self) -> bool:
        return self.cutoff_days is None

    @property
    def is_eval(self) -> bool:
        return not self.is_submission
