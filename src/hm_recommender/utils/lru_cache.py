"""
优化的 LRU 缓存实现 — 替换 fusion.py 中的手动实现

改进：
- 使用 OrderedDict 实现 O(1) 的 LRU 操作
- 添加类型注解
- 线程安全（如需要可加锁）
"""
from collections import OrderedDict
from typing import TypeVar, Generic, Optional, Callable
from functools import wraps

K = TypeVar('K')
V = TypeVar('V')


class LRUCache(Generic[K, V]):
    """类型安全的 LRU 缓存，O(1) 时间复杂度的插入/删除/访问"""

    def __init__(self, capacity: int = 200_000):
        """初始化 LRU 缓存

        Parameters
        ----------
        capacity : int
            最大缓存条目数
        """
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.capacity = capacity
        self._cache: OrderedDict[K, V] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get(self, key: K) -> Optional[V]:
        """获取缓存值，命中时更新访问顺序

        Parameters
        ----------
        key : K
            缓存键

        Returns
        -------
        V or None
            缓存值，不存在返回 None
        """
        value = self._cache.get(key)
        if value is not None:
            # 命中：移到末尾（最近使用）
            self._cache.move_to_end(key)
            self._hits += 1
            return value
        self._misses += 1
        return None

    def put(self, key: K, value: V) -> None:
        """存入缓存，容量超限时自动淘汰最久未使用的条目

        Parameters
        ----------
        key : K
            缓存键
        value : V
            缓存值
        """
        if key in self._cache:
            # 已存在：更新值并移到末尾
            self._cache.move_to_end(key)
        else:
            # 不存在：检查容量
            if len(self._cache) >= self.capacity:
                # 移除最久未使用的（OrderedDict 开头）
                self._cache.popitem(last=False)
        self._cache[key] = value

    def __setitem__(self, key: K, value: V) -> None:
        """支持 obj[key] = value 语法，等价于 put()"""
        self.put(key, value)

    def __getitem__(self, key: K) -> V:
        """支持 obj[key] 语法，等价于 get()，KeyError 语义"""
        value = self.get(key)
        if value is None:
            raise KeyError(key)
        return value

    def __contains__(self, key: K) -> bool:
        """检查键是否存在（不更新访问顺序）"""
        return key in self._cache

    def __len__(self) -> int:
        """当前缓存大小"""
        return len(self._cache)

    def clear(self) -> None:
        """清空缓存"""
        self._cache.clear()
        self._hits = 0
        self._misses = 0

    def items(self) -> list[tuple[K, V]]:
        """返回所有键值对列表（快照，不影响访问顺序）"""
        return list(self._cache.items())

    def stats(self) -> dict[str, int]:
        """获取缓存统计信息"""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0
        return {
            "size": len(self._cache),
            "capacity": self.capacity,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 4),
        }

    def __repr__(self) -> str:
        return f"LRUCache(size={len(self)}/{self.capacity}, hit_rate={self.stats()['hit_rate']:.2%})"


def lru_cache_function(maxsize: int = 128):
    """函数级别的 LRU 缓存装饰器（替代 functools.lru_cache，提供更好的类型推断）

    Usage:
        @lru_cache_function(maxsize=1000)
        def expensive_computation(x: int) -> int:
            return x * x
    """
    def decorator(func: Callable[..., V]) -> Callable[..., V]:
        cache: dict[tuple, V] = {}
        key_list: list[tuple] = []  # 用于跟踪访问顺序

        @wraps(func)
        def wrapper(*args, **kwargs) -> V:
            # 创建可哈希的键
            key = args + tuple(sorted(kwargs.items()))

            if key in cache:
                # 命中：移到末尾
                key_list.remove(key)
                key_list.append(key)
                return cache[key]

            # 未命中：计算并缓存
            result = func(*args, **kwargs)
            cache[key] = result
            key_list.append(key)

            # 容量超限时删除最久未使用的
            if len(cache) > maxsize:
                oldest_key = key_list.pop(0)
                del cache[oldest_key]

            return result

        def clear_cache() -> None:
            """清空函数缓存"""
            cache.clear()
            key_list.clear()

        def cache_info() -> dict[str, int]:
            """获取缓存信息"""
            return {
                "size": len(cache),
                "maxsize": maxsize,
            }

        wrapper.cache_clear = clear_cache  # type: ignore
        wrapper.cache_info = cache_info  # type: ignore
        return wrapper

    return decorator