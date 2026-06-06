"""
内存管理工具：上下文管理器 + weakref + 内存跟踪

用于管理大对象的生命周期，防止内存泄漏
"""
import gc
import sys
import weakref
import contextlib
from typing import Any, Optional, Callable, TypeVar
from dataclasses import dataclass
from time import perf_counter
import tracemalloc


T = TypeVar('T')


@dataclass
class MemoryStats:
    """内存统计信息"""
    rss_mb: float  # 常驻内存 (MB)
    heap_mb: float  # 堆内存 (MB)
    objects: int  # Python 对象数量
    timestamp: float  # 记录时间


class MemoryTracker:
    """内存跟踪器：记录内存使用变化"""

    def __init__(self, enable_tracemalloc: bool = False):
        """
        Parameters
        ----------
        enable_tracemalloc : bool
            是否启用 tracemalloc 详细跟踪（会有性能开销）
        """
        self.enable_tracemalloc = enable_tracemalloc
        self.snapshots = []
        self._start_time = perf_counter()

    def start(self) -> None:
        """开始跟踪内存"""
        if self.enable_tracemalloc:
            tracemalloc.start()
        self.record("start")

    def stop(self) -> None:
        """停止跟踪"""
        self.record("stop")
        if self.enable_tracemalloc:
            tracemalloc.stop()

    def record(self, label: str = "") -> MemoryStats:
        """记录当前内存状态"""
        # 获取常驻内存
        if sys.platform == "linux":
            try:
                with open("/proc/self/status") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            rss_kb = int(line.split()[1])
                            rss_mb = rss_kb / 1024
                            break
            except Exception:
                rss_mb = 0.0
        else:
            # 非 Linux 系统，近似估算
            rss_mb = 0.0

        # 获取 Python 堆内存
        import psutil
        process = psutil.Process()
        heap_mb = process.memory_info().rss / (1024 * 1024)

        # Python 对象数量
        n_objects = len(gc.get_objects())

        stats = MemoryStats(
            rss_mb=rss_mb,
            heap_mb=heap_mb,
            objects=n_objects,
            timestamp=perf_counter() - self._start_time,
        )

        self.snapshots.append((label, stats))
        return stats

    def diff(self, from_label: str, to_label: str) -> dict[str, float]:
        """计算两个标签之间的内存差异"""
        from_stats = None
        to_stats = None

        for label, stats in self.snapshots:
            if label == from_label:
                from_stats = stats
            elif label == to_label:
                to_stats = stats

        if from_stats is None or to_stats is None:
            raise ValueError(f"找不到标签: {from_label} 或 {to_label}")

        return {
            "heap_mb_diff": to_stats.heap_mb - from_stats.heap_mb,
            "objects_diff": to_stats.objects - from_stats.objects,
            "time_elapsed": to_stats.timestamp - from_stats.timestamp,
        }

    def report(self) -> str:
        """生成内存使用报告"""
        lines = ["Memory Usage Report:", "=" * 50]

        prev_stats = None
        for label, stats in self.snapshots:
            if prev_stats is not None:
                heap_diff = stats.heap_mb - prev_stats.heap_mb
                obj_diff = stats.objects - prev_stats.objects
                diff_str = f" (Δ {heap_diff:+.1f} MB, {obj_diff:+,} objects)"
            else:
                diff_str = ""

            lines.append(
                f"[{stats.timestamp:6.2f}s] {label:20s}: "
                f"{stats.heap_mb:7.1f} MB, {stats.objects:,} objects{diff_str}"
            )
            prev_stats = stats

        return "\n".join(lines)


@contextlib.contextmanager
def memory_tracker(label: str = "operation", enable_tracemalloc: bool = False):
    """内存跟踪上下文管理器

    Usage:
        with memory_tracker("feature_building"):
            # 执行操作
            build_features()
    """
    tracker = MemoryTracker(enable_tracemalloc)
    tracker.start()
    try:
        yield tracker
    finally:
        tracker.stop()
        print(tracker.report())


class ResourceManager:
    """资源管理器：使用 weakref 自动清理大对象"""

    def __init__(self):
        self._resources: dict[str, weakref.ref] = {}
        self._finalizers: dict[str, Callable] = {}

    def register(self, name: str, obj: Any, finalizer: Optional[Callable] = None) -> None:
        """注册资源对象

        Parameters
        ----------
        name : str
            资源名称
        obj : Any
            资源对象
        finalizer : Callable, optional
            对象被垃圾回收时执行的清理函数
        """
        # 创建弱引用，带有回调
        def cleanup(ref):
            print(f"[ResourceManager] {name} 已被垃圾回收")

            # 执行自定义清理逻辑
            if name in self._finalizers:
                try:
                    self._finalizers[name]()
                except Exception as e:
                    print(f"[ResourceManager] 清理 {name} 时出错: {e}")
                finally:
                    del self._finalizers[name]

            # 从管理器中移除
            if name in self._resources:
                del self._resources[name]

        self._resources[name] = weakref.ref(obj, cleanup)
        if finalizer is not None:
            self._finalizers[name] = finalizer

    def get(self, name: str) -> Optional[Any]:
        """获取资源对象（可能已失效）"""
        ref = self._resources.get(name)
        if ref is None:
            return None
        return ref()

    def cleanup(self, name: str) -> bool:
        """手动清理资源"""
        ref = self._resources.get(name)
        if ref is None:
            return False

        obj = ref()
        if obj is not None:
            del obj

        del self._resources[name]
        if name in self._finalizers:
            del self._finalizers[name]

        return True

    def cleanup_all(self) -> int:
        """清理所有资源"""
        count = 0
        names = list(self._resources.keys())
        for name in names:
            if self.cleanup(name):
                count += 1
        return count

    def __len__(self) -> int:
        """当前管理的资源数量"""
        return len(self._resources)


@contextlib.contextmanager
def managed_memory(objects: dict[str, Any]):
    """托管多个大对象的上下文管理器

    Usage:
        with managed_memory({"df": large_df, "model": model}):
            # 使用对象
            process_data(df)

        # 退出时自动清理
    """
    manager = ResourceManager()
    for name, obj in objects.items():
        manager.register(name, obj)

    try:
        yield {name: manager.get(name) for name in objects}
    finally:
        manager.cleanup_all()
        # 强制垃圾回收
        gc.collect()


def measure_memory_usage(func: Callable, *args, **kwargs) -> tuple[Any, MemoryStats]:
    """测量函数执行期间的内存使用

    Returns
    -------
    result : Any
        函数返回值
    after : MemoryStats
        执行后的内存状态
    """
    tracker = MemoryTracker()
    tracker.start()

    before = tracker.record("before")
    result = func(*args, **kwargs)
    after = tracker.record("after")

    tracker.stop()

    diff = tracker.diff("before", "after")
    print(f"[Memory] {func.__name__}: Δ {diff['heap_mb_diff']:+.1f} MB in {diff['time_elapsed']:.2f}s")

    return result, after


def get_object_size(obj: Any) -> int:
    """估算对象占用的内存（字节）

    使用 sys.getsizeof，但注意这不包括子对象的内存
    """
    size = sys.getsizeof(obj)

    if isinstance(obj, (list, tuple, set, frozenset)):
        size += sum(get_object_size(x) for x in obj)
    elif isinstance(obj, dict):
        size += sum(get_object_size(k) + get_object_size(v) for k, v in obj.items())
    # 注意：避免递归过深，这里不深入嵌套对象

    return size


def format_size(bytes: int) -> str:
    """格式化字节大小为易读格式"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes < 1024:
            return f"{bytes:.1f} {unit}"
        bytes /= 1024
    return f"{bytes:.1f} TB"