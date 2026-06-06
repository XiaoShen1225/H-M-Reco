"""
统一日志系统 - 基于 structlog

特性：
- 结构化日志（JSON 格式）
- 多级别日志（DEBUG, INFO, WARNING, ERROR）
- 上下文信息自动绑定
- 性能指标跟踪
- 彩色控制台输出
- 文件日志轮转
"""
import sys
import logging
from typing import Any, Optional
from pathlib import Path
from datetime import datetime
import json

try:
    import structlog
    HAS_STRUCTLOG = True
except ImportError:
    HAS_STRUCTLOG = False
    # 降级到标准 logging
    import logging as std_logging


class StructuredLogger:
    """结构化日志记录器"""

    def __init__(
        self,
        name: str,
        level: str = "INFO",
        output_dir: Optional[str] = None,
        enable_json: bool = False,
        enable_console: bool = True,
    ):
        """
        Parameters
        ----------
        name : str
            日志记录器名称
        level : str
            日志级别（DEBUG, INFO, WARNING, ERROR）
        output_dir : str, optional
            日志文件目录
        enable_json : bool
            是否启用 JSON 输出（用于 ELK 等）
        enable_console : bool
            是否启用控制台输出
        """
        self.name = name
        self.level = level
        self.output_dir = Path(output_dir) if output_dir else None
        self.enable_json = enable_json
        self.enable_console = enable_console
        self._context = {}

        if HAS_STRUCTLOG:
            self._setup_structlog()
        else:
            self._setup_std_logging()

    def _setup_structlog(self):
        """配置 structlog"""
        import structlog
        from structlog.types import Processor

        # 处理器链
        processors: list[Processor] = [
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
        ]

        # 添加上下文绑定
        if self._context:
            processors.append(lambda logger, method_name, event_dict: {
                **event_dict,
                **self._context,
            })

        # 格式化器
        if self.enable_json:
            processors.append(structlog.processors.JSONRenderer())
        else:
            # 彩色控制台输出
            if self.enable_console and sys.stderr.isatty():
                try:
                    from rich.console import Console
                    from rich.logging import RichHandler

                    console = Console(stderr=True)
                    processors.append(
                        structlog.dev.ConsoleRenderer(
                            colors=True,
                            exception_formatter=structlog.dev.plain_traceback,
                        )
                    )
                except ImportError:
                    processors.append(structlog.dev.ConsoleRenderer())
            else:
                processors.append(structlog.dev.ConsoleRenderer())

        # 配置 structlog
        structlog.configure(
            processors=processors,
            context_class=dict,
            logger_factory=structlog.stdlib.LoggerFactory(),
            wrapper_class=structlog.stdlib.BoundLogger,
            cache_logger_on_first_use=True,
        )

        # 配置标准日志
        logging.basicConfig(
            format="%(message)s",
            stream=sys.stderr,
        )

        self.logger = structlog.get_logger(self.name)
        self.logger.setLevel(getattr(logging, self.level))

    def _setup_std_logging(self):
        """配置标准 logging（降级方案）"""
        self.logger = std_logging.getLogger(self.name)
        self.logger.setLevel(getattr(std_logging, self.level))

        handler = std_logging.StreamHandler(sys.stderr)
        handler.setLevel(getattr(std_logging, self.level))
        formatter = std_logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)

    def bind(self, **kwargs) -> "StructuredLogger":
        """绑定上下文信息

        Returns
        -------
        StructuredLogger
            返回 self 以支持链式调用
        """
        self._context.update(kwargs)

        if HAS_STRUCTLOG:
            self.logger = self.logger.bind(**kwargs)

        return self

    def unbind(self, *keys) -> "StructuredLogger":
        """解绑上下文信息"""
        for key in keys:
            self._context.pop(key, None)

        return self

    def debug(self, msg: str, **kwargs):
        """记录 DEBUG 级别日志"""
        kwargs.pop("flush", None)
        self.logger.debug(msg, **kwargs)

    def info(self, msg: str, **kwargs):
        """记录 INFO 级别日志"""
        kwargs.pop("flush", None)
        self.logger.info(msg, **kwargs)

    def warning(self, msg: str, **kwargs):
        """记录 WARNING 级别日志"""
        kwargs.pop("flush", None)
        self.logger.warning(msg, **kwargs)

    def error(self, msg: str, **kwargs):
        """记录 ERROR 级别日志"""
        kwargs.pop("flush", None)
        self.logger.error(msg, **kwargs)

    def critical(self, msg: str, **kwargs):
        """记录 CRITICAL 级别日志"""
        kwargs.pop("flush", None)
        self.logger.critical(msg, **kwargs)

    def exception(self, msg: str, **kwargs):
        """记录异常（自动包含堆栈跟踪）"""
        self.logger.exception(msg, **kwargs)


class PerformanceLogger:
    """性能日志记录器"""

    def __init__(self, logger: StructuredLogger):
        self.logger = logger

    def log_operation(
        self,
        operation: str,
        duration_seconds: float,
        **kwargs
    ):
        """记录操作性能

        Parameters
        ----------
        operation : str
            操作名称
        duration_seconds : float
            持续时间（秒）
        **kwargs : dict
            其他上下文信息
        """
        self.logger.info(
            f"operation_completed",
            operation=operation,
            duration_seconds=round(duration_seconds, 3),
            **kwargs,
        )

    def log_stage(
        self,
        stage: str,
        status: str,
        **kwargs
    ):
        """记录阶段状态

        Parameters
        ----------
        stage : str
            阶段名称
        status : str
            状态（started, completed, failed）
        **kwargs : dict
            其他上下文信息
        """
        self.logger.info(
            f"stage_{status}",
            stage=stage,
            status=status,
            timestamp=datetime.now().isoformat(),
            **kwargs,
        )


class MetricsLogger:
    """指标日志记录器（用于 Prometheus 等时序数据库）"""

    def __init__(self, logger: StructuredLogger):
        self.logger = logger
        self._metrics = {}

    def increment(self, name: str, value: float = 1.0, **tags):
        """增量计数器"""
        if name not in self._metrics:
            self._metrics[name] = 0.0
        self._metrics[name] += value

        self.logger.debug(
            "metric_increment",
            metric_name=name,
            value=value,
            cumulative=self._metrics[name],
            **tags,
        )

    def gauge(self, name: str, value: float, **tags):
        """设置仪表盘值"""
        self._metrics[name] = value

        self.logger.debug(
            "metric_gauge",
            metric_name=name,
            value=value,
            **tags,
        )

    def histogram(self, name: str, value: float, **tags):
        """记录直方图值"""
        self.logger.debug(
            "metric_histogram",
            metric_name=name,
            value=value,
            **tags,
        )

    def get_all_metrics(self) -> dict[str, float]:
        """获取所有指标"""
        return self._metrics.copy()


# 全局日志记录器
_global_logger: Optional[StructuredLogger] = None


def get_logger(
    name: str = "hm_recommender",
    level: str = "INFO",
    **kwargs
) -> StructuredLogger:
    """获取全局日志记录器

    Parameters
    ----------
    name : str
        日志记录器名称
    level : str
        日志级别
    **kwargs : dict
        传递给 StructuredLogger 的其他参数

    Returns
    -------
    StructuredLogger
        日志记录器实例
    """
    global _global_logger

    if _global_logger is None:
        from ..config import OUTPUT_DIR

        _global_logger = StructuredLogger(
            name=name,
            level=level,
            output_dir=OUTPUT_DIR,
            **kwargs,
        )

    return _global_logger


def setup_logging(
    level: str = "INFO",
    enable_json: bool = False,
    log_dir: Optional[str] = None,
) -> StructuredLogger:
    """设置全局日志系统

    Parameters
    ----------
    level : str
        日志级别
    enable_json : bool
        是否启用 JSON 输出
    log_dir : str, optional
        日志目录

    Returns
    -------
    StructuredLogger
        配置好的日志记录器
    """
    global _global_logger

    if log_dir is None:
        from ..config import OUTPUT_DIR
        log_dir = OUTPUT_DIR

    _global_logger = StructuredLogger(
        name="hm_recommender",
        level=level,
        output_dir=log_dir,
        enable_json=enable_json,
    )

    return _global_logger


# 上下文管理器
from contextlib import contextmanager


@contextmanager
def log_context(
    logger: StructuredLogger,
    operation: str,
    **context
):
    """日志上下文管理器

    Usage:
        with log_context(logger, "data_loading", batch_id=123):
            load_data()

    自动记录开始/结束时间和异常
    """
    import time

    logger.info(f"{operation}_started", **context)

    start_time = time.perf_counter()
    try:
        yield logger

        duration = time.perf_counter() - start_time
        logger.info(
            f"{operation}_completed",
            duration_seconds=round(duration, 3),
            **context,
        )

    except Exception as e:
        duration = time.perf_counter() - start_time
        logger.exception(
            f"{operation}_failed",
            duration_seconds=round(duration, 3),
            error=str(e),
            error_type=type(e).__name__,
            **context,
        )
        raise


@contextmanager
def performance_tracking(
    logger: StructuredLogger,
    operation: str,
    **context
):
    """性能跟踪上下文管理器（用于性能基准测试）"""
    import time

    start_time = time.perf_counter()
    memory_start = None

    try:
        import psutil
        process = psutil.Process()
        memory_start = process.memory_info().rss
    except ImportError:
        pass

    try:
        yield

        duration = time.perf_counter() - start_time
        memory_end = None
        memory_delta = None

        if memory_start is not None:
            try:
                memory_end = process.memory_info().rss
                memory_delta = (memory_end - memory_start) / (1024 * 1024)  # MB
            except ImportError:
                pass

        logger.debug(
            "performance_metric",
            operation=operation,
            duration_seconds=round(duration, 3),
            memory_delta_mb=memory_delta,
            **context,
        )

    except Exception:
        raise