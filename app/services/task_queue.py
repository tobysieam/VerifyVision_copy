"""线程池任务调度器：为检测任务提供异步执行与状态跟踪。"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

logger = logging.getLogger(__name__)


class TaskQueue:
    """轻量级线程池封装，按 task_id 跟踪后台任务。"""

    def __init__(self, max_workers: int = 2, *, prefix: str = "vv-task") -> None:
        self.max_workers = max(1, int(max_workers))
        self._executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix=prefix)
        self._futures: dict[str, Future[Any]] = {}
        self._lock = threading.Lock()
        self._closed = False

    def submit(self, task_id: str, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
        """提交后台任务并登记 future。"""
        if self._closed:
            raise RuntimeError("任务队列已关闭")
        future = self._executor.submit(func, *args, **kwargs)
        with self._lock:
            self._futures[task_id] = future
        return future

    def is_running(self, task_id: str) -> bool:
        with self._lock:
            future = self._futures.get(task_id)
        return future is not None and not future.done()

    def result(self, task_id: str, timeout: float | None = None) -> Any:
        with self._lock:
            future = self._futures.get(task_id)
        if future is None:
            raise KeyError(f"未找到任务: {task_id}")
        return future.result(timeout=timeout)

    def wait(self, task_id: str, timeout: float = 30.0) -> bool:
        """等待任务完成，超时返回 False。"""
        with self._lock:
            future = self._futures.get(task_id)
        if future is None:
            return False
        try:
            future.result(timeout=timeout)
            return True
        except TimeoutError:
            return False

    def discard(self, task_id: str) -> bool:
        with self._lock:
            return self._futures.pop(task_id, None) is not None

    def pending_count(self) -> int:
        with self._lock:
            return sum(1 for future in self._futures.values() if not future.done())

    def active_task_ids(self) -> list[str]:
        with self._lock:
            return [task_id for task_id, future in self._futures.items() if not future.done()]

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=wait, cancel_futures=False)


_DEFAULT_QUEUE: TaskQueue | None = None
_QUEUE_LOCK = threading.Lock()


def get_task_queue(max_workers: int = 2) -> TaskQueue:
    """获取进程级默认任务队列。"""
    global _DEFAULT_QUEUE
    with _QUEUE_LOCK:
        if _DEFAULT_QUEUE is None:
            _DEFAULT_QUEUE = TaskQueue(max_workers=max_workers)
        return _DEFAULT_QUEUE


def reset_task_queue() -> None:
    """关闭并清空默认任务队列（主要用于测试收尾）。"""
    global _DEFAULT_QUEUE
    with _QUEUE_LOCK:
        if _DEFAULT_QUEUE is not None:
            _DEFAULT_QUEUE.shutdown(wait=True)
        _DEFAULT_QUEUE = None
