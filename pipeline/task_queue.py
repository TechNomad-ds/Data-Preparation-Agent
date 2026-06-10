"""Thread-safe progress tracking for pipeline task execution."""

from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)


class TaskQueue:
    """Thread-safe progress counters for completed and failed tasks."""

    def __init__(self, max_concurrent: int):
        self._max_concurrent = max_concurrent
        self._lock = threading.Lock()
        self._completed = 0
        self._failed = 0
        self._total = 0

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    @property
    def completed_count(self) -> int:
        return self._completed

    @property
    def failed_count(self) -> int:
        return self._failed

    @property
    def total_count(self) -> int:
        return self._total

    def enqueue_all(self, tasks: list[Any]) -> None:
        """Register tasks (for progress tracking)."""
        with self._lock:
            self._total += len(tasks)

    def mark_completed(self) -> None:
        """Record a completed task."""
        with self._lock:
            self._completed += 1

    def mark_failed(self) -> None:
        """Record a failed task."""
        with self._lock:
            self._failed += 1

    def summary(self) -> str:
        """Return a human-readable progress summary."""
        done = self._completed + self._failed
        remaining = self._total - done
        return (
            f"Progress: {done}/{self._total} "
            f"(completed={self._completed}, failed={self._failed}, "
            f"remaining={remaining})"
        )
