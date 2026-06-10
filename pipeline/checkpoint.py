"""Checkpoint management — atomic read/write for resume support.

Each model gets its own checkpoint JSON file:
{
    "model_name": "Qwen3.5-9B",
    "timestamp": "20260610_143000",
    "total_tasks": 63,
    "completed": ["strict__per_domain_Law_md_5", ...],
    "failed": [{"task_id": "...", "error": "..."}],
    "sampled_files": {
        "strict__per_domain_Law_md_5": ["file1.md", "file3.md", ...]
    }
}
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Per-model checkpoint with atomic writes (write-to-tmp + rename).

    Thread-safe: all load-modify-save cycles are protected by a lock
    to prevent lost updates from concurrent ThreadPoolExecutor workers.
    """

    def __init__(self, checkpoint_dir: Path, model_name: str):
        self.checkpoint_dir = checkpoint_dir
        self.model_name = model_name
        # Sanitize model name for filename
        safe_name = model_name.replace("/", "_").replace(".", "_")
        self.checkpoint_path = checkpoint_dir / f"checkpoint_{safe_name}.json"
        self._lock = threading.Lock()

    def load(self) -> dict[str, Any]:
        """Load checkpoint data, or return empty structure if none exists."""
        if self.checkpoint_path.exists():
            with open(self.checkpoint_path, encoding="utf-8") as f:
                return json.load(f)
        return {
            "model_name": self.model_name,
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "total_tasks": 0,
            "completed": [],
            "failed": [],
            "sampled_files": {},
        }

    def save(self, state: dict[str, Any]) -> None:
        """Atomic write: write to temp file, then rename."""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        state["timestamp"] = datetime.now().strftime("%Y%m%d_%H%M%S")

        tmp_path = self.checkpoint_path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        tmp_path.replace(self.checkpoint_path)

    def initialize(self, total_tasks: int, sampled_files: dict[str, list[str]]) -> None:
        """Create initial checkpoint if it doesn't exist."""
        if self.checkpoint_path.exists():
            logger.info(f"Checkpoint exists, skipping init: {self.checkpoint_path}")
            return
        state = {
            "model_name": self.model_name,
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "total_tasks": total_tasks,
            "completed": [],
            "failed": [],
            "sampled_files": sampled_files,
        }
        self.save(state)
        logger.info(f"Checkpoint created: {self.checkpoint_path} ({total_tasks} tasks)")

    def mark_completed(self, task_id: str) -> None:
        """Mark a task as completed and remove from failed if present."""
        with self._lock:
            state = self.load()
            if task_id not in state["completed"]:
                state["completed"].append(task_id)
            # Remove from failed if it was there
            state["failed"] = [
                f for f in state["failed"] if f.get("task_id") != task_id
            ]
            self.save(state)

    def mark_failed(self, task_id: str, error: str) -> None:
        """Record a task failure."""
        with self._lock:
            state = self.load()
            state["failed"].append({"task_id": task_id, "error": error})
            self.save(state)

    def is_completed(self, task_id: str) -> bool:
        """Check if a task has been completed."""
        state = self.load()
        return task_id in state.get("completed", [])

    def get_completed_set(self) -> set[str]:
        """Return set of completed task IDs."""
        state = self.load()
        return set(state.get("completed", []))

    def get_sampled_files_map(self) -> dict[str, list[str]]:
        """Return the sampled_files mapping from checkpoint."""
        state = self.load()
        return state.get("sampled_files", {})

    def get_pending_tasks(self, all_task_ids: list[str]) -> list[str]:
        """Return task IDs that haven't been completed yet."""
        completed = self.get_completed_set()
        return [tid for tid in all_task_ids if tid not in completed]

    def summary(self) -> str:
        """Return a human-readable summary of checkpoint state."""
        state = self.load()
        total = state.get("total_tasks", 0)
        completed = len(state.get("completed", []))
        failed = len(state.get("failed", []))
        return (
            f"Checkpoint: {completed}/{total} completed, "
            f"{failed} failed, {total - completed - failed} pending"
        )
