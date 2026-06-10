"""Trajectory ZIP download, organization, and extraction.

Output structure:
    trajectories/
    └── {model_name}/
        └── {config_name}/
            └── {combo_id}/
                ├── trajectory.zip        # original download
                ├── events/               # extracted event JSONs
                └── metadata.json         # run metadata
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from datetime import datetime
from pathlib import Path

from pipeline.configs.models import TaskUnit

logger = logging.getLogger(__name__)


class TrajectoryCollector:
    """Collect, organize, and extract trajectory ZIP files."""

    def __init__(self, trajectories_dir: Path):
        self.trajectories_dir = trajectories_dir

    def get_output_dir(self, task: TaskUnit) -> Path:
        """Get the output directory for a task's trajectory."""
        return (
            self.trajectories_dir
            / task.model_name
            / task.config_name
            / task.sampling_combo.combo_id
        )

    def save_trajectory(
        self,
        task: TaskUnit,
        zip_bytes: bytes,
        elapsed_seconds: float = 0.0,
        error: str | None = None,
    ) -> Path:
        """Save a trajectory ZIP and extract its contents.

        Args:
            task: The TaskUnit this trajectory belongs to.
            zip_bytes: Raw ZIP bytes from the download endpoint.
            elapsed_seconds: Wall time of the task run.
            error: Error message if the task failed.

        Returns:
            Path to the output directory.
        """
        out_dir = self.get_output_dir(task)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save raw ZIP
        zip_path = out_dir / "trajectory.zip"
        zip_path.write_bytes(zip_bytes)
        logger.info(f"Saved trajectory ZIP: {zip_path} ({len(zip_bytes)} bytes)")

        # Extract events
        self._extract_events(zip_bytes, out_dir)

        # Write metadata (atomic)
        self._write_metadata(out_dir, task, elapsed_seconds, error)
        return out_dir

    def save_failed_metadata(self, task: TaskUnit, error: str, elapsed_seconds: float = 0.0) -> Path:
        """Write metadata for a failed task (no trajectory ZIP)."""
        out_dir = self.get_output_dir(task)
        out_dir.mkdir(parents=True, exist_ok=True)
        self._write_metadata(out_dir, task, elapsed_seconds, error, status="failed")
        return out_dir

    def _write_metadata(
        self,
        out_dir: Path,
        task: TaskUnit,
        elapsed_seconds: float,
        error: str | None = None,
        status: str | None = None,
    ) -> None:
        """Write metadata.json with atomic tmp+rename."""
        metadata = {
            "task_id": task.task_id,
            "model_name": task.model_name,
            "config_name": task.config_name,
            "combo_id": task.sampling_combo.combo_id,
            "domains": task.sampling_combo.domains,
            "sample_size": task.sampling_combo.sample_size,
            "is_mixed": task.sampling_combo.is_mixed,
            "sampled_files": task.sampled_files,
            "collected_at": datetime.now().isoformat(),
            "elapsed_seconds": elapsed_seconds,
            "error": error,
        }
        if status:
            metadata["status"] = status

        meta_path = out_dir / "metadata.json"
        tmp_path = meta_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
        tmp_path.replace(meta_path)

    @staticmethod
    def _extract_events(zip_bytes: bytes, out_dir: Path) -> int:
        """Extract event JSON files from the trajectory ZIP.

        Uses safe extraction (no path traversal) by validating each
        entry resolves inside the output directory.

        Returns the number of event files extracted.
        """
        events_dir = out_dir / "events"
        count = 0
        try:
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                for name in zf.namelist():
                    # Skip entries that would escape the output dir
                    target = (out_dir / name).resolve()
                    if not str(target).startswith(str(out_dir.resolve())):
                        logger.warning(f"Skipping path-traversal entry: {name}")
                        continue

                    if name.startswith("events/") and name.endswith(".json"):
                        zf.extract(name, out_dir)
                        count += 1
                    elif "/" not in name and name.endswith(".json"):
                        zf.extract(name, out_dir)
        except zipfile.BadZipFile:
            logger.warning(f"Bad ZIP file for {out_dir}, skipping extraction")
        except Exception as e:
            logger.warning(f"Error extracting ZIP for {out_dir}: {e}")

        logger.debug(f"Extracted {count} event files to {events_dir}")
        return count
