"""Sandbox file preparation — stage source data for task execution.

For each TaskUnit:
1. Create staging workspace: {staging_dir}/{task_id}/
2. Copy sampled .md files from source data to staging
3. Return the container-internal path for the initial_message template
4. Clean up after task completion

The OpenHands app server must mount the returned staging workspace as the
single sandbox workspace for that conversation. The pipeline sends this path
through the OpenHands API as workspace_mount_path.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

from pipeline.configs.models import TaskUnit

logger = logging.getLogger(__name__)


class SandboxManager:
    """Prepare and clean up staging directories for task source data."""

    def __init__(self, staging_dir: Path, source_data_dir: Path):
        self.staging_dir = staging_dir
        self.source_data_dir = source_data_dir

    def prepare_source_files(
        self,
        task: TaskUnit,
        source_data: dict[str, list[Path]],
    ) -> tuple[Path, str]:
        """Stage source files for a task.

        Args:
            task: The TaskUnit to prepare.
            source_data: {domain: [file_path, ...]} mapping.

        Returns:
            (staging_workspace_dir, container_source_dir)
            - staging_workspace_dir: host path to mount as /workspace
            - container_source_dir: path to use in the sandbox container
        """
        staging_root = (self.staging_dir / task.task_id).resolve()
        staging_source = staging_root / "source"
        staging_project = staging_root / "project"
        staging_source.mkdir(parents=True, exist_ok=True)
        staging_project.mkdir(parents=True, exist_ok=True)

        combo = task.sampling_combo

        # Collect source file paths by "domain/file.md". Accept bare filenames
        # as a compatibility fallback for older checkpoints.
        all_source_files: dict[str, Path] = {}
        for domain in combo.domains:
            for f in source_data.get(domain, []):
                all_source_files[f"{domain}/{f.name}"] = f
                all_source_files.setdefault(f.name, f)

        # Copy sampled files to staging
        copied = 0
        missing = []
        for rel_name in task.sampled_files:
            src = all_source_files.get(rel_name)
            if src and src.exists():
                dst = (staging_source / rel_name).resolve()
                try:
                    dst.relative_to(staging_source.resolve())
                except ValueError as exc:
                    raise ValueError(
                        f"Sampled file path escapes staging source: {rel_name}"
                    ) from exc
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied += 1
            else:
                missing.append(rel_name)

        if missing:
            logger.warning(
                f"Source files not found for task {task.task_id}: {missing}"
            )
        if copied == 0:
            raise FileNotFoundError(
                f"No source files could be staged for task {task.task_id}. "
                f"Expected: {task.sampled_files}"
            )

        logger.debug(
            f"Staged {copied}/{len(task.sampled_files)} files for {task.task_id}"
        )

        self._make_container_writable(staging_root)

        # Container path when staging_root is mounted at /workspace.
        return staging_root, "/workspace/source"

    def cleanup(self, task_id: str) -> None:
        """Remove the staging directory for a completed task."""
        task_staging = self.staging_dir / task_id
        if task_staging.exists():
            shutil.rmtree(task_staging, ignore_errors=True)
            logger.debug(f"Cleaned up staging: {task_staging}")

    def cleanup_all(self) -> None:
        """Remove all staging directories."""
        if self.staging_dir.exists():
            shutil.rmtree(self.staging_dir, ignore_errors=True)
            logger.info(f"Cleaned up all staging: {self.staging_dir}")

    @staticmethod
    def _make_container_writable(path: Path) -> None:
        """Make a task workspace writable by arbitrary container UIDs.

        Agent-server images commonly run as a non-root user whose UID does not
        match the host user that created the staging directory. The mounted
        workspace must therefore be writable independent of UID.
        """
        if os.name != "posix":
            return

        try:
            for root, dirs, files in os.walk(path):
                root_path = Path(root)
                root_path.chmod(0o777)
                for dirname in dirs:
                    (root_path / dirname).chmod(0o777)
                for filename in files:
                    (root_path / filename).chmod(0o666)
        except OSError as exc:
            raise PermissionError(
                f"Failed to make staging workspace container-writable: {path}. "
                "Use a local POSIX filesystem for pipeline.output.staging_dir "
                "if the current filesystem does not support chmod from Docker."
            ) from exc
