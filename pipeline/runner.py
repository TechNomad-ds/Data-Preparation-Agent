"""PipelineRunner — main orchestrator for the data collection pipeline.

Workflow:
1. For each model in [9B, 27B]:
   a. Start vLLM instances on all GPUs
   b. Generate 63 TaskUnits (or restore from checkpoint)
   c. Execute tasks concurrently via ThreadPoolExecutor
   d. Each task: sandbox.prepare → openhands.run_task → trajectory.save → checkpoint.mark
   e. Stop vLLM instances
"""

from __future__ import annotations

import itertools
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit, urlunsplit

from pipeline.checkpoint import CheckpointManager
from pipeline.config import (
    build_vllm_instances,
    load_models_yaml,
    load_nodes_yaml,
    load_pipeline_yaml,
)
from pipeline.configs.models import TaskUnit
from pipeline.configs.prompts import ALL_CONFIGS
from pipeline.kv_cache import check_all_instances, wait_for_instance_idle
from pipeline.openhands_client import OpenHandsClient, RunResult
from pipeline.sampling import generate_task_units, restore_sampled_files
from pipeline.sandbox import SandboxManager
from pipeline.task_queue import TaskQueue
from pipeline.trajectory import TrajectoryCollector
from pipeline.utils import ensure_dir, validate_source_data
from pipeline.vllm_manager import VLLMManager

logger = logging.getLogger(__name__)


class PipelineRunner:
    """Main orchestrator for the agentic data collection pipeline."""

    def __init__(
        self,
        config_dir: Path,
        model_filter: list[str] | None = None,
        config_filter: list[str] | None = None,
        domain_filter: list[str] | None = None,
        sample_size_filter: list[int] | None = None,
        skip_vllm_start: bool = False,
        external_vllm_urls: list[str] | None = None,
    ):
        # Load YAML configs
        self.models_cfg = load_models_yaml(config_dir / "models.yaml")
        self.nodes_cfg = load_nodes_yaml(config_dir / "nodes.yaml")
        self.pipeline_cfg = load_pipeline_yaml(config_dir / "pipeline.yaml")

        # Filters
        self._model_filter = model_filter
        self._config_filter = config_filter
        self._domain_filter = domain_filter
        self._sample_size_filter = sample_size_filter
        self._skip_vllm_start = skip_vllm_start
        self._external_vllm_urls = external_vllm_urls or []

        # Build vLLM instance configs
        self.vllm_instances = build_vllm_instances(self.models_cfg, self.nodes_cfg)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def dry_run(self) -> None:
        """Print all TaskUnits and sampling results without executing."""
        source_data = validate_source_data(
            self.pipeline_cfg.source_data_dir,
            self._effective_domains(),
        )

        for model_name in self._effective_models():
            tasks = generate_task_units(
                source_data=source_data,
                model_name=model_name,
                domains=self._effective_domains(),
                sample_sizes=self._effective_sample_sizes(),
                config_names=self._effective_configs(),
                seed=self.pipeline_cfg.random_seed,
            )
            print(f"\n{'='*60}")
            print(f"Model: {model_name} — {len(tasks)} tasks")
            print(f"{'='*60}")
            for task in tasks:
                files_str = ", ".join(task.sampled_files[:5])
                if len(task.sampled_files) > 5:
                    files_str += f", ... ({len(task.sampled_files)} total)"
                print(f"  {task.task_id}: [{files_str}]")

    def run(self) -> None:
        """Execute the full pipeline."""
        source_data = validate_source_data(
            self.pipeline_cfg.source_data_dir,
            self._effective_domains(),
        )

        ensure_dir(self.pipeline_cfg.trajectories_dir)
        ensure_dir(self.pipeline_cfg.checkpoint_dir)
        ensure_dir(self.pipeline_cfg.staging_dir)

        for model_name in self._effective_models():
            self._run_model(model_name, source_data)

        logger.info("Pipeline complete!")

    def resume(self, model_name: str | None = None) -> None:
        """Resume from checkpoint, skipping completed tasks."""
        source_data = validate_source_data(
            self.pipeline_cfg.source_data_dir,
            self._effective_domains(),
        )

        ensure_dir(self.pipeline_cfg.trajectories_dir)
        ensure_dir(self.pipeline_cfg.checkpoint_dir)
        ensure_dir(self.pipeline_cfg.staging_dir)

        models = [model_name] if model_name else self._effective_models()
        for mn in models:
            self._run_model(mn, source_data, resume=True)

    # ------------------------------------------------------------------
    # Per-model execution
    # ------------------------------------------------------------------

    def _run_model(
        self,
        model_name: str,
        source_data: dict[str, list[Path]],
        resume: bool = False,
    ) -> None:
        """Run all tasks for a single model."""
        model_cfg = self.models_cfg[model_name]
        checkpoint = CheckpointManager(self.pipeline_cfg.checkpoint_dir, model_name)

        logger.info(f"\n{'='*60}")
        logger.info(f"Starting model: {model_name}")
        logger.info(f"{'='*60}")

        # Generate task units
        tasks = generate_task_units(
            source_data=source_data,
            model_name=model_name,
            domains=self._effective_domains(),
            sample_sizes=self._effective_sample_sizes(),
            config_names=self._effective_configs(),
            seed=self.pipeline_cfg.random_seed,
        )

        # Initialize checkpoint (saves sampled_files)
        if not resume:
            sampled_map = {t.task_id: t.sampled_files for t in tasks}
            checkpoint.initialize(len(tasks), sampled_map)
        else:
            # Restore sampled_files from checkpoint for reproducibility
            saved_samples = checkpoint.get_sampled_files_map()
            tasks = restore_sampled_files(tasks, saved_samples)
            logger.info(f"Resumed from checkpoint: {checkpoint.summary()}")

        # Filter out completed tasks
        completed_set = checkpoint.get_completed_set()
        pending_tasks = [t for t in tasks if t.task_id not in completed_set]

        if not pending_tasks:
            logger.info(f"All tasks already completed for {model_name}")
            return

        logger.info(f"Pending: {len(pending_tasks)}/{len(tasks)} tasks")

        vllm_mgr: VLLMManager | None = None
        try:
            # Start vLLM
            if not self._skip_vllm_start:
                instances = self.vllm_instances.get(model_name, [])
                vllm_mgr = VLLMManager(
                    instances, log_dir=self.pipeline_cfg.checkpoint_dir / "vllm_logs"
                )
                vllm_mgr.start_model(model_cfg)
            else:
                logger.info("Skipping vLLM start (external instances)")

            # Determine vLLM URL(s)
            vllm_urls = self._get_vllm_urls(model_name, vllm_mgr)
            self._validate_runtime_concurrency(vllm_urls)
            if vllm_urls:
                logger.info(f"vLLM URLs: {vllm_urls}")
                # Health check
                health = check_all_instances(vllm_urls)
                if not all(health.values()):
                    unhealthy = [u for u, ok in health.items() if not ok]
                    logger.error(f"Unhealthy vLLM instances: {unhealthy}")
                    return

            self._execute_tasks(pending_tasks, checkpoint, vllm_urls, source_data)
        finally:
            if vllm_mgr:
                vllm_mgr.stop_all()

        logger.info(f"Model {model_name} complete: {checkpoint.summary()}")

    def _execute_tasks(
        self,
        tasks: list[TaskUnit],
        checkpoint: CheckpointManager,
        vllm_urls: list[str],
        source_data: dict[str, list[Path]],
    ) -> None:
        """Execute tasks concurrently using ThreadPoolExecutor.

        Args:
            tasks: Pending TaskUnit list.
            checkpoint: Per-model checkpoint manager.
            vllm_urls: List of vLLM OpenAI-compatible base URLs (round-robin).
            source_data: Validated {domain: [file_path, ...]} map.
        """
        sandbox_mgr = SandboxManager(
            self.pipeline_cfg.staging_dir, self.pipeline_cfg.source_data_dir
        )
        traj_collector = TrajectoryCollector(self.pipeline_cfg.trajectories_dir)

        # Round-robin URL iterator for distributing across vLLM instances
        url_cycle = itertools.cycle(vllm_urls) if vllm_urls else itertools.repeat("")
        url_locks = {url: Lock() for url in vllm_urls}

        queue = TaskQueue(max_concurrent=self.pipeline_cfg.max_concurrent)
        queue.enqueue_all(tasks)

        def _run_single(task: TaskUnit, vllm_url: str) -> tuple[str, RunResult]:
            """Run a single task. Returns (task_id, result)."""
            client = OpenHandsClient(
                base_url=self.pipeline_cfg.openhands.base_url,
                session_api_key=self.pipeline_cfg.openhands.session_api_key,
            )
            config = ALL_CONFIGS[task.config_name]

            try:
                # Prepare source files
                staging_workspace, container_dir = sandbox_mgr.prepare_source_files(
                    task, source_data
                )

                # Build initial message from template
                initial_msg = config.instance_template.format(source_dir=container_dir)

                # vLLM URL for the agent inside sandbox
                llm_base_url = self._container_reachable_url(
                    vllm_url or "http://localhost:8000/v1"
                )
                llm_api_key = "pipeline"  # matches vllm serve --api-key

                # The model name as seen by the agent (plain model name)
                llm_model = task.model_name

                lock = url_locks.get(vllm_url)
                if lock is None:
                    result = client.run_task(
                        initial_message=initial_msg,
                        system_message_suffix=config.system_prompt,
                        llm_model=llm_model,
                        llm_base_url=llm_base_url,
                        llm_api_key=llm_api_key,
                        workspace_mount_path=str(staging_workspace),
                        title=f"{task.task_id}",
                        poll_interval_start=self.pipeline_cfg.poll_interval_start_task,
                        timeout_start=self.pipeline_cfg.start_task_timeout,
                        poll_interval_completion=self.pipeline_cfg.poll_interval_completion,
                        timeout_completion=self.pipeline_cfg.completion_timeout,
                    )
                else:
                    with lock:
                        result = client.run_task(
                            initial_message=initial_msg,
                            system_message_suffix=config.system_prompt,
                            llm_model=llm_model,
                            llm_base_url=llm_base_url,
                            llm_api_key=llm_api_key,
                            workspace_mount_path=str(staging_workspace),
                            title=f"{task.task_id}",
                            poll_interval_start=self.pipeline_cfg.poll_interval_start_task,
                            timeout_start=self.pipeline_cfg.start_task_timeout,
                            poll_interval_completion=(
                                self.pipeline_cfg.poll_interval_completion
                            ),
                            timeout_completion=self.pipeline_cfg.completion_timeout,
                        )
                        if not wait_for_instance_idle(vllm_url):
                            result.success = False
                            result.error = (
                                result.error
                                or f"vLLM instance did not become idle: {vllm_url}"
                            )
                return task.task_id, result
            finally:
                client.close()

        # Execute concurrently
        with ThreadPoolExecutor(max_workers=self.pipeline_cfg.max_concurrent) as executor:
            futures = {}
            for task in tasks:
                url = next(url_cycle)
                future = executor.submit(_run_single, task, url)
                futures[future] = task

            for future in as_completed(futures):
                task = futures[future]
                try:
                    task_id, result = future.result()
                    if result.success and result.zip_bytes:
                        traj_collector.save_trajectory(
                            task, result.zip_bytes,
                            elapsed_seconds=result.elapsed_seconds,
                        )
                        checkpoint.mark_completed(task_id)
                        queue.mark_completed()
                        logger.info(
                            f"[OK] {task_id} ({result.elapsed_seconds:.0f}s) — "
                            f"{queue.summary()}"
                        )
                    else:
                        error = result.error or "unknown error"
                        traj_collector.save_failed_metadata(
                            task, error, elapsed_seconds=result.elapsed_seconds
                        )
                        checkpoint.mark_failed(task_id, error)
                        queue.mark_failed()
                        logger.error(
                            f"[FAIL] {task_id}: {error} "
                            f"({result.elapsed_seconds:.0f}s) — {queue.summary()}"
                        )
                except Exception as e:
                    logger.error(f"Task {task.task_id} failed during handling: {e}")
                    try:
                        checkpoint.mark_failed(task.task_id, str(e))
                        queue.mark_failed()
                        traj_collector.save_failed_metadata(task, str(e))
                    except Exception as record_error:
                        logger.error(
                            f"Failed to record failure for {task.task_id}: "
                            f"{record_error}"
                        )
                finally:
                    sandbox_mgr.cleanup(task.task_id)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _effective_models(self) -> list[str]:
        if self._model_filter:
            return [m for m in self._model_filter if m in self.models_cfg]
        return list(self.models_cfg.keys())

    def _effective_configs(self) -> list[str]:
        if self._config_filter:
            return [c for c in self._config_filter if c in ALL_CONFIGS]
        return list(ALL_CONFIGS.keys())

    def _effective_domains(self) -> list[str]:
        if self._domain_filter:
            return self._domain_filter
        return self.pipeline_cfg.domains

    def _effective_sample_sizes(self) -> list[int]:
        if self._sample_size_filter:
            return self._sample_size_filter
        return self.pipeline_cfg.sample_sizes

    def _get_vllm_urls(
        self, model_name: str, vllm_mgr: VLLMManager | None
    ) -> list[str]:
        if self._external_vllm_urls:
            return self._external_vllm_urls
        if vllm_mgr:
            return vllm_mgr.get_instance_urls()
        instances = self.vllm_instances.get(model_name, [])
        return [inst.openai_base_url for inst in instances]

    def _validate_runtime_concurrency(self, vllm_urls: list[str]) -> None:
        if self.pipeline_cfg.max_concurrent < 1:
            raise ValueError("pipeline.max_concurrent must be >= 1")

        sandbox_capacity = sum(node.sandbox_max for node in self.nodes_cfg)
        if sandbox_capacity < 1:
            raise ValueError("nodes sandbox_max total must be >= 1")

        effective_concurrency = self.pipeline_cfg.max_concurrent
        if vllm_urls:
            effective_concurrency = min(effective_concurrency, len(set(vllm_urls)))

        if effective_concurrency > sandbox_capacity:
            raise ValueError(
                "pipeline.max_concurrent can start more sandboxes than configured: "
                f"effective_concurrency={effective_concurrency}, "
                f"sandbox_capacity={sandbox_capacity}"
            )

    @staticmethod
    def _container_reachable_url(url: str) -> str:
        """Convert host-local URLs to addresses reachable from Docker sandboxes."""
        parsed = urlsplit(url)
        if parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            return url

        netloc = "host.docker.internal"
        if parsed.port:
            netloc = f"{netloc}:{parsed.port}"
        return urlunsplit(
            (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
        )
