"""vLLM instance lifecycle management — start/stop/switch/health-check.

Each GPU runs one vLLM process bound via CUDA_VISIBLE_DEVICES.
Ports: 8000 + gpu_index.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx

from pipeline.config import ModelConfig, VLLMInstanceConfig

logger = logging.getLogger(__name__)


class VLLMManager:
    """Manage vLLM inference server processes on local GPUs."""

    def __init__(
        self,
        instances: list[VLLMInstanceConfig],
        log_dir: Path | None = None,
        vllm_executable: str | None = None,
    ):
        self._instances = instances
        self._processes: dict[int, subprocess.Popen] = {}  # gpu_index → Popen
        self._log_dir = log_dir
        self._vllm_executable = self._resolve_vllm_executable(vllm_executable)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start_model(self, model: ModelConfig) -> None:
        """Start one vLLM process per GPU for the given model.

        Blocks until all instances pass /health check.
        """
        matching = [inst for inst in self._instances if inst.model.name == model.name]
        if not matching:
            raise ValueError(f"No instance configs found for model {model.name}")

        try:
            for inst in matching:
                self._start_instance(inst)

            # Wait for all instances to become healthy
            for inst in matching:
                self._wait_healthy(inst, timeout=model.vllm_startup_timeout)
        except Exception:
            self.stop_all()
            raise

        logger.info(
            f"Model {model.name}: {len(matching)} vLLM instances started and healthy"
        )

    def stop_all(self) -> None:
        """Stop all running vLLM processes."""
        for gpu_idx, proc in list(self._processes.items()):
            self._stop_instance(gpu_idx, proc)
        self._processes.clear()
        logger.info("All vLLM instances stopped")

    def switch_model(self, new_model: ModelConfig) -> None:
        """Stop current model, start new one."""
        logger.info(f"Switching model to {new_model.name}...")
        self.stop_all()
        self.start_model(new_model)

    def get_instance_urls(self) -> list[str]:
        """Get OpenAI-compatible base URLs for all running instances."""
        return [
            inst.openai_base_url
            for inst in self._instances
            if inst.gpu_index in self._processes
        ]

    def get_instance_configs(self) -> list[VLLMInstanceConfig]:
        """Get all configured instances."""
        return list(self._instances)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _start_instance(self, inst: VLLMInstanceConfig) -> None:
        """Launch a single vLLM process."""
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(inst.gpu_index)

        cmd = [
            self._vllm_executable, "serve", inst.model.model_path,
            "--host", "0.0.0.0",
            "--port", str(inst.port),
            "--tensor-parallel-size", str(inst.model.tensor_parallel_size),
            "--gpu-memory-utilization", str(inst.model.gpu_memory_utilization),
            "--max-model-len", str(inst.model.max_model_len),
            "--served-model-name", inst.model.name,
            "--api-key", "pipeline",  # simple auth for internal use
        ]
        cmd.extend(inst.model.vllm_extra_args)

        logger.info(
            f"Starting vLLM on GPU {inst.gpu_index}, port {inst.port}: "
            f"{' '.join(cmd)}"
        )

        # Redirect stdout/stderr to log files to avoid pipe buffer deadlock.
        # subprocess.PIPE buffers are limited (~64KB); vLLM produces massive
        # output and would block on a full buffer.
        stdout_dest = subprocess.DEVNULL
        stderr_dest = subprocess.DEVNULL
        opened_logs = []
        if self._log_dir:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            stdout_dest = open(
                self._log_dir / f"vllm_gpu{inst.gpu_index}.stdout.log", "w"
            )
            stderr_dest = open(
                self._log_dir / f"vllm_gpu{inst.gpu_index}.stderr.log", "w"
            )
            opened_logs = [stdout_dest, stderr_dest]

        proc: subprocess.Popen | None = None
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=stdout_dest,
                stderr=stderr_dest,
            )
        finally:
            for log_file in opened_logs:
                log_file.close()
        if proc is None:
            raise RuntimeError(f"Failed to start vLLM on GPU {inst.gpu_index}")
        self._processes[inst.gpu_index] = proc

    def _stop_instance(self, gpu_idx: int, proc: subprocess.Popen) -> None:
        """Terminate a single vLLM process."""
        logger.info(f"Stopping vLLM on GPU {gpu_idx} (pid={proc.pid})")
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            logger.warning(
                f"GPU {gpu_idx}: vLLM did not terminate gracefully, killing"
            )
            proc.kill()
            proc.wait(timeout=10)

    @staticmethod
    def health_check(url: str, timeout: float = 5.0) -> bool:
        """Check if a vLLM instance is healthy via GET /health."""
        try:
            resp = httpx.get(f"{url}/health", timeout=timeout)
            return resp.status_code == 200
        except Exception as e:
            logger.debug(f"vLLM health check failed for {url}: {e}")
            return False

    def _wait_healthy(self, inst: VLLMInstanceConfig, timeout: float = 300.0) -> None:
        """Block until the instance at inst.base_url passes health check."""
        deadline = time.monotonic() + timeout
        next_log = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            # Check if process has exited unexpectedly
            proc = self._processes.get(inst.gpu_index)
            if proc and proc.poll() is not None:
                stderr_tail = self._stderr_tail(inst.gpu_index)
                raise RuntimeError(
                    f"vLLM process on GPU {inst.gpu_index} exited with "
                    f"code {proc.returncode}{stderr_tail}"
                )

            if self.health_check(inst.base_url):
                logger.info(
                    f"vLLM on GPU {inst.gpu_index} is healthy at {inst.base_url}"
                )
                return

            now = time.monotonic()
            if now >= next_log:
                remaining = max(0.0, deadline - now)
                logger.info(
                    f"Waiting for vLLM on GPU {inst.gpu_index} "
                    f"({inst.base_url}) to become healthy; "
                    f"{remaining:.0f}s before startup timeout"
                )
                next_log = now + 60.0

            time.sleep(5)

        stderr_tail = self._stderr_tail(inst.gpu_index)
        raise TimeoutError(
            f"vLLM instance on GPU {inst.gpu_index} (port {inst.port}) "
            f"did not become healthy within {timeout}s{stderr_tail}"
        )

    def _stderr_tail(self, gpu_index: int, max_lines: int = 40) -> str:
        """Return a short stderr tail for startup failures."""
        if not self._log_dir:
            return ""

        log_path = self._log_dir / f"vllm_gpu{gpu_index}.stderr.log"
        try:
            lines = log_path.read_text(errors="replace").splitlines()[-max_lines:]
        except OSError:
            return f". No stderr log available at {log_path}"

        if not lines:
            return f". Stderr log is empty: {log_path}"

        return (
            f". Last {len(lines)} stderr lines from {log_path}:\n"
            + "\n".join(lines)
        )

    @staticmethod
    def _resolve_vllm_executable(configured: str | None = None) -> str:
        """Resolve the vLLM CLI, preferring the active virtual environment."""
        candidates = [
            configured,
            os.environ.get("VLLM_EXECUTABLE"),
            str(Path(sys.executable).with_name("vllm")),
            shutil.which("vllm"),
        ]

        for candidate in candidates:
            if not candidate:
                continue
            path = Path(candidate).expanduser()
            if path.is_file() and os.access(path, os.X_OK):
                resolved = str(path.resolve())
                logger.info(f"Using vLLM executable: {resolved}")
                return resolved
            if os.sep not in candidate:
                found = shutil.which(candidate)
                if found:
                    logger.info(f"Using vLLM executable: {found}")
                    return found

        raise FileNotFoundError(
            "Could not find a vLLM executable. Set VLLM_EXECUTABLE to the "
            "absolute path, for example /path/to/AgenticData/.venv/bin/vllm."
        )
