"""KV cache monitoring and health checks for vLLM instances.

vLLM's KV cache is automatically reclaimed between requests. This module
provides health checks and optional metric monitoring.
"""

from __future__ import annotations

import logging
import time

import httpx

logger = logging.getLogger(__name__)


def _server_url(url: str) -> str:
    """Return the vLLM server root for either root or OpenAI /v1 base URLs."""
    clean = url.rstrip("/")
    if clean.endswith("/v1"):
        return clean[:-3]
    return clean


def check_vllm_health(url: str, timeout: float = 5.0) -> bool:
    """Check if a vLLM instance is healthy via GET /health."""
    try:
        resp = httpx.get(f"{_server_url(url)}/health", timeout=timeout)
        return resp.status_code == 200
    except Exception as e:
        logger.warning(f"vLLM health check failed for {url}: {e}")
        return False


def get_vllm_metrics(url: str, timeout: float = 10.0) -> dict[str, float]:
    """Fetch key metrics from a vLLM instance's /metrics endpoint.

    Returns a dict with selected metrics (GPU cache utilization, etc.).
    Parses the Prometheus-format text output.
    """
    metrics: dict[str, float] = {}
    try:
        resp = httpx.get(f"{_server_url(url)}/metrics", timeout=timeout)
        if resp.status_code != 200:
            return metrics

        interesting_prefixes = (
            "vllm:num_requests_running",
            "vllm:num_requests_waiting",
            "vllm:gpu_cache_usage_perc",
            "vllm:cpu_cache_usage_perc",
            "vllm:avg_generation_throughput",
        )

        for line in resp.text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            for prefix in interesting_prefixes:
                if line.startswith(prefix):
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            metrics[prefix] = float(parts[-1])
                        except ValueError:
                            pass
                    break
    except Exception as e:
        logger.warning(f"Failed to fetch metrics from {url}: {e}")

    return metrics


def check_all_instances(urls: list[str]) -> dict[str, bool]:
    """Health-check all vLLM instances.

    Returns:
        {url: is_healthy}
    """
    results: dict[str, bool] = {}
    for url in urls:
        results[url] = check_vllm_health(url)
        status = "healthy" if results[url] else "unhealthy"
        logger.debug(f"vLLM {url}: {status}")
    return results


def log_instance_metrics(urls: list[str]) -> None:
    """Fetch and log metrics from all vLLM instances (informational)."""
    for url in urls:
        metrics = get_vllm_metrics(url)
        if metrics:
            gpu_cache = metrics.get("vllm:gpu_cache_usage_perc", -1)
            running = metrics.get("vllm:num_requests_running", -1)
            waiting = metrics.get("vllm:num_requests_waiting", -1)
            logger.info(
                f"vLLM {url}: gpu_cache={gpu_cache:.1f}% "
                f"running={running} waiting={waiting}"
            )
            # Warn if GPU cache is abnormally high between tasks
            if gpu_cache > 90:
                logger.warning(
                    f"vLLM {url}: GPU cache usage is {gpu_cache:.1f}% — "
                    f"may indicate stale KV cache"
                )
        else:
            logger.debug(f"vLLM {url}: no metrics available")


def wait_for_instance_idle(
    url: str,
    timeout: float = 120.0,
    poll_interval: float = 2.0,
    warn_gpu_cache_pct: float = 90.0,
) -> bool:
    """Wait until a vLLM instance has no running or waiting requests."""
    deadline = time.monotonic() + timeout
    last_metrics: dict[str, float] = {}

    while time.monotonic() < deadline:
        metrics = get_vllm_metrics(url)
        last_metrics = metrics
        if (
            "vllm:num_requests_running" not in metrics
            or "vllm:num_requests_waiting" not in metrics
        ):
            logger.warning(
                "vLLM %s metrics missing request counters; cannot confirm idle",
                url,
            )
            time.sleep(poll_interval)
            continue

        running = metrics.get("vllm:num_requests_running", 0.0)
        waiting = metrics.get("vllm:num_requests_waiting", 0.0)
        gpu_cache = metrics.get("vllm:gpu_cache_usage_perc", 0.0)

        if running <= 0 and waiting <= 0:
            if gpu_cache > warn_gpu_cache_pct:
                logger.warning(
                    "vLLM %s is idle but GPU cache usage remains high: %.1f%%",
                    url,
                    gpu_cache,
                )
            return True

        time.sleep(poll_interval)

    logger.warning("vLLM %s did not become idle. Last metrics: %s", url, last_metrics)
    return False
