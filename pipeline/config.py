"""YAML configuration loading + data classes for models, nodes, pipeline params."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a single LLM model served by vLLM."""

    name: str
    model_path: str
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.90
    max_model_len: int = 32768
    vllm_startup_timeout: float = 3600.0
    vllm_extra_args: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class VLLMInstanceConfig:
    """One vLLM process bound to a single GPU."""

    model: ModelConfig
    gpu_index: int
    port: int  # 8000 + gpu_index

    @property
    def base_url(self) -> str:
        return f"http://localhost:{self.port}"

    @property
    def openai_base_url(self) -> str:
        return f"http://localhost:{self.port}/v1"


@dataclass(frozen=True)
class NodeConfig:
    """A single GPU node (host)."""

    host: str
    gpu_indices: list[int]
    openhands_port: int = 3000
    sandbox_max: int = 4

    @property
    def openhands_url(self) -> str:
        return f"http://{self.host}:{self.openhands_port}"


@dataclass
class OpenHandsConfig:
    """OpenHands App Server connection parameters."""

    base_url: str = "http://localhost:3000"
    session_api_key: str = ""

    def __post_init__(self):
        if not self.session_api_key:
            self.session_api_key = os.environ.get("OPENHANDS_SESSION_API_KEY", "")


@dataclass
class PipelineConfig:
    """Top-level pipeline parameters loaded from YAML."""

    source_data_dir: Path = Path("./source_data")
    domains: list[str] = field(
        default_factory=lambda: [
            "Law_md",
            "Business_md",
            "Math_md",
            "Medicine_md",
            "Science_md",
            "text_md",
        ]
    )
    sample_sizes: list[int] = field(default_factory=lambda: [5, 10, 15])
    openhands: OpenHandsConfig = field(default_factory=OpenHandsConfig)
    trajectories_dir: Path = Path("./trajectories")
    checkpoint_dir: Path = Path("./checkpoints")
    staging_dir: Path = Path("./workspace_staging")
    poll_interval_start_task: float = 5.0
    poll_interval_completion: float = 10.0
    start_task_timeout: float = 300.0
    completion_timeout: float = 1800.0
    random_seed: int = 42
    max_concurrent: int = 4


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_models_yaml(path: Path) -> dict[str, ModelConfig]:
    """Load models.yaml and return {name: ModelConfig}."""
    with open(path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    models: dict[str, ModelConfig] = {}
    for name, cfg in raw.get("models", {}).items():
        models[name] = ModelConfig(name=name, **cfg)
    return models


def load_nodes_yaml(path: Path) -> list[NodeConfig]:
    """Load nodes.yaml and return list of NodeConfig."""
    with open(path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    nodes: list[NodeConfig] = []
    for n in raw.get("nodes", []):
        nodes.append(NodeConfig(**n))
    return nodes


def load_pipeline_yaml(path: Path) -> PipelineConfig:
    """Load pipeline.yaml and return PipelineConfig."""
    with open(path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    p = raw.get("pipeline", {})
    oh = p.get("openhands", {})
    defaults = PipelineConfig()

    return PipelineConfig(
        source_data_dir=Path(p.get("source_data_dir", "./source_data")),
        domains=p.get("domains") or defaults.domains,
        sample_sizes=p.get("sample_sizes", [5, 10, 15]),
        openhands=OpenHandsConfig(
            base_url=oh.get("base_url", "http://localhost:3000"),
            session_api_key=oh.get("session_api_key", ""),
        ),
        trajectories_dir=Path(p.get("output", {}).get("trajectories_dir", "./trajectories")),
        checkpoint_dir=Path(p.get("output", {}).get("checkpoint_dir", "./checkpoints")),
        staging_dir=Path(p.get("output", {}).get("staging_dir", "./workspace_staging")),
        poll_interval_start_task=p.get("timing", {}).get("poll_interval_start_task", 5.0),
        poll_interval_completion=p.get("timing", {}).get("poll_interval_completion", 10.0),
        start_task_timeout=p.get("timing", {}).get("start_task_timeout", 300.0),
        completion_timeout=p.get("timing", {}).get("completion_timeout", 1800.0),
        random_seed=p.get("random_seed", 42),
        max_concurrent=p.get("max_concurrent", 4),
    )


def build_vllm_instances(
    models: dict[str, ModelConfig],
    nodes: list[NodeConfig],
) -> dict[str, list[VLLMInstanceConfig]]:
    """Build per-model VLLMInstanceConfig lists.

    Each GPU gets one vLLM process. All GPUs on all nodes run the same model
    (sequential across models, parallel across GPUs within one model).

    Returns:
        {model_name: [VLLMInstanceConfig, ...]}
    """
    all_gpus: list[int] = []
    for node in nodes:
        all_gpus.extend(node.gpu_indices)

    result: dict[str, list[VLLMInstanceConfig]] = {}
    for model_name, model_cfg in models.items():
        instances: list[VLLMInstanceConfig] = []
        for gpu_idx in all_gpus:
            instances.append(
                VLLMInstanceConfig(
                    model=model_cfg,
                    gpu_index=gpu_idx,
                    port=8000 + gpu_idx,
                )
            )
        result[model_name] = instances
    return result
