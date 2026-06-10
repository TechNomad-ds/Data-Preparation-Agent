"""Data classes for experiment configuration and task management."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ExperimentConfig:
    """A single experiment configuration (system prompt + limits)."""

    name: str
    system_prompt: str
    instance_template: str
    step_limit: int = 150
    cost_limit: float = 15.0
    wall_time_limit: int = 1800  # 30 min


@dataclass(frozen=True)
class SamplingCombination:
    """A unique sampling combination: domain(s) + sample size."""

    combo_id: str  # e.g. "per_domain_Law_md_5" or "mixed_10"
    domains: list[str]  # ["Law_md"] for per-domain, all 6 for mixed
    sample_size: int  # 5, 10, or 15
    is_mixed: bool


@dataclass
class TaskUnit:
    """A single task to be executed by the pipeline."""

    task_id: str  # "{config_name}__{combo_id}"
    model_name: str
    config_name: str
    sampling_combo: SamplingCombination
    # Paths relative to source_data_dir, e.g. "Law_md/book.md". Keeping the
    # domain in the path avoids collisions for mixed-domain samples.
    sampled_files: list[str] = field(default_factory=list)
