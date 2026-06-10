"""Sampling scheduler — generates TaskUnits for all 126 combinations.

Algorithm:
1. Per-domain: 6 domains × [5, 10, 15] = 18 combinations
2. Mixed:      6 domains merged × [5, 10, 15] = 3 combinations
3. Total:      21 combinations × 3 configs = 63 task units per model
"""

from __future__ import annotations

import hashlib
import logging
import random
from pathlib import Path
from typing import Any

from pipeline.configs.models import SamplingCombination, TaskUnit
from pipeline.configs.prompts import ALL_CONFIGS, ALL_DOMAINS

logger = logging.getLogger(__name__)


def generate_sampling_combinations(
    domains: list[str] | None = None,
    sample_sizes: list[int] | None = None,
) -> list[SamplingCombination]:
    """Generate all 21 sampling combinations.

    Args:
        domains: Override domain list (default: ALL_DOMAINS).
        sample_sizes: Override sample sizes (default: [5, 10, 15]).

    Returns:
        List of 21 SamplingCombination objects.
    """
    if domains is None:
        domains = list(ALL_DOMAINS)
    if sample_sizes is None:
        sample_sizes = [5, 10, 15]

    combos: list[SamplingCombination] = []

    # Per-domain combinations
    for domain in domains:
        for size in sample_sizes:
            combos.append(
                SamplingCombination(
                    combo_id=f"per_domain_{domain}_{size}",
                    domains=[domain],
                    sample_size=size,
                    is_mixed=False,
                )
            )

    # Mixed-domain combinations
    for size in sample_sizes:
        combos.append(
            SamplingCombination(
                combo_id=f"mixed_{size}",
                domains=list(domains),
                sample_size=size,
                is_mixed=True,
            )
        )

    return combos


def execute_sampling(
    combo: SamplingCombination,
    source_data: dict[str, list[Path]],
    seed: int = 42,
) -> list[str]:
    """Execute a single sampling combination.

    Args:
        combo: The SamplingCombination to execute.
        source_data: {domain: [file_path, ...]} mapping from validate_source_data.
        seed: Random seed for reproducibility.

    Returns:
        List of sampled file paths relative to source_data_dir, including domain.
    """
    rng = random.Random(seed)

    all_files: list[tuple[str, Path]] = []
    if combo.is_mixed:
        # Collect all .md files from all domains. Store the domain with each
        # file so duplicate filenames across domains remain distinct.
        for domain in combo.domains:
            all_files.extend((domain, path) for path in source_data.get(domain, []))
    else:
        domain = combo.domains[0]
        all_files = [(domain, path) for path in source_data.get(domain, [])]

    if not all_files:
        logger.warning(f"No files found for combo {combo.combo_id}")
        return []

    n = min(combo.sample_size, len(all_files))
    sampled = rng.sample(all_files, n)
    return [f"{domain}/{path.name}" for domain, path in sampled]


def generate_task_units(
    source_data: dict[str, list[Path]],
    model_name: str,
    domains: list[str] | None = None,
    sample_sizes: list[int] | None = None,
    config_names: list[str] | None = None,
    seed: int = 42,
) -> list[TaskUnit]:
    """Generate all TaskUnits for a single model.

    Args:
        source_data: {domain: [file_path, ...]} from validate_source_data.
        model_name: Name of the model (e.g. "Qwen3.5-9B").
        domains: Override domains.
        sample_sizes: Override sample sizes.
        config_names: Override config names (default: all 3).
        seed: Random seed.

    Returns:
        List of TaskUnit objects (up to 63).
    """
    if config_names is None:
        config_names = list(ALL_CONFIGS.keys())

    combos = generate_sampling_combinations(domains, sample_sizes)
    tasks: list[TaskUnit] = []

    # Use a deterministic seed derived from combo_id (via hashlib, not hash()
    # which is non-deterministic across processes due to PYTHONHASHSEED).
    for i, combo in enumerate(combos):
        combo_hash = int(hashlib.sha256(combo.combo_id.encode()).hexdigest(), 16)
        combo_seed = seed + (combo_hash % (2**31))
        sampled_files = execute_sampling(combo, source_data, seed=combo_seed)

        for config_name in config_names:
            task_id = f"{config_name}__{combo.combo_id}"
            tasks.append(
                TaskUnit(
                    task_id=task_id,
                    model_name=model_name,
                    config_name=config_name,
                    sampling_combo=combo,
                    sampled_files=sampled_files,
                )
            )

    logger.info(
        f"Generated {len(tasks)} task units for model={model_name} "
        f"({len(combos)} combos × {len(config_names)} configs)"
    )
    return tasks


def restore_sampled_files(
    tasks: list[TaskUnit],
    checkpoint_sampled: dict[str, list[str]],
) -> list[TaskUnit]:
    """Restore sampled_files from checkpoint data.

    Tasks that have entries in checkpoint_sampled get their sampled_files
    overwritten (ensuring reproducibility across resume).
    """
    restored = []
    for task in tasks:
        if task.task_id in checkpoint_sampled:
            restored.append(
                TaskUnit(
                    task_id=task.task_id,
                    model_name=task.model_name,
                    config_name=task.config_name,
                    sampling_combo=task.sampling_combo,
                    sampled_files=checkpoint_sampled[task.task_id],
                )
            )
        else:
            restored.append(task)
    return restored
