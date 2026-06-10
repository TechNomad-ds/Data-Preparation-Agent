"""Logging, environment variable helpers, and validation utilities."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure root logger with a consistent format."""
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        datefmt=datefmt,
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger("pipeline")


def require_env(name: str) -> str:
    """Get an environment variable or raise an error."""
    value = os.environ.get(name)
    if not value:
        raise EnvironmentError(
            f"Required environment variable {name!r} is not set. "
            f"Export it before running the pipeline."
        )
    return value


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it doesn't exist. Returns the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def validate_source_data(source_dir: Path, domains: list[str]) -> dict[str, list[Path]]:
    """Check that source data directories exist and contain .md files.

    Returns:
        {domain_name: [file_path, ...]}

    Raises:
        FileNotFoundError if a domain dir is missing.
        ValueError if a domain dir has no .md files.
    """
    result: dict[str, list[Path]] = {}
    for domain in domains:
        domain_dir = source_dir / domain
        if not domain_dir.is_dir():
            raise FileNotFoundError(f"Domain directory not found: {domain_dir}")
        md_files = sorted(
            f for f in domain_dir.iterdir() if f.is_file() and f.suffix == ".md"
        )
        if not md_files:
            raise ValueError(f"Domain {domain} has no .md files in {domain_dir}")
        result[domain] = md_files
    return result
