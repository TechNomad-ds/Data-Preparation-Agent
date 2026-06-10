"""CLI entry point for the Agentic Data Collection Pipeline.

Usage:
    # Full run (126 tasks)
    python -m pipeline.cli --config-dir ./pipeline/configs_yaml

    # Single model
    python -m pipeline.cli --config-dir ./pipeline/configs_yaml --model Qwen3.5-9B

    # Resume from checkpoint
    python -m pipeline.cli --config-dir ./pipeline/configs_yaml --resume

    # Dry run
    python -m pipeline.cli --config-dir ./pipeline/configs_yaml --dry-run

    # Skip vLLM start (externally managed)
    python -m pipeline.cli --config-dir ./pipeline/configs_yaml --skip-vllm-start \\
        --vllm-base-urls http://localhost:8000/v1 http://localhost:8001/v1

    # Filter configs / domains
    python -m pipeline.cli --config-dir ./pipeline/configs_yaml --configs strict v3
    python -m pipeline.cli --config-dir ./pipeline/configs_yaml --domains Law_md Medicine_md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pipeline.runner import PipelineRunner
from pipeline.utils import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Agentic Data Collection Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config-dir",
        type=Path,
        required=True,
        help="Directory containing models.yaml, nodes.yaml, pipeline.yaml",
    )
    parser.add_argument(
        "--model",
        nargs="*",
        dest="models",
        help="Model name(s) to run (default: all in models.yaml)",
    )
    parser.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help="Config name(s): strict, v3, lc (default: all)",
    )
    parser.add_argument(
        "--domains",
        nargs="*",
        default=None,
        help="Domain(s) to include (default: all)",
    )
    parser.add_argument(
        "--sample-sizes",
        nargs="*",
        type=int,
        default=None,
        help="Sample sizes to use (default: [5, 10, 15])",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print task plan without executing",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint, skipping completed tasks",
    )
    parser.add_argument(
        "--resume-model",
        type=str,
        default=None,
        help="Resume only a specific model (used with --resume)",
    )
    parser.add_argument(
        "--skip-vllm-start",
        action="store_true",
        help="Skip vLLM process management (externally managed)",
    )
    parser.add_argument(
        "--vllm-base-urls",
        nargs="*",
        default=None,
        help="External vLLM OpenAI-compatible base URLs (with --skip-vllm-start)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    logger = setup_logging(args.log_level)

    if not args.config_dir.is_dir():
        logger.error(f"Config directory not found: {args.config_dir}")
        sys.exit(1)

    runner = PipelineRunner(
        config_dir=args.config_dir,
        model_filter=args.models,
        config_filter=args.configs,
        domain_filter=args.domains,
        sample_size_filter=args.sample_sizes,
        skip_vllm_start=args.skip_vllm_start,
        external_vllm_urls=args.vllm_base_urls,
    )

    if args.dry_run:
        runner.dry_run()
    elif args.resume:
        runner.resume(model_name=args.resume_model)
    else:
        runner.run()


if __name__ == "__main__":
    main()
