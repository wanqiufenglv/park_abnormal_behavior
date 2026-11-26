"""Command-line interface for analysis, resume, validation and model status."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from park_anomaly.config import load_config
from park_anomaly.model_pool import VlmPool
from park_anomaly.observability import configure_logging
from park_anomaly.pipeline import AnalysisPipeline, CheckpointStore
from park_anomaly.quality import validate_dataset


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python main.py")
    parser.add_argument("--log-level", default="INFO")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("analyze", "resume"):
        analyze = subparsers.add_parser(command)
        analyze.add_argument(
            "--input",
            required=True,
            help="video file, directory, manifest, camera index, RTSP or HTTP URL",
        )
        analyze.add_argument("--output", type=Path, required=True)
        analyze.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
        analyze.add_argument("--camera-config", type=Path)
        analyze.add_argument("--camera-id", default="default")
        analyze.add_argument(
            "--max-seconds",
            type=float,
            help="optional capture duration limit for a live camera source",
        )
    validate = subparsers.add_parser("validate")
    validate.add_argument("--dataset", type=Path, required=True)
    validate.add_argument("--workers", type=int, default=4)
    validate.add_argument("--reference-csv", type=Path)
    validate.add_argument("--skip-media", action="store_true")
    models = subparsers.add_parser("models")
    models.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    models.add_argument("--camera-config", type=Path)
    return parser


async def _run_analysis(arguments: argparse.Namespace) -> int:
    config = load_config(arguments.config, arguments.camera_config)
    pool = VlmPool(config.vlm_pool)
    checkpoint = CheckpointStore(arguments.output / "checkpoint.sqlite")
    try:
        pipeline = AnalysisPipeline(
            config,
            config.camera(arguments.camera_id),
            pool,
            arguments.output,
            checkpoint,
        )
        summary = await pipeline.run(arguments.input, arguments.max_seconds)
        print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
        return 0 if summary.failed == 0 else 2
    finally:
        checkpoint.close()
        await pool.close()


async def _show_models(arguments: argparse.Namespace) -> int:
    config = load_config(arguments.config, arguments.camera_config)
    pool = VlmPool(config.vlm_pool)
    try:
        print(json.dumps(pool.status(), ensure_ascii=False, indent=2))
    finally:
        await pool.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface and return a process exit code."""
    parser = _parser()
    arguments = parser.parse_args(argv)
    configure_logging(arguments.log_level)
    if arguments.command in {"analyze", "resume"}:
        return asyncio.run(_run_analysis(arguments))
    if arguments.command == "models":
        return asyncio.run(_show_models(arguments))
    if arguments.command == "validate":
        report = validate_dataset(
            arguments.dataset,
            workers=arguments.workers,
            validate_media=not arguments.skip_media,
            reference_csv=arguments.reference_csv,
        )
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.failed == 0 else 3
    parser.error("unknown command")
    return 1
