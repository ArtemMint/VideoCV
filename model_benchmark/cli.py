"""Command-line interface for running YOLO CPU benchmarks and preparing datasets."""

from __future__ import annotations

import argparse
import sys
import zipfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from .config import ModelRunConfig
from .mot_dataset import VISDRONE_MOT_ROOT, prepare_visdrone_mot
from .report import write_summary_report
from .runner import run_one
from .visdrone import prepare_visdrone_val


def build_parser() -> argparse.ArgumentParser:
    """Build the ``model_benchmark`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Evaluate one or more YOLO models on CPU (DET, MOT, latency, and load)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run model validation and latency benchmarks")
    run_parser.add_argument("config", type=Path, help="single-run or multi-run JSON file")
    run_parser.add_argument(
        "--output",
        type=Path,
        default=Path("model_benchmark_results"),
        help="directory for per-model JSON and summary reports",
    )
    run_parser.add_argument("--repeats", type=int, help="override latency measurement repeats")
    run_parser.add_argument("--warmup-iterations", type=int, help="override untimed warmup calls")
    run_parser.add_argument(
        "--inference-iterations", type=int, help="override timed predict() calls per repeat"
    )
    run_parser.add_argument(
        "--tracking-conf", type=float, help="override MOT tracking confidence threshold"
    )

    subparsers.add_parser(
        "prepare-visdrone",
        help="download and prepare the VisDrone-DET validation split under datasets/",
    )

    prepare_mot_parser = subparsers.add_parser(
        "prepare-visdrone-mot",
        help="verify or extract a local VisDrone-MOT validation ZIP archive",
    )
    prepare_mot_parser.add_argument(
        "--archive",
        type=Path,
        help="path to a downloaded VisDrone2019-MOT-val.zip archive",
    )
    prepare_mot_parser.add_argument(
        "--dataset-root",
        type=Path,
        default=VISDRONE_MOT_ROOT,
        help="destination dataset directory (default: datasets/VisDrone-MOT)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status (0 on success, non-zero on error)."""
    args = build_parser().parse_args(argv)

    if args.command == "prepare-visdrone":
        try:
            result = prepare_visdrone_val()
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            print(f"Could not prepare VisDrone validation data: {exc}", file=sys.stderr)
            return 1
        action = "Prepared" if result["downloaded"] else "Already prepared"
        print(f"{action} {result['images']} images and labels at {result['dataset_root']}")
        return 0

    if args.command == "prepare-visdrone-mot":
        try:
            result = prepare_visdrone_mot(
                archive_path=args.archive,
                dataset_root=args.dataset_root,
            )
        except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
            print(f"Could not prepare VisDrone-MOT data: {exc}", file=sys.stderr)
            return 1
        action = "Prepared" if result["prepared"] else "Already prepared"
        print(
            f"{action} {result['sequences']} sequences and {result['frames']} frames "
            f"at {result['dataset_root']}"
        )
        return 0

    try:
        configs: list[ModelRunConfig] = ModelRunConfig.many_from_json(args.config)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Invalid run configuration: {exc}", file=sys.stderr)
        return 2

    overrides = {
        key: value
        for key, value in {
            "repeats": args.repeats,
            "warmup_iterations": args.warmup_iterations,
            "inference_iterations": args.inference_iterations,
            "tracking_conf": args.tracking_conf,
        }.items()
        if value is not None
    }
    try:
        configs = [replace(cfg, **overrides) if overrides else cfg for cfg in configs]
    except ValueError as exc:
        print(f"Invalid benchmark override: {exc}", file=sys.stderr)
        return 2

    args.output.mkdir(parents=True, exist_ok=True)
    results = [run_one(cfg, args.output, index) for index, cfg in enumerate(configs, start=1)]
    table = write_summary_report(args.output, results)

    for result in results:
        if result["status"] == "completed":
            print(f"Completed {result['name']}: {result['report_json']}")
        else:
            error = result.get("error")
            error_info = error if isinstance(error, dict) else {}
            print(
                f"Failed {result['name']}: {error_info.get('type', 'Error')}: {error_info.get('message', '')}",
                file=sys.stderr,
            )

    print("\n" + table, end="")
    print(f"Summary report: {args.output / 'summary.md'}")
    return 0 if all(result["status"] == "completed" for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
