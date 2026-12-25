"""Headless command-line interface for batch and CI simulation runs.

Usage:
    python -m core.cli run projects/sample_wet_gas_flowline.json --out result.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from core.checks import validate_project
from core.logging_config import get_logger
from core.pipeline import run_pipeline_simulation
from core.results import load_project_json

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m core.cli",
        description="Multiphase Pipeline Studio headless engineering runner.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Validate and simulate a saved project JSON file, writing SimulationResult JSON.",
    )
    run_parser.add_argument(
        "project",
        type=Path,
        help="Path to the input project JSON file.",
    )
    run_parser.add_argument(
        "--out",
        "-o",
        type=Path,
        default=None,
        help="Optional output path for SimulationResult JSON (defaults to stdout).",
    )
    return parser


def _write_error(msg: str) -> None:
    logger.error("%s", msg)
    sys.stderr.write(f"error: {msg}\n")


def _execute_run(project_path: Path, out_path: Path | None) -> int:
    if not project_path.is_file():
        _write_error(f"Project file not found: {project_path}")
        return 2

    try:
        raw_text = project_path.read_text(encoding="utf-8")
        project = load_project_json(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        _write_error(f"Failed to load project {project_path}: {exc}")
        return 2

    issues = validate_project(project)
    errors = [iss for iss in issues if iss.level == "error"]
    for warn in issues:
        if warn.level == "warning":
            logger.warning("[%s] %s", warn.category, warn.message)
    if errors:
        for err in errors:
            _write_error(f"[{err.category}] {err.message}")
        return 2

    result = run_pipeline_simulation(project)
    payload = result.model_dump_json(indent=2)

    if out_path is not None:
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload + "\n", encoding="utf-8")
        except OSError as exc:
            _write_error(f"Failed to write output file {out_path}: {exc}")
            return 2
    else:
        sys.stdout.write(payload + "\n")

    if not result.success:
        _write_error(result.error_message or "Pipeline simulation failed.")
        return 1

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code (0=ok, 1=sim failed, 2=input/validation error)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "run":
        return _execute_run(args.project, args.out)
    _write_error(f"Unsupported command: {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
