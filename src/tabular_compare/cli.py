"""Command-line entry points for data audit, experiments and reporting."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tabular_compare.config import (
    ConfigError,
    enabled_models,
    load_config,
    project_root,
    resolve_from_root,
)
from tabular_compare.data import DataError, audit_dataset, download_dataset
from tabular_compare.experiments import ExperimentRunner, write_json
from tabular_compare.reporting import summarize_run

logger = logging.getLogger(__name__)


def _add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default="configs/main.yaml",
        help="Path to the versioned YAML experiment configuration.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser with a help screen for every subcommand."""
    parser = argparse.ArgumentParser(
        prog="tabular-compare",
        description="Reproducible four-method comparison on UCI MAGIC.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logs.")
    sub = parser.add_subparsers(dest="command", required=True)

    download = sub.add_parser(
        "download-data", help="Download and extract the official UCI archive."
    )
    _add_config_argument(download)
    download.add_argument(
        "--force", action="store_true", help="Replace an existing local archive."
    )

    audit = sub.add_parser(
        "audit-data", help="Audit the raw dataset and record integrity hashes."
    )
    _add_config_argument(audit)
    audit.add_argument(
        "--output",
        default=None,
        help=(
            "Audit JSON path relative to the repository root "
            "[default: results/data_audit.json]."
        ),
    )

    run = sub.add_parser(
        "run", help="Tune, freeze and evaluate registered models on one run."
    )
    _add_config_argument(run)
    run.add_argument(
        "--run-name",
        required=True,
        help="Directory token under results/ that receives raw evidence.",
    )
    run.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="MODEL",
        help="Explicit subset for a clearly partial run; omit for all enabled methods.",
    )
    run.add_argument(
        "--scope",
        choices=("final", "provisional"),
        default=None,
        help="Label recorded in the manifest; provisional if any model is omitted.",
    )
    run.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing JSON evidence in an interrupted run directory.",
    )

    summarize = sub.add_parser(
        "summarize", help="Build tables and figures from real run records."
    )
    summarize.add_argument(
        "--run-dir", required=True, help="Run directory containing raw evidence."
    )
    return parser


def _download_command(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    info = download_dataset(config, project_root(), force=args.force)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def _audit_command(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    root = project_root()
    report = audit_dataset(config, root)
    relative = args.output or str(
        Path(config["runtime"]["results_root"]) / "data_audit.json"
    )
    output = resolve_from_root(root, relative)
    write_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


def _run_command(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    config["_config_path"] = str(args.config)
    models = list(args.models) if args.models else enabled_models(config)
    scope = args.scope or (
        "final" if set(models) == set(enabled_models(config)) else "provisional"
    )
    runner = ExperimentRunner(
        config,
        project_root(),
        args.run_name,
        models,
        scope=scope,
        resume=args.resume,
    )
    manifest = runner.run()
    print(
        json.dumps(
            {
                "run_dir": str(runner.run_dir),
                "status": manifest["status"],
                "requested_models": manifest["requested_models"],
                "missing_from_run": manifest["missing_from_run"],
                "failed_models": manifest["failed_models"],
                "completed_model_seed_runs": manifest["completed_model_seed_runs"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 1 if manifest["failed_models"] else 0


def _summarize_command(args: argparse.Namespace) -> int:
    outputs = summarize_run(args.run_dir)
    print(
        json.dumps(
            {key: str(value) for key, value in outputs.items()},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested command and translate expected failures to exit codes."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    commands: dict[str, Any] = {
        "download-data": _download_command,
        "audit-data": _audit_command,
        "run": _run_command,
        "summarize": _summarize_command,
    }
    try:
        return int(commands[args.command](args))
    except (
        ConfigError,
        DataError,
        FileNotFoundError,
        FileExistsError,
        ValueError,
    ) as exc:
        logger.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
