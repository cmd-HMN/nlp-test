from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from src.common.cli import run_cli_action
from src.common.errors import EXIT_SUCCESS, InvalidArgumentError
from src.common.io import load_csv
from src.data.analysis import run_data_analysis
from src.data.cleaning import (
    CLEAN_COLUMNS,
    DEFAULT_CLEAN_PATH,
    DEFAULT_RAW_PATH,
    download_raw_dataset,
    run_cleaning_pipeline,
)
from src.data.plots import generate_all_data_plots
from src.data.report import write_data_reports

_SUBCOMMANDS: frozenset[str] = frozenset(
    {"run", "download", "clean", "analyze", "plot", "report", "help"}
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.data",
        description="RevNLP data ingestion, 5-step cleaning, audit, plotting, and reporting CLI.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=sorted(_SUBCOMMANDS),
    )
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--clean-path", type=Path, default=DEFAULT_CLEAN_PATH)
    parser.add_argument("--assets-dir", type=Path, default=Path("src/assets"))
    parser.add_argument("--output-readme", type=Path, default=Path("src/data/README.md"))
    parser.add_argument("--fragment-path", type=Path, default=Path("src/assets/fragments/data.md"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--top-variations", type=int, default=12)
    parser.add_argument("--debug", action="store_true")
    return parser


def _normalize_argv(argv: Sequence[str] | None) -> list[str]:
    if argv is None:
        return []
    items = list(argv)
    if not items:
        return ["run"]
    first = items[0]
    if first in {"-h", "--help"}:
        return items
    if first.startswith("-"):
        return ["run", *items]
    return items


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    normalized = _normalize_argv(argv) if argv is not None else None
    args = parser.parse_args(normalized)

    if args.command == "help":
        parser.print_help()
        return EXIT_SUCCESS

    def _execute() -> int:
        if args.top_variations < 1:
            raise InvalidArgumentError(f"--top-variations must be >= 1, got {args.top_variations}.")

        if args.command == "download":
            download_raw_dataset(args.raw_path, force=args.download)
            return EXIT_SUCCESS

        if args.command == "clean":
            run_cleaning_pipeline(
                args.raw_path,
                args.clean_path,
                download_if_missing=args.download,
            )
            return EXIT_SUCCESS

        if args.command == "analyze":
            df = load_csv(args.clean_path, required_columns=CLEAN_COLUMNS)
            run_data_analysis(df, top_n_variations=args.top_variations)
            return EXIT_SUCCESS

        if args.command == "plot":
            df = load_csv(args.clean_path, required_columns=CLEAN_COLUMNS)
            summary = run_data_analysis(df, top_n_variations=args.top_variations)
            generate_all_data_plots(df, summary, args.assets_dir)
            return EXIT_SUCCESS

        if args.command == "report":
            cleaning = run_cleaning_pipeline(
                args.raw_path,
                args.clean_path,
                download_if_missing=args.download,
            )
            summary = run_data_analysis(cleaning.data, top_n_variations=args.top_variations)
            write_data_reports(
                cleaning,
                summary,
                fragment_path=args.fragment_path,
                readme_path=args.output_readme,
            )
            return EXIT_SUCCESS

        cleaning = run_cleaning_pipeline(
            args.raw_path,
            args.clean_path,
            download_if_missing=args.download,
        )
        summary = run_data_analysis(cleaning.data, top_n_variations=args.top_variations)
        if not args.skip_plots:
            generate_all_data_plots(cleaning.data, summary, args.assets_dir)
        write_data_reports(
            cleaning,
            summary,
            fragment_path=args.fragment_path,
            readme_path=args.output_readme,
        )
        return EXIT_SUCCESS

    return run_cli_action(_execute, debug=args.debug)
