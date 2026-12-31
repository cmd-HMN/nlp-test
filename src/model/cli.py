from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from src.common.cli import run_cli_action
from src.common.errors import EXIT_SUCCESS, InvalidArgumentError
from src.common.io import load_csv
from src.model.charts import generate_all_model_charts
from src.model.comparison import (
    DEFAULT_BEST_MODEL_PATH,
    DEFAULT_COMPARISON_CSV,
    DEFAULT_COMPARISON_MD,
    DEFAULT_TEST_PATH,
    DEFAULT_TRAIN_PATH,
    DEFAULT_VECTORIZER_PATH,
    evaluate_models,
    export_comparison_artifacts,
    load_saved_vectorizer,
    save_best_model,
)
from src.model.report import write_model_reports

_SUBCOMMANDS: frozenset[str] = frozenset({"run", "compare", "plot", "report", "help"})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.model",
        description="RevNLP 4-classifier sentiment benchmark, plotting, and reporting CLI.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=sorted(_SUBCOMMANDS),
    )
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--vectorizer-path", type=Path, default=DEFAULT_VECTORIZER_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_BEST_MODEL_PATH)
    parser.add_argument("--assets-dir", type=Path, default=Path("src/assets"))
    parser.add_argument("--comparison-csv", type=Path, default=DEFAULT_COMPARISON_CSV)
    parser.add_argument("--comparison-md", type=Path, default=DEFAULT_COMPARISON_MD)
    parser.add_argument("--output-readme", type=Path, default=Path("src/model/README.md"))
    parser.add_argument("--fragment-path", type=Path, default=Path("src/assets/fragments/model.md"))
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--svc-cv", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--skip-charts", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser


def _normalize_argv(argv: Sequence[str] | None) -> list[str]:
    if argv is None:
        return []
    items = list(argv)
    if not items:
        return ["run"]
    if items[0] in {"-h", "--help"}:
        return items
    if items[0].startswith("-"):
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
        if args.cv_folds < 2:
            raise InvalidArgumentError(f"--cv-folds must be >= 2, got {args.cv_folds}.")
        if args.svc_cv < 2:
            raise InvalidArgumentError(f"--svc-cv must be >= 2, got {args.svc_cv}.")

        train_df = load_csv(args.train_path, required_columns=["cleaned_text", "feedback"])
        test_df = load_csv(args.test_path, required_columns=["cleaned_text", "feedback"])
        vectorizer = load_saved_vectorizer(args.vectorizer_path)
        result = evaluate_models(
            train_df,
            test_df,
            vectorizer,
            cv_folds=args.cv_folds,
            random_state=args.random_state,
            svc_calibration_cv=args.svc_cv,
        )

        if args.command in {"run", "compare"}:
            save_best_model(result.best_estimator, args.model_path)
            export_comparison_artifacts(
                result,
                csv_path=args.comparison_csv,
                md_path=args.comparison_md,
            )

        if args.command == "plot" or (args.command == "run" and not args.skip_charts):
            generate_all_model_charts(result, args.assets_dir)

        if args.command in {"run", "report"}:
            write_model_reports(
                result,
                fragment_path=args.fragment_path,
                readme_path=args.output_readme,
            )

        return EXIT_SUCCESS

    return run_cli_action(_execute, debug=args.debug)
