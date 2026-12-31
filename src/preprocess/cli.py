from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from src.common.cli import run_cli_action
from src.common.errors import EXIT_SUCCESS, InvalidArgumentError
from src.common.io import load_csv
from src.common.validation import as_series
from src.preprocess.charts import generate_all_preprocess_charts
from src.preprocess.report import write_preprocess_reports
from src.preprocess.splitting import (
    DEFAULT_CLEAN_PATH,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TARGET_COL,
    DEFAULT_TEST_PATH,
    DEFAULT_TEST_SIZE,
    DEFAULT_TEXT_COL,
    DEFAULT_TRAIN_PATH,
    load_splits,
    save_splits,
    stratified_train_test_split,
)
from src.preprocess.vectorizer import (
    DEFAULT_VECTORIZER_PATH,
    VectorizerConfig,
    extract_top_tfidf_ngrams,
    fit_transform_train_test,
    run_vectorizer_ablation,
    save_vectorizer,
)

_SUBCOMMANDS: frozenset[str] = frozenset(
    {"run", "split", "vectorize", "ablate", "plot", "report", "help"}
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.preprocess",
        description="RevNLP stratified splitting, TF-IDF vectorization, ablation, and reporting CLI.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=sorted(_SUBCOMMANDS),
    )
    parser.add_argument("--input-path", type=Path, default=DEFAULT_CLEAN_PATH)
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--vectorizer-path", type=Path, default=DEFAULT_VECTORIZER_PATH)
    parser.add_argument("--assets-dir", type=Path, default=Path("src/assets"))
    parser.add_argument("--output-readme", type=Path, default=Path("src/preprocess/README.md"))
    parser.add_argument("--fragment-path", type=Path, default=Path("src/assets/fragments/preprocess.md"))
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--max-features", type=int, default=5000)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=15)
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
        if args.top_k < 1:
            raise InvalidArgumentError(f"--top-k must be >= 1, got {args.top_k}.")
        config = VectorizerConfig(
            max_features=args.max_features,
            min_df=args.min_df,
        )

        if args.command == "split":
            df = load_csv(args.input_path, required_columns=[DEFAULT_TEXT_COL, DEFAULT_TARGET_COL])
            train_df, test_df, _ = stratified_train_test_split(
                df,
                test_size=args.test_size,
                random_state=args.random_state,
            )
            save_splits(train_df, test_df, train_path=args.train_path, test_path=args.test_path)
            return EXIT_SUCCESS

        if args.command == "vectorize":
            train_df, test_df = load_splits(train_path=args.train_path, test_path=args.test_path)
            vec, _, _ = fit_transform_train_test(
                as_series(train_df, DEFAULT_TEXT_COL),
                as_series(test_df, DEFAULT_TEXT_COL),
                config=config,
            )
            save_vectorizer(vec, args.vectorizer_path)
            return EXIT_SUCCESS

        if args.command == "ablate":
            train_df, _ = load_splits(train_path=args.train_path, test_path=args.test_path)
            run_vectorizer_ablation(
                as_series(train_df, DEFAULT_TEXT_COL),
                as_series(train_df, DEFAULT_TARGET_COL),
                cv_folds=args.cv_folds,
                random_state=args.random_state,
            )
            return EXIT_SUCCESS

        df = load_csv(args.input_path, required_columns=[DEFAULT_TEXT_COL, DEFAULT_TARGET_COL])
        train_df, test_df, split_summary = stratified_train_test_split(
            df,
            test_size=args.test_size,
            random_state=args.random_state,
        )
        if args.command == "run":
            save_splits(train_df, test_df, train_path=args.train_path, test_path=args.test_path)

        train_texts = as_series(train_df, DEFAULT_TEXT_COL)
        test_texts = as_series(test_df, DEFAULT_TEXT_COL)
        y_train = as_series(train_df, DEFAULT_TARGET_COL)

        vec, x_train, _ = fit_transform_train_test(train_texts, test_texts, config=config)
        if args.command == "run":
            save_vectorizer(vec, args.vectorizer_path)

        top_ngrams = extract_top_tfidf_ngrams(vec, x_train, y_train, top_k=args.top_k)
        ablation_rows = run_vectorizer_ablation(
            train_texts,
            y_train,
            cv_folds=args.cv_folds,
            random_state=args.random_state,
        )

        if args.command == "plot" or (args.command == "run" and not args.skip_charts):
            generate_all_preprocess_charts(top_ngrams, ablation_rows, args.assets_dir)

        if args.command in {"run", "report"}:
            write_preprocess_reports(
                split_summary=split_summary,
                config=config,
                vocab_size=len(vec.vocabulary_),
                nnz_train=int(x_train.nnz),
                ablation_rows=ablation_rows,
                top_ngrams=top_ngrams,
                fragment_path=args.fragment_path,
                readme_path=args.output_readme,
            )
        return EXIT_SUCCESS

    return run_cli_action(_execute, debug=args.debug)
