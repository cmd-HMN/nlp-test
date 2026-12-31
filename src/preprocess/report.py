from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from src.common.io import write_markdown
from src.common.report import markdown_table
from src.preprocess.splitting import SplitSummary
from src.preprocess.vectorizer import AblationRow, VectorizerConfig


def build_preprocess_fragment(
    split_summary: SplitSummary,
    config: VectorizerConfig,
    vocab_size: int,
    nnz_train: int,
    ablation_rows: Sequence[AblationRow],
    top_ngrams: Mapping[int, Sequence[tuple[str, float]]],
    asset_prefix: str = "../assets",
) -> str:
    split_table = markdown_table(
        ["Split", "Rows", "Positive (1)", "Negative (0)", "Positive Rate"],
        [
            [
                "Train (80%)",
                f"{split_summary.train_rows:,}",
                f"{split_summary.train_counts.get(1, 0):,}",
                f"{split_summary.train_counts.get(0, 0):,}",
                f"{split_summary.train_positive_rate * 100.0:.2f}%",
            ],
            [
                "Test (20%)",
                f"{split_summary.test_rows:,}",
                f"{split_summary.test_counts.get(1, 0):,}",
                f"{split_summary.test_counts.get(0, 0):,}",
                f"{split_summary.test_positive_rate * 100.0:.2f}%",
            ],
            [
                "Total",
                f"{split_summary.total_rows:,}",
                f"{split_summary.train_counts.get(1, 0) + split_summary.test_counts.get(1, 0):,}",
                f"{split_summary.train_counts.get(0, 0) + split_summary.test_counts.get(0, 0):,}",
                f"{((split_summary.train_counts.get(1, 0) + split_summary.test_counts.get(1, 0)) / split_summary.total_rows) * 100.0:.2f}%",
            ],
        ],
        alignments=["left", "right", "right", "right", "right"],
    )

    ablation_table = markdown_table(
        ["Vectorizer", "N-Grams", "Sublinear TF", "Vocab", "Density", "CV Macro-F1", "CV Neg-F1", "CV ROC-AUC"],
        [
            [
                row.name,
                f"{row.ngram_range}",
                "Yes" if row.sublinear_tf else "No",
                f"{row.vocab_size:,}",
                f"{row.density_train * 100.0:.3f}%",
                f"{row.cv_macro_f1:.4f}",
                f"{row.cv_neg_f1:.4f}",
                f"{row.cv_roc_auc:.4f}",
            ]
            for row in ablation_rows
        ],
        alignments=["left", "center", "center", "right", "right", "right", "right", "right"],
    )

    pos_list = list(top_ngrams.get(1, ()))[:10]
    neg_list = list(top_ngrams.get(0, ()))[:10]
    max_len = max(len(pos_list), len(neg_list))
    ngram_rows = []
    for idx in range(max_len):
        pos_cell = f"`{pos_list[idx][0]}` ({pos_list[idx][1]:.4f})" if idx < len(pos_list) else "—"
        neg_cell = f"`{neg_list[idx][0]}` ({neg_list[idx][1]:.4f})" if idx < len(neg_list) else "—"
        ngram_rows.append([str(idx + 1), pos_cell, neg_cell])
    ngram_table = markdown_table(
        ["Rank", "Positive N-Gram (Contrast)", "Negative N-Gram (Contrast)"],
        ngram_rows,
        alignments=["right", "left", "left"],
    )

    rationale = (
        "## Vectorizer Design & Literature Rationale\n\n"
        "The production feature extractor fits strictly on `data/splits/train.csv` with "
        f"`ngram_range={config.ngram_range}`, `sublinear_tf={config.sublinear_tf}`, "
        f"`min_df={config.min_df}`, `max_df={config.max_df}`, `max_features={config.max_features}`, "
        f"and `norm='{config.norm}'`, yielding **{vocab_size:,} vocabulary features** "
        f"and **{nnz_train:,} non-zero train entries**.\n\n"
        "- **Sublinear TF-IDF with L2 Normalization** (*Salton & Buckley, 1988*): "
        "Replaces raw term frequency with `1 + log(tf)` so repeated words in long reviews do not overwhelm "
        "discriminative sentiment cues, while L2 normalization equalizes short and long review vectors.\n"
        "- **Unigram + Bigram Features with Preserved Negations** (*Wang & Manning, 2012*): "
        "Combining unigrams with bigrams captures negation polarity flips such as `not work`, `not buy`, "
        "and `not good`, which unigram bag-of-words models conflate with positive tokens."
    )

    sections = [
        (
            f"## Stratified Train/Test Split (seed={split_summary.random_state}, "
            f"test_size={split_summary.test_size:.2f})\n\n" + split_table
        ),
        rationale,
        "## Leak-Free Vectorizer Ablation (Stratified CV)\n\n" + ablation_table,
        "## Top Class-Discriminative TF-IDF N-Grams\n\n" + ngram_table,
        (
            "## Preprocessing Diagnostics\n\n"
            f"![Top TF-IDF N-Grams]({asset_prefix}/top_tfidf_ngrams.png)\n\n"
            f"![Vectorizer Ablation]({asset_prefix}/vectorizer_ablation.png)"
        ),
    ]
    return "\n\n".join(sections) + "\n"


def build_preprocess_readme(
    split_summary: SplitSummary,
    config: VectorizerConfig,
    vocab_size: int,
    nnz_train: int,
    ablation_rows: Sequence[AblationRow],
    top_ngrams: Mapping[int, Sequence[tuple[str, float]]],
) -> str:
    commands_table = markdown_table(
        ["Subcommand", "Purpose"],
        [
            ["`uv run python -m src.preprocess run`", "Run stratified split, fit TF-IDF, ablate 4 vectorizers, render 2 PNGs, and write reports"],
            ["`uv run python -m src.preprocess split`", "Generate reproducible 80/20 stratified `data/splits/train.csv` and `test.csv`"],
            ["`uv run python -m src.preprocess vectorize`", "Fit leak-free sublinear TF-IDF (1,2) on train split and save `models/tfidf_vectorizer.joblib`"],
            ["`uv run python -m src.preprocess ablate`", "Run 4-vectorizer stratified CV ablation on train split"],
            ["`uv run python -m src.preprocess plot`", "Render `top_tfidf_ngrams.png` and `vectorizer_ablation.png`"],
            ["`uv run python -m src.preprocess report`", "Regenerate `src/assets/fragments/preprocess.md` and `src/preprocess/README.md`"],
        ],
        alignments=["left", "left"],
    )
    header = (
        '<div align="center">\n\n'
        "# `src.preprocess` — Stratified Splitting & Sublinear TF-IDF Engineering\n\n"
        "[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](../../.python-version)\n"
        f"[![Vocabulary](https://img.shields.io/badge/TF--IDF_Vocab-{vocab_size:,}-0f766e)](../../models/tfidf_vectorizer.joblib)\n"
        "[![Leak-Free](https://img.shields.io/badge/Split-Stratified_80%2F20-1d4ed8)](#stratified-traintest-split-seed42-test_size020)\n\n"
        "[Root](../../README.md) · [Data](../data/README.md) · **Preprocess** · "
        "[Model](../model/README.md) · [Common](../common/README.md)\n\n"
        "</div>\n\n---\n\n"
        "## CLI Commands\n\n"
        + commands_table
        + "\n\n---\n\n"
    )
    body = build_preprocess_fragment(
        split_summary=split_summary,
        config=config,
        vocab_size=vocab_size,
        nnz_train=nnz_train,
        ablation_rows=ablation_rows,
        top_ngrams=top_ngrams,
        asset_prefix="../assets",
    )
    footer = "\n---\n\n## License\n\nLicensed under the [MIT License](../../LICENSE).\n"
    return header + body + footer


def write_preprocess_reports(
    split_summary: SplitSummary,
    config: VectorizerConfig,
    vocab_size: int,
    nnz_train: int,
    ablation_rows: Sequence[AblationRow],
    top_ngrams: Mapping[int, Sequence[tuple[str, float]]],
    *,
    fragment_path: str | Path = Path("src/assets/fragments/preprocess.md"),
    readme_path: str | Path = Path("src/preprocess/README.md"),
) -> tuple[Path, Path]:
    fragment_out = write_markdown(
        build_preprocess_fragment(
            split_summary=split_summary,
            config=config,
            vocab_size=vocab_size,
            nnz_train=nnz_train,
            ablation_rows=ablation_rows,
            top_ngrams=top_ngrams,
        ),
        fragment_path,
    )
    readme_out = write_markdown(
        build_preprocess_readme(
            split_summary=split_summary,
            config=config,
            vocab_size=vocab_size,
            nnz_train=nnz_train,
            ablation_rows=ablation_rows,
            top_ngrams=top_ngrams,
        ),
        readme_path,
    )
    return fragment_out, readme_out
