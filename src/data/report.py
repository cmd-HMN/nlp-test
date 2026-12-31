from __future__ import annotations

from pathlib import Path

from src.common.io import write_markdown
from src.common.report import markdown_table
from src.data.analysis import DataAuditSummary
from src.data.cleaning import CleaningResult


def _format_pvalue(pvalue: float | None) -> str:
    if pvalue is None:
        return "N/A"
    if pvalue < 1e-4:
        return "< 0.0001"
    return f"{pvalue:.4f}"


def build_data_fragment(
    cleaning: CleaningResult,
    summary: DataAuditSummary,
    asset_prefix: str = "../assets",
) -> str:
    cb = summary.class_balance
    imbalance_str = f"{cb.imbalance_ratio:.2f}:1" if cb.imbalance_ratio is not None else "N/A"

    funnel_table = markdown_table(
        ["Stage", "Rows / Metric", "Notes"],
        [
            ["Raw Input", f"{cleaning.rows_before:,}", f"Memory: {cleaning.memory_mb_before:.2f} MB"],
            ["Dropped Blank / Empty", f"-{cleaning.dropped_blank:,}", "Missing raw text or empty after NLP clean"],
            ["Dropped Invalid Ranges", f"-{cleaning.dropped_invalid:,}", "Rating outside [1, 5] or feedback not in {0, 1}"],
            ["Dropped Exact Duplicates", f"-{cleaning.dropped_duplicates:,}", "Exact duplicates across raw columns"],
            ["Clean Output", f"{cleaning.rows_after:,}", f"Memory: {cleaning.memory_mb_after:.2f} MB"],
        ],
        alignments=["left", "right", "left"],
    )

    audit_rows = [
        [entry.step, entry.issue, entry.action, f"{entry.rows_affected:,}"]
        for entry in cleaning.audit.entries
    ]
    audit_table = markdown_table(
        ["Step", "Issue", "Action", "Rows Affected"],
        audit_rows,
        alignments=["left", "left", "left", "right"],
    )

    length_rows = [
        [
            "Overall",
            f"{summary.overall_length.count:,}",
            f"{summary.overall_length.mean_words:.1f}",
            f"{summary.overall_length.median_words:.1f}",
            f"{summary.overall_length.p95_words:.1f}",
            f"{summary.overall_length.max_words:,}",
        ]
    ]
    for label, name in ((1, "Positive (1)"), (0, "Negative (0)")):
        if label in summary.length_by_feedback:
            grp = summary.length_by_feedback[label]
            length_rows.append(
                [
                    name,
                    f"{grp.count:,}",
                    f"{grp.mean_words:.1f}",
                    f"{grp.median_words:.1f}",
                    f"{grp.p95_words:.1f}",
                    f"{grp.max_words:,}",
                ]
            )
    length_table = markdown_table(
        ["Segment", "Reviews", "Mean Words", "Median Words", "P95 Words", "Max Words"],
        length_rows,
        alignments=["left", "right", "right", "right", "right", "right"],
    )

    leak = summary.rating_leakage
    crosstab_rows = [
        [str(star), f"{counts.get(0, 0):,}", f"{counts.get(1, 0):,}"]
        for star, counts in sorted(leak.crosstab.items())
    ]
    crosstab_table = markdown_table(
        ["Star Rating", "Feedback = 0 (Negative)", "Feedback = 1 (Positive)"],
        crosstab_rows,
        alignments=["right", "right", "right"],
    )

    var_rows = [
        [
            str(item["variation"]),
            f"{int(item['count']):,}",
            f"{float(item['positive_rate']) * 100.0:.1f}%",
            f"{float(item['negative_rate']) * 100.0:.1f}%",
            f"{float(item['mean_rating']):.2f}",
        ]
        for item in summary.top_variations[:10]
    ]
    var_table = markdown_table(
        ["Variation", "Reviews", "Positive %", "Negative %", "Mean Rating"],
        var_rows,
        alignments=["left", "right", "right", "right", "right"],
    )

    pos_words = ", ".join(f"`{w}` ({c})" for w, c in summary.top_words_by_class.get(1, [])[:10])
    neg_words = ", ".join(f"`{w}` ({c})" for w, c in summary.top_words_by_class.get(0, [])[:10])

    sections = [
        "## Data Cleaning Funnel\n\n" + funnel_table,
        "### Cleaning Audit Log\n\n" + audit_table,
        (
            "## Class Balance & Review Length Statistics\n\n"
            f"- **Positive (`feedback=1`)**: {cb.positive_count:,} ({cb.positive_rate * 100.0:.2f}%)\n"
            f"- **Negative (`feedback=0`)**: {cb.negative_count:,} ({cb.negative_rate * 100.0:.2f}%)\n"
            f"- **Imbalance Ratio**: {imbalance_str}\n"
            f"- **Length Mann-Whitney U p-value**: {_format_pvalue(summary.length_mwu_pvalue)}\n\n"
            + length_table
        ),
        (
            "## Rating-to-Feedback Leakage Audit\n\n"
            f"> {leak.leakage_warning}\n\n"
            f"- **Deterministic Mapping Rate (`1-2 -> 0`, `3-5 -> 1`)**: {leak.perfect_mapping_rate * 100.0:.2f}%\n"
            f"- **Spearman Rank Correlation (`rho`)**: {leak.spearman_rho:.4f}\n\n"
            + crosstab_table
        ),
        (
            "## Top Variations & Vocabulary\n\n"
            + var_table
            + "\n\n"
            + f"- **Top Positive Tokens**: {pos_words}\n"
            + f"- **Top Negative Tokens**: {neg_words}"
        ),
        (
            "## Visual Diagnostics\n\n"
            f"![Sentiment Word Clouds]({asset_prefix}/sentiment_wordclouds.png)\n\n"
            f"![Class Distribution]({asset_prefix}/class_distribution.png)\n\n"
            f"![Review Length Distribution]({asset_prefix}/review_length_distribution.png)\n\n"
            f"![Variation Sentiment Rates]({asset_prefix}/variation_sentiment_rates.png)"
        ),
    ]
    return "\n\n".join(sections) + "\n"


def build_data_readme(
    cleaning: CleaningResult,
    summary: DataAuditSummary,
) -> str:
    commands_table = markdown_table(
        ["Subcommand", "Purpose"],
        [
            ["`uv run python -m src.data run`", "Clean dataset, compute audit metrics, render 4 PNG charts, and write fragment + README"],
            ["`uv run python -m src.data download`", "Download Amazon reviews ZIP from Kaggle and extract raw CSV"],
            ["`uv run python -m src.data clean`", "Run 5-step cleaning pipeline and write `data/clean/reviews_clean.csv`"],
            ["`uv run python -m src.data analyze`", "Run class balance, review length, and rating-leakage audit"],
            ["`uv run python -m src.data plot`", "Render all 4 data diagnostic charts to `src/assets/`"],
            ["`uv run python -m src.data report`", "Regenerate `src/assets/fragments/data.md` and `src/data/README.md`"],
        ],
        alignments=["left", "left"],
    )
    header = (
        '<div align="center">\n\n'
        "# `src.data` — Dataset Ingestion, Cleaning & Audit\n\n"
        "[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](../../.python-version)\n"
        "[![Rows Clean](https://img.shields.io/badge/Clean_Reviews-"
        f"{cleaning.rows_after:,}"
        "-0f766e)](../../data/clean/reviews_clean.csv)\n"
        "[![Leakage Guard](https://img.shields.io/badge/Rating_Leakage-Audited-be123c)](#rating-to-feedback-leakage-audit)\n\n"
        "[Root](../../README.md) · **Data** · [Preprocess](../preprocess/README.md) · "
        "[Model](../model/README.md) · [Common](../common/README.md)\n\n"
        "</div>\n\n---\n\n"
        "## CLI Commands\n\n"
        + commands_table
        + "\n\n---\n\n"
    )
    body = build_data_fragment(cleaning, summary, asset_prefix="../assets")
    footer = "\n---\n\n## License\n\nLicensed under the [MIT License](../../LICENSE).\n"
    return header + body + footer


def write_data_reports(
    cleaning: CleaningResult,
    summary: DataAuditSummary,
    *,
    fragment_path: str | Path = Path("src/assets/fragments/data.md"),
    readme_path: str | Path = Path("src/data/README.md"),
) -> tuple[Path, Path]:
    fragment_out = write_markdown(build_data_fragment(cleaning, summary), fragment_path)
    readme_out = write_markdown(build_data_readme(cleaning, summary), readme_path)
    return fragment_out, readme_out
