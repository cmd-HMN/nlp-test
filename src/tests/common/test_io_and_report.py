from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.common.cli import run_cli_action
from src.common.errors import (
    EXIT_SUCCESS,
    EXIT_UNEXPECTED,
    EmptyDataError,
    InputNotFoundError,
    InvalidArgumentError,
    MalformedDataError,
    MissingColumnError,
)
from src.common.io import (
    load_artifact,
    load_csv,
    resolve_csv_input,
    save_artifact,
    write_csv,
)
from src.common.plotting import (
    ACCENT_COLOR,
    NEG_COLOR,
    NEUTRAL_COLOR,
    POS_COLOR,
    configure_matplotlib,
    save_figure,
)
from src.common.report import assemble_report, main, markdown_table


def test_csv_roundtrip_and_errors(tmp_path: Path) -> None:
    df = pd.DataFrame({"reviewText": ["Great product", "Bad cable"], "overall": [5, 1]})
    csv_path = tmp_path / "nested" / "reviews.csv"
    written = write_csv(df, csv_path)
    assert written == csv_path
    assert resolve_csv_input(csv_path.parent) == csv_path

    loaded = load_csv(csv_path, required_columns=["reviewText", "overall"])
    pd.testing.assert_frame_equal(loaded, df)

    with pytest.raises(MissingColumnError):
        load_csv(csv_path, required_columns=["reviewText", "missing"])

    with pytest.raises(InputNotFoundError):
        load_csv(tmp_path / "does_not_exist.csv")

    bad_suffix = tmp_path / "notes.txt"
    bad_suffix.write_text("hello", encoding="utf-8")
    with pytest.raises(MalformedDataError):
        load_csv(bad_suffix)

    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(EmptyDataError):
        load_csv(empty_file)


def test_artifact_roundtrip_and_errors(tmp_path: Path) -> None:
    payload = {"accuracy": 0.91, "features": ["not work", "great"]}
    artifact_path = tmp_path / "models" / "bundle.joblib"
    saved = save_artifact(payload, artifact_path)
    assert saved == artifact_path
    assert load_artifact(artifact_path) == payload

    with pytest.raises(InputNotFoundError):
        load_artifact(tmp_path / "missing.joblib")

    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"not-a-valid-joblib-payload")
    with pytest.raises(MalformedDataError):
        load_artifact(corrupt)


def test_save_figure_writes_valid_png(tmp_path: Path) -> None:
    configure_matplotlib()
    fig, ax = plt.subplots()
    ax.bar(["Pos", "Neg"], [10, 4], color=[POS_COLOR, NEG_COLOR])
    ax.axhline(5, color=ACCENT_COLOR, linestyle="--")
    ax.set_title("Sentiment", color=NEUTRAL_COLOR)

    png_path = tmp_path / "plots" / "sentiment.png"
    out = save_figure(fig, png_path)
    assert out == png_path
    header = png_path.read_bytes()[:8]
    assert header == b"\x89PNG\r\n\x1a\n"


def test_run_cli_action_exit_codes() -> None:
    assert run_cli_action(lambda: EXIT_SUCCESS) == 0

    def _missing() -> int:
        raise InputNotFoundError("file missing")

    def _boom() -> int:
        raise RuntimeError("unexpected boom")

    assert run_cli_action(_missing) == InputNotFoundError.exit_code
    assert run_cli_action(_boom) == EXIT_UNEXPECTED

    with pytest.raises(InputNotFoundError):
        run_cli_action(_missing, debug=True)


def test_markdown_table_and_report_assembly(tmp_path: Path) -> None:
    table = markdown_table(
        ["Model", "F1"],
        [["LogReg", "0.91"], ["LinearSVC", "0.92"]],
        alignments=["left", "right"],
    )
    lines = table.splitlines()
    assert lines[0] == "| Model | F1 |"
    assert lines[1] == "| :--- | ---: |"
    assert lines[2] == "| LogReg | 0.91 |"

    with pytest.raises(InvalidArgumentError):
        markdown_table([], [])

    frag_data = tmp_path / "data.md"
    frag_model = tmp_path / "model.md"
    frag_data.write_text("## Data Summary\n\nRows: 100", encoding="utf-8")
    frag_model.write_text("## Model Summary\n\nF1: 0.92", encoding="utf-8")

    out_path = tmp_path / "reports" / "combined.md"
    assembled = assemble_report([frag_data, frag_model], out_path, title="Test Report")
    content = assembled.read_text(encoding="utf-8")
    assert content.startswith("# Test Report\n")
    assert "## Data Summary" in content
    assert "## Model Summary" in content

    cli_out = tmp_path / "reports" / "cli_combined.md"
    exit_code = main(
        [
            "--data-fragment",
            str(frag_data),
            "--model-fragment",
            str(frag_model),
            "--output",
            str(cli_out),
        ]
    )
    assert exit_code == 0
    assert cli_out.exists()
