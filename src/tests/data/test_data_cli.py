from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.cli import main

_PNG_HEADER = b"\x89PNG\r\n\x1a\n"


def _write_sample_raw(path: Path) -> Path:
    df = pd.DataFrame(
        {
            "rating": [5, 4, 3, 2, 1, 5, 1],
            "date": ["31-Jul-18"] * 7,
            "variation": ["Black", "White", "Black", "White", "Oak", "Black", "Gray"],
            "verified_reviews": [
                "Great speaker, love the sound!",
                "Good value and easy setup.",
                "Works fine for daily alarms.",
                "Didn't connect to wifi at all.",
                "Terrible quality, don't buy this!",
                "Amazing sound quality and voice recognition.",
                "Broke after two days, never buying again.",
            ],
            "feedback": [1, 1, 1, 0, 0, 1, 0],
        }
    )
    df.to_csv(path, index=False)
    return path


def test_data_cli_run_creates_plots_and_reports(tmp_path: Path) -> None:
    raw_path = _write_sample_raw(tmp_path / "raw.csv")
    clean_path = tmp_path / "clean.csv"
    assets_dir = tmp_path / "assets"
    fragment_path = assets_dir / "fragments" / "data.md"
    readme_path = tmp_path / "README.md"

    code = main(
        [
            "run",
            "--raw-path",
            str(raw_path),
            "--clean-path",
            str(clean_path),
            "--assets-dir",
            str(assets_dir),
            "--fragment-path",
            str(fragment_path),
            "--output-readme",
            str(readme_path),
            "--top-variations",
            "5",
        ]
    )
    assert code == 0
    assert clean_path.exists()
    assert fragment_path.exists()
    assert readme_path.exists()

    expected_pngs = (
        "sentiment_wordclouds.png",
        "class_distribution.png",
        "review_length_distribution.png",
        "variation_sentiment_rates.png",
    )
    for name in expected_pngs:
        png = assets_dir / name
        assert png.exists()
        assert png.read_bytes()[:8] == _PNG_HEADER


def test_data_cli_skip_plots_and_help(tmp_path: Path) -> None:
    raw_path = _write_sample_raw(tmp_path / "raw.csv")
    clean_path = tmp_path / "clean.csv"
    assets_dir = tmp_path / "assets"
    fragment_path = assets_dir / "fragments" / "data.md"
    readme_path = tmp_path / "README.md"

    code = main(
        [
            "--raw-path",
            str(raw_path),
            "--clean-path",
            str(clean_path),
            "--assets-dir",
            str(assets_dir),
            "--fragment-path",
            str(fragment_path),
            "--output-readme",
            str(readme_path),
            "--skip-plots",
        ]
    )
    assert code == 0
    assert not (assets_dir / "sentiment_wordclouds.png").exists()
    assert fragment_path.exists()
    assert readme_path.exists()
    assert main(["help"]) == 0


def test_data_cli_error_exit_codes(tmp_path: Path) -> None:
    assert main(["run", "--raw-path", str(tmp_path / "missing.csv"), "--skip-plots"]) == 3

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    assert main(["run", "--raw-path", str(empty_csv), "--skip-plots"]) == 4

    bad_cols = tmp_path / "bad_cols.csv"
    pd.DataFrame({"wrong_col": ["abc"]}).to_csv(bad_cols, index=False)
    assert main(["run", "--raw-path", str(bad_cols), "--skip-plots"]) == 6

    raw_path = _write_sample_raw(tmp_path / "raw.csv")
    assert main(["run", "--raw-path", str(raw_path), "--top-variations", "0", "--skip-plots"]) == 2
