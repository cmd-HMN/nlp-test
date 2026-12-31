from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.preprocess.cli import main

_PNG_HEADER = b"\x89PNG\r\n\x1a\n"


def _write_clean_csv(path: Path) -> Path:
    pos = [
        "great speaker love sound quality",
        "amazing sound speaker works great",
        "love smart speaker easy setup",
        "great product love sound",
        "easy setup works great speaker",
        "amazing speaker love quality",
        "great sound easy setup works",
        "love speaker great quality",
        "works great amazing sound",
        "easy setup great speaker",
        "great sound quality speaker",
        "love smart device works great",
    ]
    neg = [
        "not good broken device",
        "not good stopped working fast",
        "not good terrible sound broken",
        "terrible device not work",
        "stopped working not good",
        "broken speaker not work",
        "not good never buy again",
        "terrible quality not work",
        "not good broken fast",
        "not work terrible device",
        "broken device not good",
        "stopped working terrible quality",
    ]
    df = pd.DataFrame(
        {
            "cleaned_text": pos + neg,
            "feedback": [1] * len(pos) + [0] * len(neg),
        }
    )
    df.to_csv(path, index=False)
    return path


def test_preprocess_cli_run_creates_charts_and_reports(tmp_path: Path) -> None:
    clean_csv = _write_clean_csv(tmp_path / "clean.csv")
    train_path = tmp_path / "splits" / "train.csv"
    test_path = tmp_path / "splits" / "test.csv"
    vec_path = tmp_path / "models" / "tfidf.joblib"
    assets_dir = tmp_path / "assets"
    fragment_path = assets_dir / "fragments" / "preprocess.md"
    readme_path = tmp_path / "README.md"

    code = main(
        [
            "run",
            "--input-path",
            str(clean_csv),
            "--train-path",
            str(train_path),
            "--test-path",
            str(test_path),
            "--vectorizer-path",
            str(vec_path),
            "--assets-dir",
            str(assets_dir),
            "--fragment-path",
            str(fragment_path),
            "--output-readme",
            str(readme_path),
            "--cv-folds",
            "3",
            "--min-df",
            "1",
        ]
    )
    assert code == 0
    assert train_path.exists()
    assert test_path.exists()
    assert vec_path.exists()
    assert fragment_path.exists()
    assert readme_path.exists()

    for name in ("top_tfidf_ngrams.png", "vectorizer_ablation.png"):
        png = assets_dir / name
        assert png.exists()
        assert png.read_bytes()[:8] == _PNG_HEADER


def test_preprocess_cli_skip_charts_and_help(tmp_path: Path) -> None:
    clean_csv = _write_clean_csv(tmp_path / "clean.csv")
    assets_dir = tmp_path / "assets"
    fragment_path = assets_dir / "fragments" / "preprocess.md"
    readme_path = tmp_path / "README.md"

    code = main(
        [
            "--input-path",
            str(clean_csv),
            "--train-path",
            str(tmp_path / "train.csv"),
            "--test-path",
            str(tmp_path / "test.csv"),
            "--vectorizer-path",
            str(tmp_path / "vec.joblib"),
            "--assets-dir",
            str(assets_dir),
            "--fragment-path",
            str(fragment_path),
            "--output-readme",
            str(readme_path),
            "--cv-folds",
            "3",
            "--min-df",
            "1",
            "--skip-charts",
        ]
    )
    assert code == 0
    assert not (assets_dir / "top_tfidf_ngrams.png").exists()
    assert fragment_path.exists()
    assert readme_path.exists()
    assert main(["help"]) == 0


def test_preprocess_cli_error_exit_codes(tmp_path: Path) -> None:
    assert main(["run", "--input-path", str(tmp_path / "missing.csv"), "--skip-charts"]) == 3

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    assert main(["run", "--input-path", str(empty_csv), "--skip-charts"]) == 4

    bad_cols = tmp_path / "bad_cols.csv"
    pd.DataFrame({"wrong_col": ["hello"]}).to_csv(bad_cols, index=False)
    assert main(["run", "--input-path", str(bad_cols), "--skip-charts"]) == 6

    clean_csv = _write_clean_csv(tmp_path / "clean.csv")
    assert main(["run", "--input-path", str(clean_csv), "--test-size", "1.5", "--skip-charts"]) == 2
    assert main(["run", "--input-path", str(clean_csv), "--cv-folds", "1", "--skip-charts"]) == 2
