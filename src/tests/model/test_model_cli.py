from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.common.io import save_artifact
from src.model.cli import main

_PNG_HEADER = b"\x89PNG\r\n\x1a\n"


def _write_synthetic_artifacts(tmp_path: Path) -> tuple[Path, Path, Path]:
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
    ]
    train_df = pd.DataFrame(
        {
            "cleaned_text": pos * 2 + neg * 2,
            "feedback": [1] * (len(pos) * 2) + [0] * (len(neg) * 2),
        }
    )
    test_df = pd.DataFrame(
        {
            "cleaned_text": pos[:5] + neg[:5],
            "feedback": [1] * 5 + [0] * 5,
        }
    )
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    vec_path = tmp_path / "vectorizer.joblib"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    vec.fit(train_df["cleaned_text"].tolist())
    save_artifact(vec, vec_path)
    return train_path, test_path, vec_path


def test_model_cli_run_creates_all_5_charts_and_reports(tmp_path: Path) -> None:
    train_path, test_path, vec_path = _write_synthetic_artifacts(tmp_path)
    assets_dir = tmp_path / "assets"
    model_path = tmp_path / "best_model.joblib"
    csv_path = assets_dir / "model_comparison.csv"
    md_path = assets_dir / "model_comparison.md"
    fragment_path = assets_dir / "fragments" / "model.md"
    readme_path = tmp_path / "README.md"

    code = main(
        [
            "run",
            "--train-path",
            str(train_path),
            "--test-path",
            str(test_path),
            "--vectorizer-path",
            str(vec_path),
            "--model-path",
            str(model_path),
            "--assets-dir",
            str(assets_dir),
            "--comparison-csv",
            str(csv_path),
            "--comparison-md",
            str(md_path),
            "--fragment-path",
            str(fragment_path),
            "--output-readme",
            str(readme_path),
            "--cv-folds",
            "3",
            "--svc-cv",
            "2",
        ]
    )
    assert code == 0
    assert model_path.exists()
    assert csv_path.exists()
    assert md_path.exists()
    assert fragment_path.exists()
    assert readme_path.exists()

    expected_pngs = (
        "confusion_matrices.png",
        "selected_model_confusion_matrix.png",
        "model_comparison.png",
        "cv_vs_test_comparison.png",
        "roc_curves.png",
    )
    for name in expected_pngs:
        png = assets_dir / name
        assert png.exists()
        assert png.read_bytes()[:8] == _PNG_HEADER


def test_model_cli_skip_charts_and_help(tmp_path: Path) -> None:
    train_path, test_path, vec_path = _write_synthetic_artifacts(tmp_path)
    assets_dir = tmp_path / "assets"
    fragment_path = assets_dir / "fragments" / "model.md"
    readme_path = tmp_path / "README.md"

    code = main(
        [
            "--train-path",
            str(train_path),
            "--test-path",
            str(test_path),
            "--vectorizer-path",
            str(vec_path),
            "--model-path",
            str(tmp_path / "best.joblib"),
            "--assets-dir",
            str(assets_dir),
            "--comparison-csv",
            str(tmp_path / "cmp.csv"),
            "--comparison-md",
            str(tmp_path / "cmp.md"),
            "--fragment-path",
            str(fragment_path),
            "--output-readme",
            str(readme_path),
            "--cv-folds",
            "3",
            "--svc-cv",
            "2",
            "--skip-charts",
        ]
    )
    assert code == 0
    assert not (assets_dir / "roc_curves.png").exists()
    assert fragment_path.exists()
    assert readme_path.exists()
    assert main(["help"]) == 0


def test_model_cli_error_exit_codes(tmp_path: Path) -> None:
    train_path, test_path, vec_path = _write_synthetic_artifacts(tmp_path)

    assert main(["run", "--train-path", str(tmp_path / "missing.csv"), "--skip-charts"]) == 3

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    assert main(["run", "--train-path", str(empty_csv), "--test-path", str(test_path), "--skip-charts"]) == 4

    bad_cols = tmp_path / "bad_cols.csv"
    pd.DataFrame({"wrong": ["a"]}).to_csv(bad_cols, index=False)
    assert main(["run", "--train-path", str(bad_cols), "--test-path", str(test_path), "--skip-charts"]) == 6

    assert (
        main(
            [
                "run",
                "--train-path",
                str(train_path),
                "--test-path",
                str(test_path),
                "--vectorizer-path",
                str(vec_path),
                "--cv-folds",
                "1",
                "--skip-charts",
            ]
        )
        == 2
    )
