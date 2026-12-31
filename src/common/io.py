from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.common.errors import (
    EmptyDataError,
    InputNotFoundError,
    MalformedDataError,
    ReportWriteError,
)
from src.common.validation import require_columns


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ReportWriteError(f"Failed to create directory '{target}': {exc}") from exc
    return target


def resolve_csv_input(path: str | Path) -> Path:
    candidate = Path(path)
    if not candidate.exists():
        raise InputNotFoundError(f"Input path not found: '{candidate}'")
    if candidate.is_dir():
        csv_files = sorted(
            item for item in candidate.iterdir() if item.is_file() and item.suffix.lower() == ".csv"
        )
        if not csv_files:
            raise InputNotFoundError(f"No CSV files found in directory: '{candidate}'")
        return csv_files[0]
    if candidate.suffix.lower() != ".csv":
        raise MalformedDataError(f"Unsupported input suffix '{candidate.suffix}': expected '.csv'")
    return candidate


def load_csv(path: str | Path, required_columns: Sequence[str] | None = None) -> pd.DataFrame:
    csv_path = resolve_csv_input(path)
    if csv_path.stat().st_size == 0:
        raise EmptyDataError(f"CSV file is empty: '{csv_path}'")
    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError as exc:
        raise EmptyDataError(f"CSV file contains no data: '{csv_path}'") from exc
    except (pd.errors.ParserError, UnicodeDecodeError, OSError, ValueError) as exc:
        raise MalformedDataError(f"Failed to parse CSV '{csv_path}': {exc}") from exc
    if df.empty:
        raise EmptyDataError(f"CSV file contains zero rows: '{csv_path}'")
    if required_columns:
        require_columns(df, required_columns)
    return df


def _cleanup_temp(path: Path | None) -> None:
    if path is None or not path.exists():
        return
    try:
        path.unlink()
    except OSError:
        return


def write_csv(df: pd.DataFrame, path: str | Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            df.to_csv(handle, index=False)
        os.replace(tmp_path, target)
        return target
    except (OSError, ValueError) as exc:
        _cleanup_temp(tmp_path)
        raise ReportWriteError(f"Failed to write CSV '{target}': {exc}") from exc


def write_markdown(content: str, path: str | Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
        os.replace(tmp_path, target)
        return target
    except OSError as exc:
        _cleanup_temp(tmp_path)
        raise ReportWriteError(f"Failed to write markdown '{target}': {exc}") from exc


def save_artifact(obj: Any, path: str | Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        joblib.dump(obj, tmp_path)
        os.replace(tmp_path, target)
        return target
    except (OSError, ValueError, TypeError) as exc:
        _cleanup_temp(tmp_path)
        raise ReportWriteError(f"Failed to save artifact '{target}': {exc}") from exc


def load_artifact(path: str | Path) -> Any:
    target = Path(path)
    if not target.exists():
        raise InputNotFoundError(f"Artifact not found: '{target}'")
    try:
        return joblib.load(target)
    except Exception as exc:
        raise MalformedDataError(f"Failed to load artifact '{target}': {exc}") from exc
