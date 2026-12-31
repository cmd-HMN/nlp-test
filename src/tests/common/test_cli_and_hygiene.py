from __future__ import annotations

import ast
import io
import tokenize
from collections.abc import Sequence
from pathlib import Path

import pytest

import revnlp
from src.common.errors import EXIT_UNEXPECTED, PipelineError

_DOCSTRING_NODES = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)

_FORBIDDEN_IMPORTS: dict[str, tuple[str, ...]] = {
    "common": ("src.data", "src.preprocess", "src.model", "src.revnlp", "app"),
    "data": ("src.preprocess", "src.model", "src.revnlp", "app"),
    "preprocess": ("src.data", "src.model", "src.revnlp", "app"),
    "model": ("src.data", "src.preprocess", "src.revnlp", "app"),
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _iter_project_py_files() -> list[Path]:
    root = _repo_root()
    files = sorted((root / "src").rglob("*.py"))
    app_file = root / "app.py"
    if app_file.exists():
        files.append(app_file)
    return files


def _imported_modules(source: str) -> list[str]:
    tree = ast.parse(source)
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imports.append(node.module)
    return imports


def test_zero_comments_and_zero_docstrings() -> None:
    violations: list[str] = []
    for py_file in _iter_project_py_files():
        source = py_file.read_text(encoding="utf-8")
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                violations.append(f"{py_file}:{token.start[0]} comment: {token.string}")
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, _DOCSTRING_NODES) and ast.get_docstring(node) is not None:
                lineno = getattr(node, "lineno", 1)
                violations.append(f"{py_file}:{lineno} docstring on {type(node).__name__}")
    assert violations == []


def test_strict_layered_imports() -> None:
    root = _repo_root()
    violations: list[str] = []
    for layer, forbidden_prefixes in _FORBIDDEN_IMPORTS.items():
        layer_dir = root / "src" / layer
        if not layer_dir.is_dir():
            continue
        for py_file in sorted(layer_dir.rglob("*.py")):
            source = py_file.read_text(encoding="utf-8")
            for imported in _imported_modules(source):
                for prefix in forbidden_prefixes:
                    if imported == prefix or imported.startswith(f"{prefix}."):
                        violations.append(f"{py_file}: forbidden import '{imported}'")
    assert violations == []


def test_exit_code_registry_uniqueness() -> None:
    subclasses = PipelineError.__subclasses__()
    codes = [cls.exit_code for cls in subclasses]
    assert len(codes) == len(set(codes))
    assert set(codes) == set(range(2, 10))
    assert EXIT_UNEXPECTED == 99


def test_unified_revnlp_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    assert revnlp.main(["--help"]) == 0
    assert revnlp.main(["help"]) == 0
    assert revnlp.main(["data", "help"]) == 0
    assert revnlp.main(["preprocess", "help"]) == 0
    assert revnlp.main(["model", "help"]) == 0
    assert revnlp.main(["nonexistent"]) == 2

    calls: list[str] = []

    def _ok_dispatch(module_name: str, args: Sequence[str]) -> int:
        calls.append(module_name)
        return 0

    monkeypatch.setattr(revnlp, "_dispatch_module", _ok_dispatch)
    assert revnlp.main(["all"]) == 0
    assert calls == ["data", "preprocess", "model"]

    short_calls: list[str] = []

    def _fail_preprocess(module_name: str, args: Sequence[str]) -> int:
        short_calls.append(module_name)
        return 5 if module_name == "preprocess" else 0

    monkeypatch.setattr(revnlp, "_dispatch_module", _fail_preprocess)
    assert revnlp.main(["all"]) == 5
    assert short_calls == ["data", "preprocess"]
