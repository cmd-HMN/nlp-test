from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console

__version__: str = "0.1.0"

_MODULES: dict[str, str] = {
    "data": "src.data.cli",
    "preprocess": "src.preprocess.cli",
    "model": "src.model.cli",
    "report": "src.common.report",
}

_PIPELINE_ORDER: tuple[str, ...] = ("data", "preprocess", "model")


def _ensure_repo_root_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "src").is_dir() and str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def _usage_text() -> str:
    return (
        f"RevNLP v{__version__} — Amazon Review Sentiment NLP Pipeline\n\n"
        "Usage:\n"
        "  revnlp <command> [args...]\n\n"
        "Commands:\n"
        "  data        Download, clean, audit, plot, and report review dataset\n"
        "  preprocess  Stratified 80/20 split, sublinear TF-IDF (1,2), and ablation\n"
        "  model       4-classifier benchmark, 5-fold CV audit, charts, and model export\n"
        "  report      Assemble stage markdown fragments into combined report\n"
        "  all         Run data -> preprocess -> model sequentially\n"
        "  help        Show this help message\n"
    )


def _dispatch_module(module_name: str, args: Sequence[str]) -> int:
    _ensure_repo_root_on_path()
    target = importlib.import_module(_MODULES[module_name])
    return int(target.main(list(args)))


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help", "help"}:
        Console().print(_usage_text(), markup=False)
        return 0

    command = args[0]
    rest = args[1:]

    if command == "all":
        for stage in _PIPELINE_ORDER:
            code = _dispatch_module(stage, rest)
            if code != 0:
                return code
        return 0

    if command not in _MODULES:
        Console(stderr=True).print(
            f"[InvalidArgumentError code=2] Unknown module '{command}'. "
            "Expected one of: data, preprocess, model, report, all, help.",
            markup=False,
        )
        return 2

    return _dispatch_module(command, rest)
