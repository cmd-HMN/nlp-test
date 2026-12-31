from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.common.cli import run_cli_action
from src.common.errors import EXIT_SUCCESS, InputNotFoundError, InvalidArgumentError, MalformedDataError
from src.common.io import write_markdown

_ALIGNMENT_MAP: dict[str, str] = {
    "left": ":---",
    "right": "---:",
    "center": ":---:",
}


def _escape_cell(value: Any) -> str:
    return " ".join(str(value).replace("|", "\\|").split())


def markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    alignments: Sequence[str] | None = None,
) -> str:
    if not headers:
        raise InvalidArgumentError("Markdown table requires at least one header.")
    header_cells = [_escape_cell(header) for header in headers]
    if alignments is None:
        sep_cells = ["---" for _ in headers]
    else:
        if len(alignments) != len(headers):
            raise InvalidArgumentError("Alignments length must match headers length.")
        sep_cells = [_ALIGNMENT_MAP.get(align.lower(), "---") for align in alignments]
    lines = [
        "| " + " | ".join(header_cells) + " |",
        "| " + " | ".join(sep_cells) + " |",
    ]
    for row in rows:
        if len(row) != len(headers):
            raise InvalidArgumentError("Each row length must match headers length.")
        lines.append("| " + " | ".join(_escape_cell(cell) for cell in row) + " |")
    return "\n".join(lines)


def assemble_report(
    fragment_paths: Sequence[Path],
    output_path: Path,
    title: str = "RevNLP Combined Report",
) -> Path:
    if not fragment_paths:
        raise InvalidArgumentError("At least one report fragment path is required.")
    sections: list[str] = []
    for fragment in fragment_paths:
        if not fragment.exists():
            raise InputNotFoundError(f"Report fragment not found: '{fragment}'")
        try:
            content = fragment.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise MalformedDataError(f"Failed to read report fragment '{fragment}': {exc}") from exc
        if content:
            sections.append(content)
    body = "\n\n---\n\n".join(sections)
    combined = f"# {title}\n\n{body}\n"
    return write_markdown(combined, output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.common.report",
        description="Assemble stage markdown fragments into a single RevNLP report.",
    )
    parser.add_argument("--data-fragment", type=Path, default=None)
    parser.add_argument("--preprocess-fragment", type=Path, default=None)
    parser.add_argument("--model-fragment", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("reports/combined_report.md"))
    parser.add_argument("--title", type=str, default="RevNLP Combined Report")
    parser.add_argument("--debug", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def _run() -> int:
        fragments = [
            path
            for path in (args.data_fragment, args.preprocess_fragment, args.model_fragment)
            if path is not None
        ]
        assemble_report(fragments, args.output, title=args.title)
        return EXIT_SUCCESS

    return run_cli_action(_run, debug=args.debug)


if __name__ == "__main__":
    raise SystemExit(main())
