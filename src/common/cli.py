from __future__ import annotations

from collections.abc import Callable

from rich.console import Console

from src.common.errors import EXIT_UNEXPECTED, PipelineError, format_cli_error


def run_cli_action(action: Callable[[], int], debug: bool = False) -> int:
    stderr_console = Console(stderr=True)
    try:
        return int(action())
    except PipelineError as exc:
        if debug:
            raise
        stderr_console.print(format_cli_error(exc), markup=False)
        return exc.exit_code
    except Exception as exc:
        if debug:
            raise
        sanitized = " ".join(str(exc).split())
        stderr_console.print(
            f"[UnexpectedError code={EXIT_UNEXPECTED}] {type(exc).__name__}: {sanitized}",
            markup=False,
        )
        return EXIT_UNEXPECTED
