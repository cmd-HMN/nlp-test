from __future__ import annotations

EXIT_SUCCESS: int = 0
EXIT_UNEXPECTED: int = 99


class PipelineError(Exception):
    exit_code: int = EXIT_UNEXPECTED

    def __init__(self, message: str, *, exit_code: int | None = None) -> None:
        cleaned = " ".join(str(message).split())
        self.message: str = cleaned
        if exit_code is not None:
            self.exit_code = exit_code
        super().__init__(cleaned)


class InvalidArgumentError(PipelineError):
    exit_code: int = 2


class InputNotFoundError(PipelineError):
    exit_code: int = 3


class EmptyDataError(PipelineError):
    exit_code: int = 4


class MalformedDataError(PipelineError):
    exit_code: int = 5


class MissingColumnError(PipelineError):
    exit_code: int = 6


class AnalysisError(PipelineError):
    exit_code: int = 7


class ReportWriteError(PipelineError):
    exit_code: int = 8


class TransformError(PipelineError):
    exit_code: int = 9


EXIT_CODE_TABLE: tuple[tuple[int, str, str], ...] = (
    (EXIT_SUCCESS, "Success", "Pipeline completed without error."),
    (InvalidArgumentError.exit_code, "InvalidArgumentError", "Invalid CLI argument or configuration value."),
    (InputNotFoundError.exit_code, "InputNotFoundError", "Required input file or directory does not exist."),
    (EmptyDataError.exit_code, "EmptyDataError", "Input dataset is empty or contains no usable rows."),
    (MalformedDataError.exit_code, "MalformedDataError", "Input file is corrupted, unreadable, or malformed."),
    (MissingColumnError.exit_code, "MissingColumnError", "Required dataset column is missing."),
    (AnalysisError.exit_code, "AnalysisError", "Analytical computation or model training failed."),
    (ReportWriteError.exit_code, "ReportWriteError", "Failed to write output report or artifact."),
    (TransformError.exit_code, "TransformError", "Data transformation or preprocessing step failed."),
    (EXIT_UNEXPECTED, "UnexpectedError", "Unhandled unexpected pipeline error."),
)


def format_cli_error(error: PipelineError) -> str:
    return f"[{type(error).__name__} code={error.exit_code}] {error.message}"
