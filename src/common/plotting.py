from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.common.errors import ReportWriteError
from src.common.io import ensure_dir

POS_COLOR: str = "#0f766e"
NEG_COLOR: str = "#be123c"
ACCENT_COLOR: str = "#1d4ed8"
NEUTRAL_COLOR: str = "#475569"


def configure_matplotlib() -> None:
    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.edgecolor": "#cbd5e1",
            "font.size": 10,
        }
    )


def save_figure(fig: Figure, path: str | Path, dpi: int = 160, close: bool = True) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    try:
        fig.savefig(target, dpi=dpi, bbox_inches="tight")
        return target
    except (OSError, ValueError, RuntimeError) as exc:
        raise ReportWriteError(f"Failed to save figure '{target}': {exc}") from exc
    finally:
        if close:
            plt.close(fig)
