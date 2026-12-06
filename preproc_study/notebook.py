"""Salida al cuaderno (texto, imágenes, tablas, videos) y, si se pide, copia en disco."""
from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .imaging import to_png

try:
    from IPython.display import HTML, Image, Markdown, Video, display as _ipy_display
except ImportError:  # fuera de Jupyter: solo texto en consola
    _ipy_display = None


class Display:
    """Muestra en el cuaderno. Con ``save_dir`` guarda cada imagen como PNG y arma ``reporte.md``."""

    def __init__(self, save_dir: str | Path | None = None) -> None:
        self.save_dir = Path(save_dir) if save_dir is not None else None
        self._count = 0
        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            (self.save_dir / "reporte.md").write_text("", encoding="utf-8")

    def markdown(self, text: str) -> None:
        if _ipy_display is not None:
            _ipy_display(Markdown(text))
        else:
            print(text)
        self._append(text)

    def image(self, img: np.ndarray, name: str) -> None:
        data = to_png(img)
        if _ipy_display is not None:
            _ipy_display(Image(data=data, format="png"))
        if self.save_dir is not None:
            self._count += 1
            fname = f"{self._count:03d}_{_slug(name)}.png"
            (self.save_dir / fname).write_bytes(data)
            self._append(f"![{name}]({fname})")

    def table(self, header: Sequence[str], rows: Sequence[Sequence[Any]], max_rows: int | None = None) -> None:
        shown = list(rows if max_rows is None else rows[:max_rows])
        md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        md += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in shown]
        if max_rows is not None and len(rows) > max_rows:
            md.append(f"\n*… {len(rows) - max_rows} filas más*")
        text = "\n".join(md)
        if _ipy_display is not None:
            _ipy_display(Markdown(text))
        else:
            print(text)
        self._append(text)

    def video(self, path: str | Path, width: int = 448) -> None:
        if _ipy_display is not None:
            _ipy_display(Video(str(path), embed=True, width=width, html_attributes="controls loop"))
        self._append(f"[{Path(path).name}]({Path(path).as_posix()})")

    def html(self, text: str) -> None:
        if _ipy_display is not None:
            _ipy_display(HTML(text))
        else:
            print(html.unescape(re.sub(r"<[^>]+>", "", text)))

    def _append(self, text: str) -> None:
        if self.save_dir is not None:
            with open(self.save_dir / "reporte.md", "a", encoding="utf-8") as f:
                f.write(text + "\n\n")


def _cell(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.3f}" if np.isfinite(v) else "—"
    return str(v)


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")[:60] or "imagen"
