"""Salida al cuaderno: solo imágenes (y videos .mp4). Con ``save_dir`` también se guardan como PNG."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .imaging import to_png

try:
    from IPython.display import Image, Video, display as _ipy_display
except ImportError:  # fuera de Jupyter: solo se guardan en disco
    _ipy_display = None


class Display:
    def __init__(self, save_dir: str | Path | None = None) -> None:
        self.save_dir = Path(save_dir) if save_dir is not None else None
        self._count = 0
        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)

    def image(self, img: np.ndarray, name: str) -> None:
        data = to_png(img)
        if _ipy_display is not None:
            _ipy_display(Image(data=data, format="png"))
        if self.save_dir is not None:
            self._count += 1
            (self.save_dir / f"{self._count:03d}_{_slug(name)}.png").write_bytes(data)

    def video(self, path: str | Path, width: int = 448) -> None:
        if _ipy_display is not None:
            _ipy_display(Video(str(path), embed=True, width=width, html_attributes="controls loop"))


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")[:60] or "imagen"
