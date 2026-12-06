"""pHash etapa por etapa: gris de análisis → 32×32 → DCT → bloque 8×8 → bits."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy.fft import dct

from preproc.phash import HASH_SIZE, RESIZE, _area_matrix, hamming, phash

from .imaging import RED, bit_grid, heatmap, hconcat, labeled, resize_to, vconcat
from .views_common import analysis_gray_tile, frame_tile, timecode

if TYPE_CHECKING:
    from .study import VideoStudy


@dataclass
class PhashStages:
    small: np.ndarray    # (32, 32) reducción por área
    coeffs: np.ndarray   # (32, 32) DCT 2D
    block: np.ndarray    # (8, 8) frecuencias bajas
    median: float
    bits: np.ndarray     # (8, 8) bool
    value: int


def phash_stages(gray: np.ndarray) -> PhashStages:
    """Repite ``preproc.phash.phash_batch`` para un cuadro, guardando cada etapa."""
    x = np.asarray(gray, dtype=np.float64)[None]   # lote de 1: mismas operaciones que phash_batch
    _, h, w = x.shape
    small_b = _area_matrix(h, RESIZE) @ x @ _area_matrix(w, RESIZE).T
    coeffs_b = dct(dct(small_b, type=2, axis=1, norm="ortho"), type=2, axis=2, norm="ortho")
    small, coeffs = small_b[0], coeffs_b[0]
    block = coeffs[:HASH_SIZE, :HASH_SIZE]
    median = float(np.median(block))
    bits = block > median
    value = int(np.packbits(bits.reshape(-1)).view(">u8")[0])
    expected = phash(np.asarray(gray, dtype=np.uint8))
    if value != expected:
        raise RuntimeError("phash_stages no coincide con preproc.phash")
    return PhashStages(small, coeffs, block, median, bits, value)


def hash_bits(value: int) -> np.ndarray:
    """Bits 8×8 de un hash de 64 bits (el primer bit es el más significativo)."""
    return np.array([(int(value) >> (63 - k)) & 1 for k in range(64)], dtype=bool).reshape(8, 8)


def stages_row(study: "VideoStudy", index: int, cell: int = 160) -> tuple[np.ndarray, PhashStages]:
    st = phash_stages(study.decoding.gray[index])
    real = frame_tile(study, index, [f"#{index}  t={timecode(index, study.cfg.fps)}", "cuadro real"],
                      width=min(study.frames.width, 240))
    gray = analysis_gray_tile(study, index, ["1. gris de analisis", "(ampliado)"], width=min(study.frames.width, 240))
    small = labeled(resize_to(st.small, cell, cell, nearest=True), ["2. reduccion 32x32", "(por area)"])
    mag = np.log1p(np.abs(st.coeffs))
    dct_img = resize_to(heatmap(mag), cell, cell, nearest=True)
    box = int(cell * HASH_SIZE / RESIZE)
    cv2.rectangle(dct_img, (0, 0), (box, box), RED, 2)
    dct_img = labeled(dct_img, ["3. log|DCT| 32x32", "rojo: 8x8 bajas frec."])
    block = labeled(resize_to(heatmap(st.block), cell, cell, nearest=True),
                    ["4. bloque 8x8", f"mediana {st.median:.1f}"])
    bits = labeled(bit_grid(st.bits, cell=cell // 8), ["5. bits: > mediana", f"hash {st.value:016x}"])
    return hconcat([real, gray, small, dct_img, block, bits], pad=8), st


def show(study: "VideoStudy", frame: int, other: int | None = None) -> None:
    disp = study.display
    row, st = stages_row(study, frame)
    disp.markdown(f"#### pHash del cuadro {frame}\nEl gris de análisis se reduce a 32×32 promediando por área, se"
                  " aplica la DCT 2D, se toman las 8×8 frecuencias más bajas y cada bit vale 1 si su coeficiente"
                  " supera la mediana del bloque (la mediana incluye el coeficiente DC).")
    if other is None:
        disp.image(row, f"phash_{frame}")
        return
    row2, st2 = stages_row(study, other)
    diff = st.bits != st2.bits
    d = hamming(st.value, st2.value)
    xor = labeled(bit_grid(st2.bits, cell=20, highlight=diff), [f"bits distintos: {d} de 64", "(rojo)"])
    disp.image(vconcat([row, row2, xor], pad=12), f"phash_{frame}_vs_{other}")
