"""Clean-image loading and canonical resizing.

The module name is retained for compatibility with the original extraction code.
No image perturbations are used by the finalized method.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


# Read the image and window higher-bit-depth intensities.
def load_image(path: str, color: bool = True) -> Image.Image:
    img = Image.open(path)
    img.load()
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = np.percentile(arr, [0.5, 99.5])
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
        img = Image.fromarray((arr * 255).astype(np.uint8))
    if not color:
        img = img.convert("L")
    return img.convert("RGB")


# Resize the shorter side while preserving aspect ratio.
def canonical_resize(img: Image.Image, size: int) -> Image.Image:
    if not size:
        return img
    w, h = img.size
    scale = size / min(w, h)
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)


# Load and canonically resize a clean image.
def prepare_image(path: str, sample_id: str, color: bool, canonical: int,
                  family: str | None = None, value: float | None = None) -> Image.Image:
    """Load and resize a clean image using the original preprocessing."""
    if family is not None or value is not None:
        raise ValueError("Only clean images are supported.")
    return canonical_resize(load_image(path, color), canonical)
