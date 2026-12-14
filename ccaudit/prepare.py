"""One-time image preparation for domains whose raw images are large or not standard image files.

Every prepared image is a square PNG (default 1024 x 1024): the content is padded to a square with
background, never stretched, then resized. The pipeline's own loader (perturb.load_image) then reads
it exactly as it reads any other PNG.

  fundus  crop to the round field of view (pixels brighter than a small threshold), pad, resize.
          No colour normalization.
  dicom   read the pixel data, apply the modality rescale if present, correct polarity
          (MONOCHROME1 is inverted so that higher = brighter), keep the stored bit depth
          (8-bit stays 8-bit; deeper data is saved as 16-bit PNG, so no precision is lost here;
          the loader later applies its usual 0.5-99.5 percentile window to 16-bit images), pad, resize.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_SIZE = 1024


# Return the prepared image path for a sample.
def prepared_path(dcfg: dict, sample_id: str) -> Path:
    return Path(dcfg["prepared_dir"]).expanduser() / f"{sample_id}.png"


# Select the prepared or original image path.
def image_path_for(dcfg: dict, sample_id: str, original: str) -> str:
    """The prepared file (default) or the original file (used by scripts/prepare_images.py)."""
    if dcfg.get("use_prepared", True) and dcfg.get("prepared_dir"):
        return str(prepared_path(dcfg, sample_id))
    return str(original)


# Pad an image array to a square without stretching.
def _pad_square(arr: np.ndarray, fill) -> np.ndarray:
    h, w = arr.shape[:2]
    side = max(h, w)
    out = np.full((side, side) + arr.shape[2:], fill, dtype=arr.dtype)
    top, left = (side - h) // 2, (side - w) // 2
    out[top:top + h, left:left + w] = arr
    return out


# Resize an image while retaining floating-point precision.
def _resize_float(arr: np.ndarray, size: int) -> np.ndarray:
    """Resize a 2-D array with anti-aliasing, in float precision."""
    img = Image.fromarray(arr.astype(np.float32), mode="F")
    return np.asarray(img.resize((size, size), Image.BICUBIC), dtype=np.float32)


# Crop the field of view, pad to a square and resize the fundus image.
def prepare_fundus(src: str, dst: str, size: int = DEFAULT_SIZE, threshold: int = 10) -> dict:
    img = Image.open(src).convert("RGB")
    arr = np.asarray(img)
    mask = arr.max(axis=2) > threshold
    box = (0, 0, arr.shape[1], arr.shape[0])
    if mask.mean() > 0.05:                       # a field of view was found
        rows = np.flatnonzero(mask.mean(axis=1) > 0.01)
        cols = np.flatnonzero(mask.mean(axis=0) > 0.01)
        if len(rows) and len(cols):
            box = (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)
    crop = arr[box[1]:box[3], box[0]:box[2]]
    square = _pad_square(crop, 0)
    out = Image.fromarray(square).resize((size, size), Image.LANCZOS)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    out.save(dst)
    return {"orig_w": arr.shape[1], "orig_h": arr.shape[0], "crop_box": ",".join(map(str, box)),
            "fov_fraction": round(float(mask.mean()), 4)}


# Rescale DICOM pixels, correct polarity and preserve storage precision.
def prepare_dicom(src: str, dst: str, size: int = DEFAULT_SIZE) -> dict:
    import pydicom
    ds = pydicom.dcmread(src)
    arr = ds.pixel_array.astype(np.float32)
    slope, intercept = float(getattr(ds, "RescaleSlope", 1) or 1), float(getattr(ds, "RescaleIntercept", 0) or 0)
    arr = arr * slope + intercept
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    if photometric == "MONOCHROME1":            # polarity: make higher values brighter
        arr = arr.max() - arr
    arr -= arr.min()
    bits = int(getattr(ds, "BitsStored", 16) or 16)
    deep = bits > 8
    square = _pad_square(arr, 0.0)
    small = _resize_float(square, size)
    if deep:
        out = Image.fromarray(np.clip(small, 0, 65535).astype(np.uint16))
    else:
        out = Image.fromarray(np.clip(small, 0, 255).astype(np.uint8), mode="L")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    out.save(dst)
    return {"orig_w": int(arr.shape[1]), "orig_h": int(arr.shape[0]), "bits_stored": bits,
            "photometric": photometric, "saved_bits": 16 if deep else 8}


PREPARERS = {"fundus": prepare_fundus, "dicom": prepare_dicom}
