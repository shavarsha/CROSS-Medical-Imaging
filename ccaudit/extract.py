"""Clean frozen-encoder embeddings (one NPZ per encoder and dataset)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import domain_dir
from .perturb import prepare_image


# Read images in manifest order for feature extraction.
class ImageSet:
    """Map-style dataset; works with torch DataLoader without importing torch here."""

    # Initialize the model or dataset and its required parameters.
    def __init__(self, paths, ids, color, canonical, family=None, value=None, preprocess=None):
        self.paths, self.ids = list(paths), list(ids)
        self.color, self.canonical = color, canonical
        if family is not None or value is not None:
            raise ValueError("Only clean images are supported.")
        self.preprocess = preprocess

    # Return the number of dataset samples.
    def __len__(self):
        return len(self.paths)

    # Read one aligned image or training example.
    def __getitem__(self, i):
        img = prepare_image(self.paths[i], self.ids[i], self.color, self.canonical)
        return (self.preprocess(img) if self.preprocess is not None else img), i


# Return the clean embedding cache path.
def embedding_path(cfg: dict, encoder: str, dataset: str, condition: str) -> Path:
    if condition != "clean":
        raise ValueError("Only clean embeddings are supported.")
    return domain_dir(cfg) / "embeddings" / encoder / f"{dataset}__clean.npz"


# Extract one frozen feature vector per manifest image.
def extract(enc, df: pd.DataFrame, cfg: dict, condition: str = "clean",
            batch_size: int = 64, num_workers: int = 8) -> np.ndarray:
    if condition != "clean":
        raise ValueError("Only clean embeddings are supported.")
    paths, ids = df["image_path"].tolist(), df["sample_id"].tolist()
    color, canonical = bool(cfg["color"]), int(cfg["canonical_size"])
    if enc.kind == "numpy":
        ds = ImageSet(paths, ids, color, canonical, preprocess=None)
        blocks = [enc.encode_pils([ds[i][0] for i in range(s, min(s + batch_size, len(ds)))])
                  for s in range(0, len(ds), batch_size)]
        X = np.concatenate(blocks)
    else:
        from torch.utils.data import DataLoader
        ds = ImageSet(paths, ids, color, canonical, preprocess=enc.preprocess)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=enc.device.type == "cuda")
        blocks, order = [], []
        for x, idx in loader:
            blocks.append(enc.encode_tensors(x))
            order.append(np.asarray(idx))
        X = np.concatenate(blocks)
        order = np.concatenate(order)
        if not np.array_equal(order, np.arange(len(ds))):
            X = X[np.argsort(order)]
    if X.shape[0] != len(df) or not np.isfinite(X).all():
        raise RuntimeError(f"Bad embeddings for condition {condition}: shape {X.shape}")
    return X.astype(np.float32)


# Save features with their sample IDs and weight identifiers.
def save_embeddings(path: Path, X: np.ndarray, sample_ids, encoder: str, weights_id: str, condition: str,
                    value: float | None = None) -> None:
    if condition != "clean" or value is not None:
        raise ValueError("Only clean embeddings are supported.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, X=X.astype(np.float32), sample_id=np.asarray(sample_ids, dtype=str),
                        encoder=np.array(encoder), weights_id=np.array(weights_id), condition=np.array(condition),
                        value=np.array(np.nan if value is None else float(value)))
    tmp.replace(path)


# Load cached features and align them to requested sample IDs.
def load_embeddings(path: Path, expected_ids=None) -> np.ndarray:
    with np.load(path, allow_pickle=False) as f:
        X, ids = f["X"], f["sample_id"].astype(str)
    if expected_ids is not None:
        expected = np.asarray(expected_ids, dtype=str)
        if not np.array_equal(ids, expected):
            pos = {s: k for k, s in enumerate(ids)}
            missing = [s for s in expected if s not in pos]
            if missing:
                raise ValueError(f"{path}: {len(missing)} manifest samples are missing; re-extract with --force")
            X = X[[pos[s] for s in expected]]
    return X.astype(np.float32)


# Check that the embedding cache corresponds to the requested input.
def cache_is_valid(path: Path, expected_ids, value: float | None = None) -> bool:
    """Check that the cached file contains every manifest sample."""
    if value is not None:
        raise ValueError("Only clean embeddings are supported.")
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as f:
            return set(f["sample_id"].astype(str)) >= set(map(str, expected_ids))
    except Exception:
        return False
