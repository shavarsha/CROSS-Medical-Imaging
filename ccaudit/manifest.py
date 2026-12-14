"""The standard manifest: one row per image, the same for every domain.

Required columns
    sample_id   unique string
    image_path  absolute path to the image file
    y           binary label (1 = positive class)
    split       train / valid / test (official source split), source (split assigned
                later at random), or external
    group_id    patient / lesion / case id; images of one group never cross splits
Optional columns
    c_*         binary clinical concepts (required for the source dataset)
    m_*         metadata (device, site, artifact flags, ...)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import domain_dir

REQUIRED = ("sample_id", "image_path", "y", "split", "group_id")
VALID_SPLITS = {"train", "valid", "test", "source", "external"}


# Return binary concept annotation columns.
def concept_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("c_")]


# Return dataset metadata columns.
def meta_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("m_")]


# Check sample IDs, labels, concepts, splits and image paths.
def validate_manifest(df: pd.DataFrame, name: str, role: str, check_files: bool = True) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: manifest is missing columns {missing}")
    df = df.copy().reset_index(drop=True)
    df["sample_id"] = df["sample_id"].astype(str)
    dup = df["sample_id"][df["sample_id"].duplicated()].unique()
    if len(dup):
        raise ValueError(f"{name}: duplicated sample_id values, e.g. {list(dup[:5])}")
    df["group_id"] = df["group_id"].astype(str)
    df["image_path"] = df["image_path"].astype(str)
    y = pd.to_numeric(df["y"], errors="coerce")
    if y.isna().any() or not y.isin([0, 1]).all():
        raise ValueError(f"{name}: y must be 0/1 for every row")
    df["y"] = y.astype(int)
    if df["y"].nunique() < 2:
        raise ValueError(f"{name}: both classes are needed")
    df["split"] = df["split"].astype(str)
    bad = set(df["split"]) - VALID_SPLITS
    if bad:
        raise ValueError(f"{name}: unknown split values {sorted(bad)}")
    if role == "external" and set(df["split"]) != {"external"}:
        raise ValueError(f"{name}: external datasets must have split == 'external'")
    if role == "source" and "external" in set(df["split"]):
        raise ValueError(f"{name}: the source dataset cannot contain split == 'external'")
    concepts = concept_columns(df)
    if role == "source" and not concepts:
        raise ValueError(f"{name}: the source dataset needs binary c_* concept columns")
    for c in concepts:
        v = pd.to_numeric(df[c], errors="coerce")
        if v.isna().any() or not v.isin([0, 1]).all():
            raise ValueError(f"{name}: concept column {c} must be 0/1")
        df[c] = v.astype(int)
    if check_files:
        exists = df["image_path"].map(lambda p: Path(p).is_file())
        if not exists.all():
            examples = df.loc[~exists, "image_path"].head(5).tolist()
            raise FileNotFoundError(f"{name}: {int((~exists).sum())} image files not found, e.g. {examples}")
    return df


# Locate a dataset manifest under the domain output directory.
def manifest_path(cfg: dict, name: str) -> Path:
    return domain_dir(cfg) / "manifests" / f"{name}.csv"


# Save the manifest CSV atomically.
def save_manifest(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


# Read and validate a saved manifest.
def load_manifest(cfg: dict, name: str) -> pd.DataFrame:
    path = manifest_path(cfg, name)
    if not path.is_file():
        raise FileNotFoundError(f"Missing manifest {path}. Run scripts/build_manifests.py first.")
    role = "source" if name == cfg["source"] else "external"
    return validate_manifest(pd.read_csv(path, dtype={"sample_id": str, "group_id": str}),
                             name, role, check_files=False)


# Print image counts, label prevalence, split sizes and concept prevalence.
def summarize(df: pd.DataFrame, name: str) -> str:
    lines = [f"{name}: n={len(df)}, positives={int(df.y.sum())} ({df.y.mean():.1%}), "
             f"groups={df.group_id.nunique()}, splits={df.split.value_counts().to_dict()}"]
    concepts = concept_columns(df)
    if concepts:
        prev = ", ".join(f"{c[2:]}={df[c].mean():.2f}" for c in concepts)
        lines.append(f"  concept prevalence: {prev}")
    metas = meta_columns(df)
    if metas:
        lines.append(f"  metadata columns: {metas}")
    return "\n".join(lines)


# Return the fixed training, validation and test indices.
def source_splits(cfg: dict, df: pd.DataFrame, replicate: int) -> dict[str, np.ndarray]:
    """Indices of train/valid/test rows of the source manifest for one replicate."""
    if cfg['split']['mode'] != 'official' or replicate != 0:
        raise ValueError('The paper uses one fixed source split per domain')
    out = {s: np.flatnonzero(df['split'].to_numpy() == s) for s in ('train','valid','test')}
    empty = [s for s,v in out.items() if len(v)==0]
    if empty:
        raise ValueError(f'Missing official source splits: {empty}')
    for s, idx in out.items():
        if len(np.unique(df["y"].to_numpy()[idx])) < 2:
            raise ValueError(f"Replicate {replicate}: the {s} split has only one class")
    return out
