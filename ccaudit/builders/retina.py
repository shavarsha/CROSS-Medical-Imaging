"""Retina (colour fundus) datasets.

Task: positive = DR grades listed in positive_grades (default 2, 3, 4); negative = negative_grades
(default 0, 1). Ungradable images (DDR grade 5, Messidor-2 gradable = 0 or missing grade) are dropped.

DDR (source): only the lesion-annotated subset (lesion_segmentation/{train,valid,test}) has concepts.
  Concepts (binary): lesion type present in the segmentation mask (any lesion pixel), for the lesion
  types in `lesions` (default ma, he, ex, se). The XML boxes are used only as a cross-check and as
  burden metadata. Secondary (metadata, not concepts): m_area_<type> = share of image pixels that are
  lesion in the mask; m_boxes_<type> = number of XML boxes.
  Official split = the folder (train / valid / test). No patient IDs: each image is its own group.
APTOS 2019 (external): train.csv (the Kaggle test set has no labels).
Messidor-2 (external): messidor_data.csv; the left/right pairs of messidor-2.csv give the group.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..prepare import image_path_for

DEFAULT_LESIONS = ["ma", "he", "ex", "se"]


# Map valid DR grades to binary labels.
def _label(grades: pd.Series, cfg: dict) -> pd.Series:
    pos = set(cfg.get("positive_grades", [2, 3, 4]))
    neg = set(cfg.get("negative_grades", [0, 1]))
    keep = grades.isin(pos | neg)
    return keep, grades.isin(pos).astype(int)


# Read DDR diagnostic grades.
def _ddr_grades(root: Path) -> dict[str, int]:
    grades = {}
    for split in ("train", "valid", "test"):
        f = root / "DR_grading" / f"{split}.txt"
        for line in open(f):
            parts = line.split()
            if len(parts) >= 2:
                grades[parts[0]] = int(parts[1])
    return grades


# Locate lesion segmentation mask directories.
def _mask_dirs(root: Path, split: str, lesions: list[str]) -> dict[str, Path]:
    """Find the mask folder of each lesion type for one split, whatever the parent folder is called
    (e.g. 'label' or 'segmentation label'). Stops with an error if a lesion type has no folder."""
    base = root / "lesion_segmentation" / split
    found = {}
    for les in lesions:
        hits = [d for d in base.glob(f"*/{les.upper()}") if d.is_dir() and d.parent.name.lower() != "image"]
        if len(hits) != 1:
            subs = sorted(str(d.relative_to(base)) for d in base.iterdir() if d.is_dir())
            raise FileNotFoundError(f"DDR {split}: expected one mask folder for {les.upper()}, found {len(hits)} "
                                    f"(sub-folders of {base}: {subs})")
        found[les] = hits[0]
    return found


# Count positive pixels in a lesion mask.
def _mask_area(folder: Path, stem: str) -> float:
    files = [f for f in folder.glob(f"{stem}.*") if f.suffix.lower() in {".tif", ".tiff", ".png", ".bmp", ".jpg"}]
    if not files:
        return np.nan
    arr = np.asarray(Image.open(files[0]))
    if arr.ndim == 3:
        arr = arr.max(axis=2)
    return float((arr > 0).mean())


# Build the lesion-annotated DDR manifest and mask-based concepts.
def build_ddr(cfg: dict, role: str) -> pd.DataFrame:
    root = Path(cfg["root"]).expanduser()
    lesions = [x.lower() for x in cfg.get("lesions", DEFAULT_LESIONS)]
    grades = _ddr_grades(root)
    rows = []
    for split in ("train", "valid", "test"):
        masks = _mask_dirs(root, split, lesions)
        print(f"  {split}: masks in " + ", ".join(f"{les}={masks[les].relative_to(root)}" for les in lesions))
        for img in sorted((root / "lesion_segmentation" / split / "image").glob("*.jpg")):
            row = {"stem": img.stem, "file": img.name, "original": str(img), "split": split,
                   "grade": grades.get(img.name, np.nan)}
            xml = root / "lesion_detection" / split / f"{img.stem}.xml"
            names = []
            if xml.is_file():
                names = [(o.findtext("name") or "").strip().lower() for o in ET.parse(xml).getroot().iter("object")]
            for les in lesions:
                area = _mask_area(masks[les], img.stem)
                row[f"c_{les}"] = int(area > 0) if np.isfinite(area) else -1     # -1 = mask file missing
                row[f"m_area_{les}"] = area
                row[f"m_boxes_{les}"] = names.count(les)
            rows.append(row)
    t = pd.DataFrame(rows)
    missing = {les: int((t[f"c_{les}"] < 0).sum()) for les in lesions}
    if any(missing.values()):
        raise FileNotFoundError(f"DDR: mask files missing for some images {missing}; no concept is filled in silently")
    n_all = len(t)
    t = t[t["grade"].notna()].copy()
    t["grade"] = t["grade"].astype(int)
    keep, y = _label(t["grade"], cfg)
    t, y = t[keep].copy(), y[keep]
    print(f"  DDR lesion subset: {n_all} images, {n_all - len(t)} dropped (no grade or grade not used)")
    for les in lesions:
        agree = (t[f"c_{les}"] == (t[f"m_boxes_{les}"] > 0).astype(int)).mean()
        print(f"  {les}: mask-based presence agrees with XML boxes in {agree:.1%} of images")
    df = pd.DataFrame({
        "sample_id": "ddr_" + t["stem"],
        "y": y.to_numpy(),
        "split": t["split"].to_numpy(),
        "m_grade": t["grade"].to_numpy(),
        "m_concepts_assumed": 0,
        "m_original_path": t["original"].to_numpy(),
    })
    for les in lesions:
        for col in (f"c_{les}", f"m_area_{les}", f"m_boxes_{les}"):
            df[col] = t[col].to_numpy()

    df["group_id"] = df["sample_id"]                     # no patient IDs in DDR
    df["image_path"] = [image_path_for(cfg, s, o) for s, o in zip(df["sample_id"], df["m_original_path"])]
    print("  concept presence by class (y=0 / y=1) and split:")
    for les in lesions:
        parts = []
        for split in ("train", "valid", "test"):
            s = df[df["split"] == split]
            parts.append(f"{split} {int(s.loc[s.y == 0, f'c_{les}'].sum())}/{int((s.y == 0).sum())} | "
                         f"{int(s.loc[s.y == 1, f'c_{les}'].sum())}/{int((s.y == 1).sum())}")
        print(f"    {les}: " + "; ".join(parts))
    return df


# Map APTOS diagnostic grades to binary referable DR.
def build_aptos(cfg: dict, role: str) -> pd.DataFrame:
    root = Path(cfg["root"]).expanduser()
    t = pd.read_csv(root / cfg.get("labels_csv", "train.csv"))
    keep, y = _label(t["diagnosis"].astype(int), cfg)
    t, y = t[keep].reset_index(drop=True), y[keep].to_numpy()
    sid = "aptos_" + t["id_code"].astype(str)
    original = [str(root / cfg.get("images_dir", "train_images") / f"{i}.png") for i in t["id_code"].astype(str)]
    return pd.DataFrame({
        "sample_id": sid, "y": y, "split": "external", "group_id": sid,
        "image_path": [image_path_for(cfg, s, o) for s, o in zip(sid, original)],
        "m_grade": t["diagnosis"].astype(int).to_numpy(), "m_original_path": original,
    })


# Build the graded Messidor-2 evaluation manifest.
def build_messidor2(cfg: dict, role: str) -> pd.DataFrame:
    root = Path(cfg["root"]).expanduser()
    t = pd.read_csv(root / cfg.get("labels_csv", "messidor_data.csv"))
    t = t[(t["adjudicated_gradable"] == 1) & t["adjudicated_dr_grade"].notna()].copy()
    t["grade"] = t["adjudicated_dr_grade"].astype(int)
    keep, y = _label(t["grade"], cfg)
    t, y = t[keep].reset_index(drop=True), y[keep].to_numpy()
    pairs = pd.read_csv(root / cfg.get("pairs_csv", "messidor-2.csv"), sep=None, engine="python")   # separator guessed
    pairs.columns = [str(c).strip().lower() for c in pairs.columns]
    if not {"left", "right"} <= set(pairs.columns):
        raise ValueError(f"Messidor-2 pairs file: expected columns left and right, found {list(pairs.columns)}")
    group = {}
    for k, (a, b) in enumerate(zip(pairs["left"].astype(str).str.strip(), pairs["right"].astype(str).str.strip())):
        group[a] = group[b] = f"messidor2_pair_{k}"
    stems = t["image_id"].astype(str).map(lambda s: Path(s).stem)
    sid = "messidor2_" + stems
    original = [str(root / cfg.get("images_dir", "IMAGES") / f) for f in t["image_id"].astype(str)]
    return pd.DataFrame({
        "sample_id": sid, "y": y, "split": "external",
        "group_id": [group.get(f, s) for f, s in zip(t["image_id"].astype(str), sid)],
        "image_path": [image_path_for(cfg, s, o) for s, o in zip(sid, original)],
        "m_grade": t["grade"].to_numpy(), "m_dme": t["adjudicated_dme"].to_numpy(), "m_original_path": original,
    })
