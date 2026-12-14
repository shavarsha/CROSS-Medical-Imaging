"""Dermatology manifest builders.

Original dataset folder layouts are used. Every path can be changed
in configs/dermatology.yaml without touching this file.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# 7-point checklist criteria (Argenziano et al.), binarised as in the Derm7pt paper.
SEVEN_POINT = {
    "c_atypical_pigment_network": ("pigment_network", {"atypical"}),
    "c_blue_whitish_veil": ("blue_whitish_veil", {"present"}),
    "c_atypical_vascular_pattern": ("vascular_structures", {"dotted", "linear irregular"}),
    "c_irregular_pigmentation": ("pigmentation", {"diffuse irregular", "localized irregular"}),
    "c_irregular_streaks": ("streaks", {"irregular"}),
    "c_irregular_dots_globules": ("dots_and_globules", {"irregular"}),
    "c_regression_structures": ("regression_structures", {"blue areas", "white areas", "combinations"}),
}
KNOWN_VALUES = {
    "pigment_network": {"absent", "typical", "atypical"},
    "blue_whitish_veil": {"absent", "present"},
    "vascular_structures": {"absent", "arborizing", "comma", "hairpin", "within regression",
                            "wreath", "dotted", "linear irregular"},
    "pigmentation": {"absent", "diffuse regular", "localized regular",
                     "diffuse irregular", "localized irregular"},
    "streaks": {"absent", "regular", "irregular"},
    "dots_and_globules": {"absent", "regular", "irregular"},
    "regression_structures": {"absent", "blue areas", "white areas", "combinations"},
}


# Build the official Derm7pt splits and seven binary concept annotations.
def build_derm7pt(cfg: dict, role: str) -> pd.DataFrame:
    root = Path(cfg["root"]).expanduser()
    meta = pd.read_csv(root / cfg.get("meta_csv", "meta/meta.csv"))
    image_col = cfg.get("image_column", "derm")  # 'derm' = dermoscopic image, 'clinic' = clinical photo
    images = root / cfg.get("images_dir", "images")

    for column, allowed in KNOWN_VALUES.items():
        values = set(meta[column].astype(str).str.strip().str.lower())
        unexpected = values - allowed
        if unexpected:
            raise ValueError(f"Derm7pt column '{column}' has unexpected values {sorted(unexpected)}; "
                             "update KNOWN_VALUES/SEVEN_POINT in builders/dermatology.py")

    df = pd.DataFrame({
        "sample_id": "derm7pt_" + meta["case_num"].astype(str),
        "image_path": [str(images / p) for p in meta[image_col].astype(str)],
        "y": meta["diagnosis"].astype(str).str.lower().str.contains("melanoma").astype(int),
        "group_id": meta["case_num"].astype(str),
        "m_diagnosis": meta["diagnosis"].astype(str),
    })
    for name, (column, positive) in SEVEN_POINT.items():
        df[name] = meta[column].astype(str).str.strip().str.lower().isin(positive).astype(int)

    split = np.array(["unassigned"] * len(df), dtype=object)
    for name in ("train", "valid", "test"):
        idx = pd.read_csv(root / cfg.get(f"{name}_indexes", f"meta/{name}_indexes.csv"))["indexes"].to_numpy()
        if idx.min() < 0 or idx.max() >= len(df):
            raise ValueError(f"Derm7pt {name} indexes fall outside meta.csv rows")
        if np.any(split[idx] != "unassigned"):
            raise ValueError("Derm7pt split index files overlap")
        split[idx] = name
    if np.any(split == "unassigned"):
        raise ValueError(f"{int(np.sum(split == 'unassigned'))} Derm7pt rows are in no split file")
    df["split"] = split
    return df


# Build the HAM10000 melanoma evaluation manifest.
def build_ham10000(cfg: dict, role: str) -> pd.DataFrame:
    root = Path(cfg["root"]).expanduser()
    meta = pd.read_csv(root / cfg.get("metadata_csv", "HAM10000_metadata.csv"))
    images = root / cfg.get("images_dir", "images")
    return pd.DataFrame({
        "sample_id": meta["image_id"].astype(str),
        "image_path": [str(images / f"{i}.jpg") for i in meta["image_id"].astype(str)],
        "y": (meta["dx"].astype(str).str.lower() == "mel").astype(int),
        "split": "external",
        "group_id": meta["lesion_id"].astype(str),
        "m_dx": meta["dx"].astype(str),
        "m_localization": meta.get("localization", pd.Series(["unknown"] * len(meta))).astype(str),
    })


# Find the PH2 image matching the annotation ID.
def _find_ph2_image(images: Path, name: str) -> str:
    standard = images / name / f"{name}_Dermoscopic_Image" / f"{name}.bmp"
    if standard.is_file():
        return str(standard)
    hits = sorted(p for p in (images / name).rglob(f"{name}.*")
                  if p.suffix.lower() in {".bmp", ".png", ".jpg", ".jpeg"})
    return str(hits[0]) if hits else str(standard)  # missing files are reported by validation


# Build the PH2 melanoma evaluation manifest.
def build_ph2(cfg: dict, role: str) -> pd.DataFrame:
    root = Path(cfg["root"]).expanduser()
    labels = pd.read_csv(root / cfg.get("labels_csv", "PH2_labels.csv"))
    images = root / cfg.get("images_dir", "PH2 Dataset images")
    melanoma_values = {int(v) for v in cfg.get("melanoma_values", [2])}
    counts = labels["Diagnosis"].value_counts().to_dict()
    y = labels["Diagnosis"].astype(int).isin(melanoma_values).astype(int)
    if int(y.sum()) != 40:
        print(f"  WARNING: PH2 should have 40 melanomas, found {int(y.sum())}. Diagnosis counts: {counts}. "
              "Check 'melanoma_values' in the config.")
    names = labels["Name"].astype(str).str.strip()
    return pd.DataFrame({
        "sample_id": names,
        "image_path": [_find_ph2_image(images, n) for n in names],
        "y": y,
        "split": "external",
        "group_id": names,
        "m_diagnosis_code": labels["Diagnosis"].astype(str),
    })


# Normalize the ISIC image identifier.
def _isic_key(name: str) -> str:
    return str(name).replace("_downsampled", "").strip()


# Build the ISIC2019 melanoma evaluation manifest.
def build_isic2019(cfg: dict, role: str) -> pd.DataFrame:
    """ISIC 2019 training images that are NOT in HAM10000 (the ham_removed_isic19 folder)."""
    root = Path(cfg["root"]).expanduser()
    meta = pd.read_csv(root / cfg.get("metadata_csv", "ISIC2019_OOD_metadata_with_labels.csv"))
    truth = pd.read_csv(root / cfg.get("groundtruth_csv", "ISIC_2019_Training_GroundTruth.csv"))
    images = root / cfg.get("images_dir", "images")
    truth["key"] = truth["image"].map(_isic_key)
    mel = dict(zip(truth["key"], truth["MEL"].astype(float)))
    keys = meta["image_id"].map(_isic_key)
    missing = [k for k in keys if k not in mel]
    if missing:
        raise ValueError(f"ISIC2019: {len(missing)} images have no ground truth row, e.g. {missing[:5]}")

    paths = []
    for raw, key in zip(meta["image_id"].astype(str), keys):
        candidates = [images / f"{raw}.jpg", images / f"{key}_downsampled.jpg", images / f"{key}.jpg"]
        found = next((p for p in candidates if p.is_file()), candidates[0])
        paths.append(str(found))
    lesion = meta.get("lesion_id", pd.Series([np.nan] * len(meta)))
    group = [str(l) if isinstance(l, str) and l else k for l, k in zip(lesion, keys)]
    return pd.DataFrame({
        "sample_id": keys,
        "image_path": paths,
        "y": [int(mel[k] > 0.5) for k in keys],
        "split": "external",
        "group_id": group,
    })
