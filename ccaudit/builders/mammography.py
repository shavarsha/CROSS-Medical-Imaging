"""Mammography datasets (whole mammograms).

CBIS-DDSM (source). One row of the case-description CSVs = one lesion (abnormality) on one view.
  The unit is the whole mammogram (one DICOM series); lesions of the same view are combined.
  Label rule (per image):
    benign-without-callback (BWC) lesions are ignored for the label;
    y = 1 if any remaining lesion is MALIGNANT, y = 0 if all remaining lesions are BENIGN;
    images whose lesions are all BWC are removed.
  Concepts (multi-hot, per image): the union of descriptor tokens over the image's lesions of the
    types in `abnormality_types` (primary: mass). Compound values are split on "-" (e.g.
    "IRREGULAR-ARCHITECTURAL_DISTORTION" -> irregular, architectural_distortion). BWC lesions are
    visible lesions, so their descriptors are included unless `concepts_include_bwc: false`.
    Groups (`concept_groups`): mass_shape (c_shape_*), mass_margin (c_margin_*), calc_type
    (c_calctype_*), calc_distribution (c_calcdist_*), density (c_density_1..4; 0 = missing).
    Tokens seen in fewer than `min_concept_count` images are dropped.
  Split: official test = test; validation = `valid_fraction` of the official training patients
  (grouped by patient, stratified by the patient's label, fixed seed); the rest = train. Patients
  found in both official training and test are removed from training (the test set is untouched).
  The DICOM file of each image is found by the series ID inside the CSV path ("image file path").
CMMD (external). Labels per breast (ID1 + LeftRight); each breast has its images (CC and MLO).
  Breasts not in the clinical table have no label and are not used. `abnormality_types` keeps the
  breasts whose abnormality is in the list ("mass" also keeps "both").
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..prepare import image_path_for

GROUP_COLUMNS = {"mass_shape": ("mass shape", "shape"), "mass_margin": ("mass margins", "margin"),
                 "calc_type": ("calc type", "calctype"), "calc_distribution": ("calc distribution", "calcdist")}


# Index DICOM images and relevant metadata.
def _dicom_index(root: Path, cache: Path | None, fields: tuple[str, ...]) -> pd.DataFrame:
    """Header table of every DICOM under root (cached as CSV, rebuilt if the file count changes)."""
    files = []
    for d, _, names in os.walk(root):
        files += [str(Path(d) / n) for n in names if n.lower().endswith(".dcm")]
    if cache is not None and cache.is_file():
        idx = pd.read_csv(cache, dtype=str)
        if len(idx) == len(files):
            return idx
    import pydicom
    rows = []
    for k, f in enumerate(sorted(files)):
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
            rows.append({"path": f, **{x: str(getattr(ds, x, "")) for x in fields}})
        except Exception:  # noqa: BLE001
            rows.append({"path": f, **{x: "" for x in fields}})
        if (k + 1) % 2000 == 0:
            print(f"    indexed {k + 1}/{len(files)} DICOM headers")
    idx = pd.DataFrame(rows)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        idx.to_csv(cache, index=False)
    return idx


# Split compound mass descriptors into individual concepts.
def _tokens(value) -> list[str]:
    if pd.isna(value):
        return []
    out = []
    for t in str(value).split("-"):
        t = t.strip().lower().replace(" ", "_")
        if t and t not in {"n/a", "na", "nan", "none"}:
            out.append(t)
    return out


# Aggregate mass annotations by image and split source patients.
def build_cbis_ddsm(cfg: dict, role: str) -> pd.DataFrame:
    root = Path(cfg["root"]).expanduser()
    types = [t.lower() for t in cfg.get("abnormality_types", ["mass"])]
    groups = cfg.get("concept_groups", ["mass_shape", "mass_margin"])
    frames = []
    for f in sorted(root.glob("*case_description*.csv")):
        d = pd.read_csv(f)
        d.columns = [c.strip().replace("_", " ") for c in d.columns]
        d["official"] = "test" if "test" in f.name.lower() else "train"
        frames.append(d)
    les = pd.concat(frames, ignore_index=True)
    les = les[les["abnormality type"].str.lower().isin(types)].copy()
    les["pathology"] = les["pathology"].astype(str).str.strip().str.upper()
    parts = les["image file path"].astype(str).str.strip().str.split("/")
    les["case"] = parts.map(lambda p: p[0])
    les["series_uid"] = parts.map(lambda p: p[-2] if len(p) >= 3 else "")
    les["bwc"] = les["pathology"] == "BENIGN_WITHOUT_CALLBACK"

    rows = []
    for (case, uid), g in les.groupby(["case", "series_uid"], sort=True):
        rest = g[~g["bwc"]]
        if rest.empty:
            continue                                     # only BWC lesions: removed
        conc = g if cfg.get("concepts_include_bwc", True) else rest
        row = {"case": case, "series_uid": uid, "patient": str(g["patient id"].iloc[0]),
               "official": g["official"].iloc[0], "y": int((rest["pathology"] == "MALIGNANT").any()),
               "m_n_lesions": len(g), "m_n_bwc": int(g["bwc"].sum()),
               "m_pathologies": "+".join(sorted(set(g["pathology"]))),
               "m_assessment_max": pd.to_numeric(g["assessment"], errors="coerce").max(),
               "m_subtlety_min": pd.to_numeric(g["subtlety"], errors="coerce").min(),
               "m_density": pd.to_numeric(g["breast density"], errors="coerce").max(),
               "m_side": str(g["left or right breast"].iloc[0]), "m_view": str(g["image view"].iloc[0])}
        for grp in groups:
            if grp == "density":
                continue
            col, prefix = GROUP_COLUMNS[grp]
            for tok in {t for v in conc[col] for t in _tokens(v)}:
                row[f"c_{prefix}_{tok}"] = 1
        if "density" in groups and row["m_density"] in (1, 2, 3, 4):
            row[f"c_density_{int(row['m_density'])}"] = 1
        rows.append(row)
    t = pd.DataFrame(rows)
    cols = [c for c in t.columns if c.startswith("c_")]
    t[cols] = t[cols].fillna(0).astype(int)
    min_count = int(cfg.get("min_concept_count", 20))
    dropped = [c for c in cols if t[c].sum() < min_count]
    t = t.drop(columns=dropped)
    print(f"  CBIS-DDSM ({'+'.join(types)}): {len(les)} lesion rows -> {len(t)} images "
          f"({int(t.y.sum())} malignant); concepts kept {sorted(c for c in t.columns if c.startswith('c_'))}; "
          f"dropped (< {min_count} images): {dropped}")

    # official test untouched; validation from training patients (grouped, stratified by patient label)
    test_patients = set(t.loc[t.official == "test", "patient"])
    overlap = set(t.loc[t.official == "train", "patient"]) & test_patients
    if overlap:
        print(f"  {len(overlap)} patients appear in official training and test: removed from training")
        t = t[~((t.official == "train") & t.patient.isin(overlap))]
    train_p = t[t.official == "train"].groupby("patient")["y"].max()
    rng = np.random.default_rng(int(cfg.get("seed", 42)))
    valid = set()
    for label in (0, 1):
        members = np.array(sorted(train_p.index[train_p.values == label]))
        rng.shuffle(members)
        valid |= set(members[: int(round(len(members) * float(cfg.get("valid_fraction", 0.2))))])
    t["split"] = np.where(t.official == "test", "test", np.where(t.patient.isin(valid), "valid", "train"))

    idx = _dicom_index(root, Path(cfg["prepared_dir"]).expanduser() / "_dicom_index.csv" if cfg.get("prepared_dir") else None,
                       ("SeriesInstanceUID", "Rows", "Columns", "SeriesDescription"))
    idx["pixels"] = pd.to_numeric(idx["Rows"], errors="coerce") * pd.to_numeric(idx["Columns"], errors="coerce")
    best = idx.sort_values("pixels", ascending=False).drop_duplicates("SeriesInstanceUID")
    path_of = dict(zip(best["SeriesInstanceUID"], best["path"]))
    t["original"] = t["series_uid"].map(path_of)
    missing = int(t["original"].isna().sum())
    if missing:
        print(f"  WARNING: {missing} images have no DICOM file; removed")
        t = t[t["original"].notna()]
    sid = "cbis_" + t["case"]
    df = pd.DataFrame({"sample_id": sid.to_numpy(), "y": t["y"].to_numpy(), "split": t["split"].to_numpy(),
                       "group_id": t["patient"].to_numpy(),
                       "image_path": [image_path_for(cfg, s, o) for s, o in zip(sid, t["original"])],
                       "m_original_path": t["original"].to_numpy()})
    for c in t.columns:
        if c.startswith(("c_", "m_")):
            df[c] = t[c].to_numpy()
    print(f"  splits: {df.groupby('split')['y'].agg(['size', 'sum']).to_dict('index')}")
    return df


# Assign breast-level pathology to eligible CMMD views.
def build_cmmd(cfg: dict, role: str) -> pd.DataFrame:
    root = Path(cfg["root"]).expanduser()
    tab = pd.read_excel(root / cfg.get("clinical_xlsx", "CMMD_clinicaldata_revision.xlsx"))
    types = [t.lower() for t in cfg.get("abnormality_types", ["mass"])]
    ab = tab["abnormality"].astype(str).str.strip().str.lower()
    keep = ab.isin(types) | (ab == "both")
    tab = tab[keep].copy()
    tab["key"] = tab["ID1"].astype(str) + "|" + tab["LeftRight"].astype(str).str.strip()
    tab = tab.drop_duplicates("key")
    lab = dict(zip(tab["key"], (tab["classification"].astype(str).str.strip().str.lower() == "malignant").astype(int)))
    info = tab.set_index("key")
    idx = _dicom_index(root, Path(cfg["prepared_dir"]).expanduser() / "_dicom_index.csv" if cfg.get("prepared_dir") else None,
                       ("PatientID", "ImageLaterality", "SOPInstanceUID"))
    idx["key"] = idx["PatientID"].astype(str) + "|" + idx["ImageLaterality"].astype(str)
    idx = idx[idx["key"].isin(lab)].sort_values("path").reset_index(drop=True)
    sid = "cmmd_" + idx["PatientID"].astype(str) + "_" + idx["ImageLaterality"].astype(str) + "_" + \
        idx["path"].map(lambda p: Path(p).stem[:12])
    df = pd.DataFrame({
        "sample_id": sid, "y": idx["key"].map(lab).astype(int), "split": "external",
        "group_id": idx["PatientID"].astype(str),
        "image_path": [image_path_for(cfg, s, o) for s, o in zip(sid, idx["path"])],
        "m_abnormality": idx["key"].map(info["abnormality"]).astype(str).to_numpy(),
        "m_subtype": idx["key"].map(info["subtype"]).astype(str).to_numpy(),
        "m_original_path": idx["path"].to_numpy(),
    })
    print(f"  CMMD ({'/'.join(types)} + both): {df['y'].size} images, {int(df['y'].sum())} malignant, "
          f"{df['group_id'].nunique()} patients")
    return df
