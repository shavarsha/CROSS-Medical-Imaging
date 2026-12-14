"""Load shared filesystem paths and domain-specific configuration."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "output_root": "outputs",
    "canonical_size": 448,
    "color": True,
    "split": {"mode": "official", "replicates": 1},
    "drop_external_overlaps": True,
    "extraction": {"batch_size": 64, "num_workers": 8, "device": "cuda:0", "amp": True},
    # Fixed values from conflict_normalized_selection.py, not the old audit grids.
    "decomposition": {"concept_C": 0.01, "ridge_alpha": 10.0},
    "heads": {"C": 0.01},
    "stats": {"bootstrap": 2000, "seed": 0},
}


# Merge nested configuration dictionaries.
def _merge(base: dict, override: dict) -> dict:
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _merge(base[key], value)
        else:
            base[key] = value
    return base


# Read the domain configuration and resolve shared dataset paths.
def load_config(path: str | Path) -> dict:
    path = Path(path).expanduser().resolve()
    user = yaml.safe_load(path.read_text()) or {}
    project_root = path.parent.parent
    paths_file = project_root / "paths.yaml"
    shared = (yaml.safe_load(paths_file.read_text()) or {}) if paths_file.is_file() else {}
    cfg = _merge(_merge(copy.deepcopy(DEFAULTS), shared), user)
    for key in ("domain", "source", "datasets", "encoders"):
        if key not in cfg:
            raise ValueError(f"{path}: missing required key '{key}'")
    if cfg["source"] not in cfg["datasets"]:
        raise ValueError(f"{path}: source '{cfg['source']}' is not listed under datasets")
    if not cfg.get("external"):
        cfg["external"] = [d for d in cfg["datasets"] if d != cfg["source"]]
    unknown = set(cfg["external"]) - set(cfg["datasets"])
    if unknown:
        raise ValueError(f"{path}: external datasets not under datasets: {sorted(unknown)}")
    if cfg["split"]["mode"] != "official":
        raise ValueError("split.mode must be 'official' for the paper")
    cfg["_config_path"] = str(path)
    # Resolve dataset paths once; absolute dataset paths remain valid overrides.
    if "data_root" in cfg:
        root = Path(cfg["data_root"]).expanduser()
        if not root.is_absolute():
            root = project_root / root
        for dataset in cfg["datasets"].values():
            for key in ("root", "prepared_dir"):
                if key in dataset and dataset[key] is not None:
                    value = Path(dataset[key]).expanduser()
                    dataset[key] = str(value if value.is_absolute() else root / value)
        cfg["data_root"] = str(root)
    out = Path(cfg["output_root"]).expanduser()
    cfg["_domain_dir"] = str((out if out.is_absolute() else project_root / out) / cfg["domain"])
    return cfg


# Return the output directory for the selected domain.
def domain_dir(cfg: dict) -> Path:
    return Path(cfg["_domain_dir"])
