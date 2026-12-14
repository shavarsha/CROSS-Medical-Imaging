"""Registry of manifest builders. To add a dataset: write build_x(cfg, role) -> DataFrame
returning the standard manifest columns (see ccaudit.manifest), then register it here."""
from __future__ import annotations

import pandas as pd

from . import dermatology, mammography, retina

BUILDERS = {
    # dermatology
    "derm7pt": dermatology.build_derm7pt,
    "ham10000": dermatology.build_ham10000,
    "ph2": dermatology.build_ph2,
    "isic2019": dermatology.build_isic2019,
    # retina (colour fundus)
    "ddr": retina.build_ddr,
    "aptos": retina.build_aptos,
    "messidor2": retina.build_messidor2,
    # mammography
    "cbis_ddsm": mammography.build_cbis_ddsm,
    "cmmd": mammography.build_cmmd,
}


# Dispatch the requested dataset to its manifest builder.
def build(dataset_cfg: dict, role: str) -> pd.DataFrame:
    name = dataset_cfg.get("builder")
    if name not in BUILDERS:
        raise KeyError(f"Unknown builder '{name}'. Available: {sorted(BUILDERS)}")
    return BUILDERS[name](dataset_cfg, role)
