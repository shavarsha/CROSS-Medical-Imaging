# CROSS: Concept–Residual Conflict Interventions

**Concept–Residual Conflict Interventions for Source-Only Generalization Assessment in Medical Imaging** — Varsha Sharma, Hideaki Hayashi, Hajime Nagahara (MIDL 2027 submission).

CROSS measures concept sensitivity and residual stability by constructing opposing-evidence interventions in frozen image embeddings. External data are used only to evaluate diagnostic AUROC, never to fit the source audit or select intervention samples.

## Setup

Use Python 3.12 (recommended for the original workflow). Install PyTorch and torchvision compatible with your CUDA version, then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

LEACE is pinned to 0.2.4, as in the paper. Save your own `python -m pip freeze` alongside the experimental outputs. The DCRM adapter uses the original model/loss code included under `concept-residual-models/`.

## Data and configuration

Download the public datasets from their respective maintainers and comply with their access/redistribution conditions. Edit `paths.yaml` (`data_root` and `output_root`) and, if necessary, the dataset folder names in the three YAML files. 

| Domain | Source (train / valid / test) | External datasets (images) |
|---|---|---|
| Dermoscopy | Derm7pt (413 / 203 / 395) | HAM10000 (10,015), PH2 (200), ISIC2019 without HAM overlaps (15,316) |
| Mammography | CBIS-DDSM (921 / 225 / 327) | CMMD (3,220) |
| Retinal imaging | DDR lesion subset (383 / 149 / 223) | APTOS (3,662), Messidor-2 (1,744) |

## 1. Prepare data and extract embeddings

Run commands from the repository root. Prepare DICOM and fundus images once, then build all manifests. 

```bash
python scripts/prepare_images.py --config configs/mammography.yaml
python scripts/prepare_images.py --config configs/retina.yaml

for domain in dermatology mammography retina; do
  python scripts/build_manifests.py --config configs/$domain.yaml
  python scripts/extract_embeddings.py --config configs/$domain.yaml --device cuda:0 --strict
 done
```

## 2. Run CROSS, baselines, and ablations (Tables 1–3)

```bash
for domain in dermatology mammography retina; do
  python scripts/proposed_method.py --config configs/$domain.yaml
  python scripts/topogeoscore_baseline.py --config configs/$domain.yaml
 done
```

## 3. Generate all main-paper tables

```bash
# Main paper: ID AUC marginal; other scores adjusted for ID AUC;
# Table 3 also controls for concept and residual variance ratios.
python scripts/print_paper_tables.py --show-ci

# Optional alternative correlation modes (not the submitted paper's protocol).
python scripts/print_paper_tables.py --metric raw_spearman --show-ci
python scripts/print_paper_tables.py --metric partial_pearson --show-ci
python scripts/print_paper_tables.py --metric raw_pearson --show-ci
```

## 4. Generate Figure 2

```bash
for domain in dermatology mammography retina; do
  python scripts/leace_decomposition.py --config configs/$domain.yaml --device cpu
  python scripts/compare_concept_decompositions.py --config configs/$domain.yaml --device auto
 done
python scripts/plot_decomposition_summary.py
```
