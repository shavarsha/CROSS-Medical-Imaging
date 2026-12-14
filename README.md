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

Download the public datasets from their respective maintainers and comply with their access/redistribution conditions. Edit `paths.yaml` (`data_root` and `output_root`) and, if necessary, the dataset folder names in the three YAML files. The original layout and filenames are used by `ccaudit/builders/`; no image data, personal paths, weights, or cached embeddings are distributed here.

| Domain | Source (train / valid / test) | External datasets (images) |
|---|---|---|
| Dermoscopy | Derm7pt (413 / 203 / 395) | HAM10000 (10,015), PH2 (200), ISIC2019 without HAM overlaps (15,316) |
| Mammography | CBIS-DDSM (921 / 225 / 327) | CMMD (3,220) |
| Retinal imaging | DDR lesion subset (383 / 149 / 223) | APTOS (3,662), Messidor-2 (1,744) |

Dataset builders retain the paper's binary tasks, concept coding, patient-level CBIS validation split, DDR mask presence, and image preprocessing. For exact comparisons, use the original source/external manifest CSVs and cached embeddings if available. In particular, the CBIS concept column order can depend on the original Python hash order when rebuilding manifests. The original manifests preserve that order, patient split, and sample IDs. The ISIC builder expects the HAM-excluded dataset and metadata already prepared; it does not download or construct that subset from arbitrary ISIC archives. See `configs/` and the builders for exact expected input filenames.

All three YAMLs retain the same ordered list of 33 encoders, model weight identifiers, a canonical shorter-side size of 448, a batch size of 64, an AMP setting, and source splits. Original `cuda:1` is preserved in the YAMLs; override with `--device cuda:0` on a single-GPU system. The audit uses logistic regression C=0.01, ridge alpha=10, balanced diagnostic classifier and Platt calibration, and the original float32 round trip. Figure 2 probes use C=0.1; the DCRM and GAN training settings and validation checkpoint selection remain unchanged.

## 1. Prepare data and extract embeddings

Run commands from the repository root. Prepare DICOM and fundus images once, then build all manifests. Initial counts, prevalence, split, and concept statistics are printed.

```bash
python scripts/prepare_images.py --config configs/mammography.yaml
python scripts/prepare_images.py --config configs/retina.yaml

for domain in dermatology mammography retina; do
  python scripts/build_manifests.py --config configs/$domain.yaml
  python scripts/extract_embeddings.py --config configs/$domain.yaml --device cuda:0 --strict
 done
```

If the original manifests and embeddings are available, place them in the corresponding output directories instead of repeating the preparation/extraction. The expected layout under `output_root` is:

```text
<domain>/manifests/<dataset>.csv
<domain>/embeddings/<encoder>/<dataset>__clean.npz
```

Each NPZ contains `X` and `sample_id` arrays (and original cache metadata); the loader aligns by `sample_id`. For the full paper run, all source and external embeddings are required. Run `--help` on any executable script for available options.

## 2. Run CROSS, baselines, and ablations (Tables 1–3)

```bash
for domain in dermatology mammography retina; do
  python scripts/proposed_method.py --config configs/$domain.yaml
  python scripts/topogeoscore_baseline.py --config configs/$domain.yaml
 done
```

`proposed_method.py` computes CROSS, Concept AUC, Entropy, ECE, STAMP (probability/logit), Random, Random Conflict, Matching, unnormalized CROSS, magnitude/variance differences, component variance ratios, and external diagnostic AUROCs. All share one source-fitted decomposition and classifier. TopoGeoScore is evaluated separately using source validation data and the original optimization. Its numerical geometry intermediates are retained only as necessary to calculate the reported score.

The script prints dataset statistics, counts of eligible references, and final encoder summaries. `--source-only` omits all target loading and writes separate source-only results; `--encoders` supports small checks without overwriting the full paper scores. Neither option produces the complete paper tables. Full table generation requires all 33 encoders across all domains.

## 3. Generate all main-paper tables from one file

```bash
# Main paper: ID AUC marginal; other scores adjusted for ID AUC;
# Table 3 also controls for concept and residual variance ratios.
python scripts/print_paper_tables.py --show-ci --latex

# Optional alternative correlation modes (not the submitted paper's protocol).
python scripts/print_paper_tables.py --metric raw_spearman --show-ci
python scripts/print_paper_tables.py --metric partial_pearson --show-ci
python scripts/print_paper_tables.py --metric raw_pearson --show-ci
```

All modes retain direction alignment (Entropy, ECE, TopoGeoScore are multiplied by −1; other metrics are positive-aligned). `spearman` and `pearson` are aliases for their raw modes. Raw modes use no controls, including Table 3; partial modes use the paper's controls. The ID AUC reference is always marginal. Image-count-weighted OOD AUC is calculated before correlation; it is not the mean of correlation coefficients. No equal-weight or worst-case OOD metrics are produced.

For each cell, the script calculates nominal two-sided t-approximation p-values (df = n − 2 − the number of controls) and 95% percentile CIs from 2,000 joint encoder-level bootstrap draws (seed 0), with ranks and control regression recomputed per draw. Full precision values are always saved; `--show-ci` also prints the intervals. Output is separated by correlation mode in `paper_tables/`, including Table 1–3 CSVs, optional LaTeX, and `paper_statistics.csv`. 

## 4. Reproduce Figure 2

```bash
for domain in dermatology mammography retina; do
  python scripts/leace_decomposition.py --config configs/$domain.yaml --device cpu
  python scripts/compare_concept_decompositions.py --config configs/$domain.yaml --device auto
 done
python scripts/plot_decomposition_summary.py
```

The decomposition comparison fits DCRM (200 epochs maximum, patience 20, residual dimension 64), GAN (100 epochs maximum, patience 20, 64-dimensional concept/residual latents), and the official LEACE eraser, as in the paper. DCRM and GAN ridge-adjusted residuals use alpha=10. The probe evaluates exactly the eleven representations plotted in Figure 2 on the TEST source, using training-only scaling and logistic probes. The final script uses the paper's concept component `Hc` and mean concept AUROC ± sample SD across 33 encoders. It writes PDF, PNG, SVG, and a CSV with the numerical mean/SD to `paper_figures/`. The original dimensions, domain colors, marker types, and chance line are preserved. 



