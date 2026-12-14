#!/usr/bin/env python3
"""Run CROSS, conventional baselines and intervention ablations for Tables 1–3.

Usage: python scripts/proposed_method.py --config configs/dermatology.yaml
By default evaluate unchanged diagnostic classifiers on available external
embeddings too; --source-only omits external evaluation entirely.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ccaudit.config import load_config, domain_dir
from ccaudit.manifest import load_manifest, concept_columns, source_splits, summarize
from ccaudit.extract import embedding_path, load_embeddings
from ccaudit.decomposition import fit_decomposition, usable_concepts
from ccaudit.heads import CalibratedLogisticHead, component_logits, safe_auc
from ccaudit.interventions import select_intervention_pairs
from ccaudit.scores import intervention_scores, add_joint_scores
from ccaudit.baselines import baseline_scores, add_baseline_scores


# Fit the source decomposition and classifier and calculate the reported scores.
def run_one(X, y, C_all, names, sp, c, externals, ridge_alpha=10.0):
    """Same fit, precision, intervention selection and score as the original audit."""
    tr, va, te = (np.asarray(sp[k], dtype=int) for k in ('train', 'valid', 'test'))
    mask = np.zeros(len(y), dtype=bool)
    mask[tr] = True
    C = C_all[:, usable_concepts(C_all, names, tr)].astype(int)
    if C.shape[1] == 0:
        raise ValueError('No usable clinical concepts')
    model = fit_decomposition(X, C, mask, concept_C=c, ridge_alpha=ridge_alpha)
    T = model.transform(X)
    H, Hc, R, Z = T['H'], T['Hc'], T['R'], T['Z']
    full = CalibratedLogisticHead(c).fit(H[tr], y[tr], H[va], y[va])
    sH, sC, sR, _ = component_logits(full, H, Hc, R, tr)
    anchors, pairs = select_intervention_pairs(C, Z, R, sC, sR, tr, va, te)
    out = intervention_scores(C, Hc, R, sH, sC, sR, y, te, anchors, pairs, full)
    out.update(baseline_scores(C, Z, Hc, R, sH, sC, sR, y, tr, va, te, pairs, full))
    print(f"    TEST={len(te)}, reference samples={len(anchors)}, concept pairs={len(pairs['concept'][0])}, residual pairs={len(pairs['residual'][0])}")
    # External data are never used in fitting or intervention selection.
    for name, (Xe, ye) in externals.items():
        He = (Xe-model.H_mean)/model.H_scale
        out[f'ood_auc_{name}'] = safe_auc(ye, full.logit(He))
    return out


# Load cached embeddings aligned to manifest sample IDs.
def get_embeddings(cfg, encoder, dataset, ids):
    path = embedding_path(cfg, encoder, dataset, 'clean')
    if not path.is_file():
        return None
    # Preserve the float32 -> float64 conversion in the original audit loader.
    return load_embeddings(path, ids).astype(np.float64)


# Read command-line options, run the experiment and save the results.
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--config', required=True)
    p.add_argument('--encoders', nargs='+')
    p.add_argument('--source-only', action='store_true', help='Do not load any external data')
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    c = float(cfg['heads']['C'])
    concept_c = float(cfg['decomposition']['concept_C'])
    if c != concept_c:
        raise ValueError('The finalized audit uses the same C for concept probes and diagnostic classifier.')
    ridge_alpha = float(cfg['decomposition']['ridge_alpha'])
    out = domain_dir(cfg) / 'proposed_method'
    out.mkdir(parents=True, exist_ok=True)
    src = load_manifest(cfg, cfg['source'])
    print(summarize(src, cfg['source']))
    names = concept_columns(src)
    C_all, y = src[names].to_numpy(int), src['y'].to_numpy(int)
    ext_frames = {}
    if not args.source_only:
        for n in cfg['external']:
            path = domain_dir(cfg) / 'manifests' / f'{n}.csv'
            if path.is_file():
                ext_frames[n] = load_manifest(cfg, n)
                print(summarize(ext_frames[n], n))
            else:
                raise FileNotFoundError(f'Missing external manifest {path}')
        if not ext_frames:
            raise SystemExit('No external manifests available. Use --source-only to compute source scores alone.')
    n_rep = 1 if cfg['split']['mode'] == 'official' else int(cfg['split'].get('replicates', 1))
    rows = []
    encoders = args.encoders or cfg['encoders']
    if len(set(encoders)) != len(encoders) or not set(encoders) <= set(cfg['encoders']):
        raise ValueError('Choose unique configured encoders')
    if args.encoders or args.source_only:
        out = out / ('source_only' if args.source_only else 'subset')
        out.mkdir(parents=True, exist_ok=True)
    for enc in encoders:
        X = get_embeddings(cfg, enc, cfg['source'], src['sample_id'])
        if X is None:
            raise FileNotFoundError(f'[{enc}] no source embeddings')
        externals = {}
        for n, f in ext_frames.items():
            Xe = get_embeddings(cfg, enc, n, f['sample_id'])
            if Xe is not None:
                externals[n] = (Xe, f['y'].to_numpy(int))
            else:
                raise FileNotFoundError(f'[{enc}] missing {n} embeddings')
        for rep in range(n_rep):
            sp = source_splits(cfg, src, rep)
            r = run_one(X, y, C_all, names, sp, c, externals, ridge_alpha)
            rows.append({'encoder': enc, 'split': rep, **r})
        print(f'[{enc}] done')
    if not rows:
        raise SystemExit('No encoder could be processed.')
    per = pd.DataFrame(rows)
    df = per.drop(columns='split').groupby('encoder', sort=False).mean(numeric_only=True).reset_index()
    # Preserve the original order: average component responses across splits,
    # then form the joint score. Per-split joint scores are diagnostics only.
    add_baseline_scores(add_joint_scores(per)).to_csv(out/'proposed_per_split.csv', index=False)
    df = add_baseline_scores(add_joint_scores(df))
    df.to_csv(out/'proposed_metrics.csv', index=False)
    print(df[['encoder', 'id_auc', 'concept_sensitivity', 'residual_stability', 'joint_proposed', 'joint_dcrm_style', 'joint_dcrm_opposite', 'joint_nearest']].round(6).to_string(index=False))
    print(f'[done] {out}')


if __name__ == '__main__':
    main()
