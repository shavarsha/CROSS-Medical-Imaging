#!/usr/bin/env python3
"""Source-only LEACE decomposition for MIDL2027 (separate from proposed method).
Place in scripts/leace_decomposition.py and run from the repository root.
Uses the official concept-erasure package (Belrose et al., NeurIPS 2023).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import torch
from concept_erasure import LeaceEraser

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ccaudit.config import load_config, domain_dir
from ccaudit.manifest import load_manifest, concept_columns, source_splits
from ccaudit.extract import embedding_path, load_embeddings
from ccaudit.decomposition import usable_concepts


# Store the train-fitted LEACE parameters.
@dataclass
class LEACEDecomposition:
    H_mean: np.ndarray
    H_scale: np.ndarray
    concept_w: np.ndarray
    concept_intercept: np.ndarray
    eraser: LeaceEraser

    # Apply the fitted decomposition to embeddings without refitting.
    @torch.no_grad()
    def transform(self, X):
        H = (np.asarray(X, dtype=np.float64) - self.H_mean) / self.H_scale
        # Same concept probes as the proposed method; not inputs to LEACE.
        Z = H @ self.concept_w.T + self.concept_intercept
        R = self.eraser(torch.from_numpy(H).to(self.eraser.proj_left.device)).cpu().numpy()
        Hc = H - R
        # Same precision convention as ccaudit/decomposition.py.
        T = {k: v.astype(np.float32) for k, v in {'H': H, 'Hc': Hc, 'R': R, 'Z': Z}.items()}
        if not all(np.isfinite(v).all() for v in T.values()):
            raise ValueError('Non-finite decomposition output')
        rel = np.linalg.norm(T['H'] - (T['Hc'] + T['R'])) / max(float(np.linalg.norm(T['H'])), 1e-12)
        if rel > 2e-6:
            raise RuntimeError(f'Reconstruction error: {rel:.3g}')
        return {k: v.astype(np.float64) for k, v in T.items()}


# Fit the official LEACE eraser and concept probes on training rows.
def fit_leace_decomposition(X, concepts, train_mask, concept_C=0.01, device='cpu'):
    """Fit a single joint LEACE eraser on all retained binary concept columns.

    All fitted parameters use source training rows only. Use official package
    defaults (affine erasure, covariance shrinkage, trace constraint, SVD tolerance).
    The original concept probes are retained for later intervention matching.
    """
    X = np.asarray(X, dtype=np.float64)
    C = np.asarray(concepts)
    tr = np.asarray(train_mask)
    if C.ndim != 2 or C.shape[1] == 0 or len(C) != len(X):
        raise ValueError('Expected nonempty aligned concept matrix')
    if not np.isin(C, [0, 1]).all():
        raise ValueError('Expected binary annotated concepts')
    scaler = StandardScaler().fit(X[tr])
    Htr = scaler.transform(X[tr])
    W, b = [], []
    for j in range(C.shape[1]):
        clf = LogisticRegression(C=concept_C, solver='liblinear', max_iter=2000, random_state=42)
        clf.fit(Htr, C[tr, j])
        W.append(clf.coef_[0])
        b.append(clf.intercept_[0])
    eraser = LeaceEraser.fit(torch.as_tensor(Htr, dtype=torch.float64, device=device),
                            torch.as_tensor(C[tr], dtype=torch.float64, device=device),
                            method='leace')
    return LEACEDecomposition(scaler.mean_, scaler.scale_, np.asarray(W), np.asarray(b), eraser)


# Read command-line options, run the experiment and save the results.
def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--config', required=True)
    p.add_argument('--encoders', nargs='+')
    p.add_argument('--device', default='cpu', help='LEACE fitting device, e.g. cpu or cuda:0')
    args = p.parse_args()
    cfg = load_config(args.config)
    src = load_manifest(cfg, cfg['source'])
    from ccaudit.manifest import summarize
    print(summarize(src,cfg['source']))
    names = concept_columns(src)
    C_all = src[names].to_numpy(int)
    ids = src['sample_id'].to_numpy(str)
    out = domain_dir(cfg) / 'leace_decomposition'
    out.mkdir(parents=True, exist_ok=True)
    n_rep = 1 if cfg['split']['mode'] == 'official' else int(cfg['split'].get('replicates', 1))
    c = float(cfg['decomposition']['concept_C'])
    package_version = version('concept-erasure')
    print(f'LEACE package version: {package_version}')
    done = 0
    for enc in args.encoders or cfg['encoders']:
        path = embedding_path(cfg, enc, cfg['source'], 'clean')
        if not path.is_file():
            raise FileNotFoundError(f'[{enc}] missing source embeddings')
        X = load_embeddings(path, ids).astype(np.float64)
        for rep in range(n_rep):
            sp = source_splits(cfg, src, rep)
            tr, va, te = (np.asarray(sp[k], dtype=int) for k in ('train', 'valid', 'test'))
            mask = np.zeros(len(X), dtype=bool)
            mask[tr] = True
            keep = usable_concepts(C_all, names, tr)
            C = C_all[:, keep]
            model = fit_leace_decomposition(X, C, mask, concept_C=c, device=args.device)
            T = model.transform(X)
            path_out = out / enc / f'split_{rep}.npz'
            path_out.parent.mkdir(parents=True, exist_ok=True)
            eraser = model.eraser
            np.savez_compressed(path_out, **T, C=C, concept_names=np.asarray([names[j] for j in keep], dtype=str),
                sample_id=ids, train=tr, valid=va, test=te, H_mean=model.H_mean, H_scale=model.H_scale,
                concept_w=model.concept_w, concept_intercept=model.concept_intercept,
                proj_left=eraser.proj_left.cpu().numpy(), proj_right=eraser.proj_right.cpu().numpy(),
                eraser_bias=eraser.bias.cpu().numpy() if eraser.bias is not None else np.empty(0),
                leace_version=np.array(package_version))
            print(f'[saved] {path_out}')
            done += 1
    if not done:
        raise SystemExit('No source embeddings processed.')


if __name__ == '__main__':
    main()
