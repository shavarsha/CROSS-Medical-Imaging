"""Logit responses and CROSS (Equations 8–10)."""
from __future__ import annotations
import numpy as np
from .heads import safe_auc
from .interventions import intervened_logits

EPS = 1e-12

# Normalize a squared logit response by the full source-test variability.
def ratio_score(numerator, denominator):
    if not np.isfinite(denominator) or denominator <= 0:
        return np.nan
    return float(1.0 - numerator / denominator)

# Measure the two matched interventions using the unchanged classifier.
def intervention_scores(C, Hc, R, sH, sC, sR, y, te, anchors, pairs, full):
    av = float(2 * np.var(sH[te]))
    var_h = av / 2.0
    out = {'id_auc': safe_auc(y[te], sH[te]),
           'concept_carried_auc': safe_auc(y[te], sC[te]),
           'random_pair_logit_mse': av,
           'concept_variance_ratio': float(np.var(sC[te]) / var_h) if var_h > 0 else np.nan,
           'residual_variance_ratio': float(np.var(sR[te]) / var_h) if var_h > 0 else np.nan}
    for kind in ('residual', 'concept'):
        a, d = pairs[kind]
        mse = np.nan
        if len(a):
            s0 = sH[a]
            s1 = intervened_logits(kind, a, d, Hc, R, full)
            mse = float(np.mean((s1-s0)**2))
        else:
            print(f'    Warning: no eligible {kind} references')
        out[f'{kind}_conflict_mse'] = mse
        out[f'{kind}_normalized_reliability'] = ratio_score(mse, av)
    return out

# Form the paper's concept sensitivity, residual stability and joint score.
def add_joint_scores(df):
    df = df.copy()
    df['concept_sensitivity'] = -df['concept_normalized_reliability']
    df['residual_stability'] = df['residual_normalized_reliability']
    df['joint_proposed'] = df['residual_normalized_reliability'] - df['concept_normalized_reliability']
    df['joint_unnormalized'] = df['concept_conflict_mse'] - df['residual_conflict_mse']
    return df
