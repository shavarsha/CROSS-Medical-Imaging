"""Source-only baselines and intervention-design ablations (Tables 1–3)."""
from __future__ import annotations
import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from .scores import EPS, ratio_score

# Measure same-diagnosis prediction consistency relative to all test pairs.
def class_stamp(scores, labels):
    scores = np.asarray(scores, dtype=float)
    within = sum(np.mean(labels == k) * np.var(scores[labels == k])
                 for k in np.unique(labels))
    return ratio_score(2.0 * within, 2.0 * np.var(scores))


# Compute the expected squared change over a uniform replacement pool.
def random_mse(e, refs, pool):
    return float(np.var(e[pool]) + np.mean((e[pool].mean() - e[refs])**2))


# Average the squared change over each reference-specific pool.
def per_reference_random_mse(e, refs, pools):
    return float(np.mean([np.mean((e[pool] - e[a])**2)
                          for a, pool in zip(refs, pools)]))


# Compute binary predictive entropy and 15-bin calibration error.
def confidence_metrics(logits, y):
    p = expit(logits)
    conf = np.maximum(p, 1-p)
    correct = ((p >= .5) == y).astype(float)
    bins = np.minimum((conf * 15).astype(int), 14)
    ece = sum(np.mean(bins == k) * abs(conf[bins == k].mean() - correct[bins == k].mean())
              for k in np.unique(bins))
    entropy = -np.mean(p * np.log(np.clip(p, EPS, 1)) + (1-p) * np.log(np.clip(1-p, EPS, 1)))
    return {'entropy': float(entropy), 'ece': float(ece)}



# Match the complementary component without imposing an evidence-sign constraint.
def nearest_without_conflict(C, Z, R, sH, Hc,tr, va, te, pairs, full):

    donors = np.concatenate([tr, va])
    Zs = StandardScaler().fit(Z[tr]).transform(Z)
    V = 2 * np.var(sH[te])

    mse = {}

    for kind in ('concept', 'residual'):

        refs, _ = pairs[kind]
        changes = []

        for i in refs:

            if kind == 'concept':
                distance = np.linalg.norm(R[donors] - R[i], axis=1)
                j = donors[np.argmin(distance)]
                h_new = Hc[j] + R[i]

            else:
                hamming = (C[donors] != C[i]).sum(axis=1)
                distance = np.linalg.norm(Zs[donors] - Zs[i], axis=1)
                j = donors[np.lexsort((distance, hamming))[0]]
                h_new = Hc[i] + R[j]

            delta = full.logit(h_new[None])[0] - sH[i]
            changes.append(delta ** 2)

        mse[kind] = np.mean(changes) if changes else np.nan

    return {
        'joint_nearest': ((mse['concept'] - mse['residual']) / V if V > 0 else np.nan)}


# Evaluate the DCRM-style random replacement with opposite-sign training candidates.
def dcrm_opposite(C, sC, sR, sH, tr, te, pairs):

    V = 2 * np.var(sH[te])
    mse = {}

    for kind, e in [('concept', sC), ('residual', sR)]:

        refs, _ = pairs[kind]
        changes = []

        for i in refs:

            pool = tr[np.sign(e[tr]) == -np.sign(e[i])]

            if len(pool) == 0:
                raise ValueError(
                    "No opposite-sign training sample"
                )

            if kind == 'concept':
                hamming = (C[pool] != C[i]).sum(axis=1)
                pool = pool[hamming == hamming.max()]

            changes.append(
                np.mean((e[pool] - e[i]) ** 2)
            )

        mse[kind] = np.mean(changes) if changes else np.nan

    return (
        (mse['concept'] - mse['residual']) / V
        if V > 0 else np.nan
    )


# Integrate over the DCRM-style intervention pool rather than sample a single replacement.
def replacement_baselines(C, sC, sR, sH, tr, va, te, pairs):
    av = float(2 * np.var(sH[te]))
    out = {}
    for kind, e in [('residual', sR), ('concept', sC)]:
        a, _ = pairs[kind]
        value = np.nan
        if len(a):
            if kind == 'concept':
                far_pools = []
                for ref in a:
                    hamming = np.sum(C[tr] != C[ref],axis=1)
                    far_pools.append(tr[hamming == hamming.max()])
                value = per_reference_random_mse(e,a,far_pools)
            else:
                value = random_mse(e,a,tr)
        out[f'{kind}_dcrm_style_normalized_reliability'] = ratio_score(value,av)
    return out

# Calculate the baselines and ablations on the exact same reference sets.
def baseline_scores(C, Z, Hc, R, sH, sC, sR, y, tr, va, te, pairs, full):
    out = confidence_metrics(sH[te], y[te])
    out['stamp_class_prob'] = class_stamp(expit(sH[te]), y[te])
    out['stamp_class_logit'] = class_stamp(sH[te], y[te])
    out.update(replacement_baselines(C, sC, sR, sH, tr, va, te, pairs))
    out.update(nearest_without_conflict(C, Z, R, sH, Hc, tr, va, te, pairs, full))
    out['joint_dcrm_opposite'] = dcrm_opposite(C, sC, sR, sH, tr, te, pairs)
    vh = float(np.var(sH[te]))
    mc, mr = float(np.mean(np.abs(sC[te]))), float(np.mean(np.abs(sR[te])))
    out['magnitude_balance'] = (mc-mr)/np.sqrt(vh) if np.isfinite(vh) and vh > 0 else np.nan
    return out

# Form the joint Random score and the variance-difference ablation.
def add_baseline_scores(df):
    df = df.copy()
    df['joint_dcrm_style'] = (df['residual_dcrm_style_normalized_reliability']
                              - df['concept_dcrm_style_normalized_reliability'])
    df['variance_balance'] = df['concept_variance_ratio'] - df['residual_variance_ratio']
    return df
