"""Final opposite-sign, nearest-matched concept and residual interventions."""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler


# Find source-test references with agreeing nonzero evidence.
def reference_samples(sC, sR, te):
    """Source TEST samples whose component logit contributions agree in sign."""
    return te[sC[te] * sR[te] > 0]


# Match each reference with an eligible opposite-sign intervention sample.
def select_intervention_pairs(C, Z, R, sC, sR, tr, va, te):
    """Return one intervention sample per eligible reference, separately by kind.

    Residual: minimize annotation Hamming distance, then standardized concept
    score distance. Concept: minimize residual Euclidean distance. Candidate
    order and tie-breaking are identical to the original selection experiment.
    """
    anchors = reference_samples(sC, sR, te)
    donors = np.concatenate([tr, va])
    Zs = StandardScaler().fit(Z[tr]).transform(Z)
    pairs = {}
    for kind, e in [('residual', sR), ('concept', sC)]:
        used, selected = [], []
        for a in anchors:
            cand = donors[np.sign(e[donors]) == -np.sign(e[a])]
            if len(cand) == 0:
                continue
            if kind == 'residual':
                n_diff = (C[cand] != C[a]).sum(axis=1)
                z_dist = np.linalg.norm(Zs[cand] - Zs[a], axis=1)
                d = int(cand[np.lexsort((z_dist, n_diff))[0]])
            else:
                d = int(cand[np.argmin(np.linalg.norm(R[cand] - R[a], axis=1))])
            used.append(int(a))
            selected.append(d)
        pairs[kind] = (np.asarray(used, dtype=int), np.asarray(selected, dtype=int))
    return anchors, pairs


# Replace one component and evaluate the original classifier.
def intervened_logits(kind, a, d, Hc, R, full):
    """Evaluate the actual modified embeddings with the unchanged classifier."""
    if kind == 'residual':
        new_h = Hc[a] + R[d]
    elif kind == 'concept':
        new_h = Hc[d] + R[a]
    else:
        raise ValueError(f'Unknown intervention: {kind}')
    return full.logit(new_h)
