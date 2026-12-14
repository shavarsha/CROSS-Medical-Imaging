"""Final concept–residual decomposition used by the normalized conflict audit.

Fit the scaler, concept probes, QR basis and ridge adjustment on source training
rows. Preserve the original float32 round-trip and reconstruction check.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


# Store the train-fitted parameters of the CROSS decomposition.
@dataclass
class Decomposition:
    H_mean: np.ndarray
    H_scale: np.ndarray
    concept_w: np.ndarray
    concept_intercept: np.ndarray
    Q: np.ndarray
    mu_coef: np.ndarray
    mu_intercept: np.ndarray

    # Apply the fitted decomposition to embeddings without refitting.
    def transform(self, X):
        H = (X - self.H_mean) / self.H_scale
        Z = H @ self.concept_w.T + self.concept_intercept
        coordinates = H @ self.Q
        R_geo = H - coordinates @ self.Q.T
        mu = coordinates @ self.mu_coef.T + self.mu_intercept
        R = R_geo - mu
        Hc = H - R
        out = {k: v.astype(np.float32) for k, v in (("H", H), ("Hc", Hc), ("R", R), ("Z", Z))}
        rel = np.linalg.norm(out["H"] - (out["Hc"] + out["R"])) / max(float(np.linalg.norm(out["H"])), 1e-12)
        if rel > 2e-6:
            raise RuntimeError(f"H != Hc + R (relative error {rel:.3g})")
        return {k: v.astype(np.float64) for k, v in out.items()}


# Fit concept probes, the QR basis and ridge adjustment on training data.
def fit_decomposition(X, concepts, train_mask, concept_C, ridge_alpha):
    """Concept directions (one logistic probe per concept) and residual mean, fitted on TRAIN only."""
    scaler = StandardScaler().fit(X[train_mask])
    H = scaler.transform(X)
    K, D = concepts.shape[1], X.shape[1]
    W, intercepts = np.empty((K, D)), np.empty(K)
    for j in range(K):
        clf = LogisticRegression(C=concept_C, solver="liblinear", max_iter=2000, random_state=42)
        clf.fit(H[train_mask], concepts[train_mask, j])
        W[j], intercepts[j] = clf.coef_[0], clf.intercept_[0]
    if np.linalg.matrix_rank(W) < K:
        raise ValueError("The concept directions are rank-deficient")
    Q, _ = np.linalg.qr(W.T, mode="reduced")
    coordinates = H @ Q
    R_geo = H - coordinates @ Q.T
    ridge = Ridge(alpha=ridge_alpha).fit(coordinates[train_mask], R_geo[train_mask])
    return Decomposition(np.array(scaler.mean_), np.array(scaler.scale_), W, intercepts, Q,
                         np.array(ridge.coef_), np.array(ridge.intercept_))


# Keep nonconstant, nonduplicate and noncomplementary binary concepts.
def usable_concepts(C, names, train):
    """Drop concepts with one class in TRAIN and exact duplicates or complements (as v1)."""
    keep, seen, dropped = [], set(), []
    for j, name in enumerate(names):
        col = C[:, j].astype(int)
        if np.unique(col[train]).size != 2:
            dropped.append(f"{name} (one class in train)")
            continue
        key, comp = col.tobytes(), (1 - col).tobytes()
        if key in seen or comp in seen:
            dropped.append(f"{name} (duplicate)")
            continue
        seen.add(key)
        keep.append(j)
    if dropped:
        print(f"    concepts not used: {dropped}")
    return keep
