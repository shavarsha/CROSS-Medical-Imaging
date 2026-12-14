"""Final calibrated logistic classifier and its additive logit contributions.

The diagnostic classifier is class-balanced; Platt calibration is not weighted.
Both are fitted on source data using the original solver and settings.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

MAX_ITER = 5000


# Store the balanced logistic classifier and its Platt calibration.
class CalibratedLogisticHead:
    """Logistic regression fitted on TRAIN, then Platt-scaled on VALID logits (as v1)."""

    # Initialize the model or dataset and its required parameters.
    def __init__(self, c):
        self.scaler = StandardScaler()
        self.base = LogisticRegression(C=c, class_weight="balanced", solver="liblinear", max_iter=MAX_ITER,
                                       random_state=0)
        self.calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=MAX_ITER, random_state=0)

    # Fit the model using the provided training and validation inputs.
    def fit(self, x_train, y_train, x_valid, y_valid):
        self.base.fit(self.scaler.fit_transform(x_train), y_train)
        self.calibrator.fit(self.base.decision_function(self.scaler.transform(x_valid)).reshape(-1, 1), y_valid)
        return self

    # Return calibrated diagnostic logits.
    def logit(self, x):
        raw = self.base.decision_function(self.scaler.transform(np.atleast_2d(x))).reshape(-1, 1)
        return np.asarray(self.calibrator.decision_function(raw)).reshape(-1)


# Compute binary AUROC only when both classes are present.
def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


# Separate full logits into concept and residual evidence around the training mean.
def component_logits(full, H, Hc, R, tr):
    """Return full, concept and residual logits and the training-mean logit.

    Use the unchanged full classifier and the exact centering operations from
    the finalized normalized conflict audit.
    """
    sH = full.logit(H)
    mh, mc, mr = H[tr].mean(0), Hc[tr].mean(0), R[tr].mean(0)
    l0 = full.logit(mh[None])[0]
    sC = full.logit(mh + Hc - mc) - l0
    sR = full.logit(mh + R - mr) - l0
    return sH, sC, sR, l0
