"""Encoder-level nominal p-values and percentile bootstrap confidence intervals.
Ranks and partial regressions are recomputed for every encoder-row resample.
"""
from __future__ import annotations
import numpy as np
from scipy import stats

# Compute Pearson or rank-based correlation and its nominal two-sided p-value.
def correlation(x, y, z=None, rank=False):
    if rank:
        x, y = stats.rankdata(x), stats.rankdata(y)
        if z is not None:
            z = stats.rankdata(z, axis=0)
    if z is not None:
        if np.any(np.ptp(z, axis=0) == 0):
            return np.nan, np.nan
        A = np.column_stack([np.ones(len(z)), z])
        if np.linalg.matrix_rank(A) < A.shape[1]:
            return np.nan, np.nan
        x = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
        y = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    x, y = x - np.mean(x), y - np.mean(y)
    den = np.linalg.norm(x) * np.linalg.norm(y)
    if den <= 1e-20 or np.linalg.norm(x) <= 1e-12 or np.linalg.norm(y) <= 1e-12:
        return np.nan, np.nan
    r = float(np.clip(np.dot(x, y)/den, -1., 1.))
    dof = len(x) - (A.shape[1] + 1 if z is not None else 2)
    if dof <= 0:
        return np.nan, np.nan
    p = 0.0 if abs(r) == 1 else float(2*stats.t.sf(abs(r)*np.sqrt(dof/(1-r*r)), dof))
    return r, p


# Resample encoders and refit ranks and partial regressions for each draw.
def boot_values(x, y, z, rank, idx):
    # Resample encoder rows jointly; recompute ranks and partial regression.
    a, b = x[idx], y[idx]
    c = z[idx] if z is not None else None
    if rank:
        a, b = stats.rankdata(a, axis=1), stats.rankdata(b, axis=1)
        if c is not None:
            c = stats.rankdata(c, axis=1)
    a, b = a-a.mean(1,keepdims=True), b-b.mean(1,keepdims=True)
    if c is not None and c.ndim == 3:
        c = c-c.mean(1,keepdims=True)
        # Scale each centered control to unit norm for numerical conditioning.
        norms = np.linalg.norm(c,axis=1,keepdims=True)
        c = np.divide(c,norms,out=np.zeros_like(c),where=norms>0)
        u, singular, _ = np.linalg.svd(c,full_matrices=False)
        valid_controls = (singular > 1e-12).sum(axis=1) == c.shape[2]
        a = a - np.einsum('bnk,bk->bn',u,np.einsum('bnk,bn->bk',u,a))
        b = b - np.einsum('bnk,bk->bn',u,np.einsum('bnk,bn->bk',u,b))
        a[~valid_controls] = np.nan
        b[~valid_controls] = np.nan
    elif c is not None:
        c = c-c.mean(1,keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            v = (c*c).sum(1,keepdims=True)
            a = a - c*(a*c).sum(1,keepdims=True)/v
            b = b - c*(b*c).sum(1,keepdims=True)/v
    na, nb = np.linalg.norm(a,axis=1), np.linalg.norm(b,axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = (a*b).sum(1)/(na*nb)
    valid = np.isfinite(r)&(na>1e-12)&(nb>1e-12)
    return np.where(valid,np.clip(r,-1,1),np.nan)


# Return the percentile 95% confidence interval and valid draw count.
def boot_ci(x, y, z, rank, idx):
    r = boot_values(x,y,z,rank,idx)
    r = r[np.isfinite(r)]
    if len(r) < .8*len(idx):
        return np.nan, np.nan, len(r)
    lo, hi = np.quantile(r,[.025,.975])
    return float(lo), float(hi), len(r)

