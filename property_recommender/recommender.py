"""Algorithm 2 - Cold-start content-based ranking with hard filters.

score(u, p) = alpha * cos(u, p) + (1 - alpha) * (wF*FS + wS*SS + wP*PX)
Hard filters: price <= budget  and  FS >= tau_f.
"""
import numpy as np
import pandas as pd
from scoring import FLOOD_THRESHOLD

ALPHA = 0.5
FEATURES = ["bhk", "area_sqft", "price_lakhs", "FS", "SS", "PX"]


_CACHE = {}


def _stats(props):
    """Min/span and score quantiles, computed once per listing table (keeps ranking fast)."""
    key = id(props)
    if key not in _CACHE:
        lo = props[FEATURES].min()
        span = (props[FEATURES].max() - lo).replace(0, 1)
        q = {c: np.sort(props[c].values) for c in ("FS", "SS", "PX")}
        _CACHE[key] = (lo.values, span.values, q)
    return _CACHE[key]


def _quantile(sorted_vals, q):
    return sorted_vals[min(int(q * (len(sorted_vals) - 1)), len(sorted_vals) - 1)]


def property_matrix(props):
    lo, span, _ = _stats(props)
    return (props[FEATURES].values - lo) / span


def buyer_vector(buyer, props):
    """Express a buyer as an 'ideal property' in the same normalised space."""
    lo, span, q = _stats(props)
    ideal = np.array([
        buyer["pref_bhk"],
        buyer["pref_area_sqft"],
        0.8 * buyer["budget_lakhs"],
        _quantile(q["FS"], 0.5 + 0.5 * buyer["w_flood"]),
        _quantile(q["SS"], 0.5 + 0.5 * buyer["w_sustain"]),
        _quantile(q["PX"], 0.5 + 0.5 * buyer["w_proximity"]),
    ])
    return (ideal - lo) / span


def cosine(matrix, vec):
    num = matrix @ vec
    den = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vec) + 1e-12
    return num / den


def score_all(buyer, props, P=None, alpha=ALPHA):
    P = property_matrix(props) if P is None else P
    cos = cosine(P, buyer_vector(buyer, props))
    ctx = (buyer["w_flood"] * props["FS"].values + buyer["w_sustain"] * props["SS"].values
           + buyer["w_proximity"] * props["PX"].values)
    return alpha * cos + (1 - alpha) * ctx, cos


def recommend(buyer, props, k=10, alpha=ALPHA, tau_f=FLOOD_THRESHOLD,
              use_filters=True, P=None):
    score, cos = score_all(buyer, props, P, alpha)
    mask = np.ones(len(props), dtype=bool)
    if use_filters:
        mask &= props["price_lakhs"].values <= buyer["budget_lakhs"]
        mask &= props["FS"].values >= tau_f
    idx = np.where(mask)[0]
    top = idx[np.argsort(-score[idx])[:k]]
    out = props.iloc[top].copy()
    out["cosine"] = cos[top].round(4)
    out["score"] = score[top].round(4)
    return out


def recommend_cbf_only(buyer, props, k=10, P=None):
    """Baseline: pure content-based cosine, budget filter only, no flood filter."""
    P = property_matrix(props) if P is None else P
    cos = cosine(P, buyer_vector(buyer, props))
    idx = np.where(props["price_lakhs"].values <= buyer["budget_lakhs"])[0]
    return props.iloc[idx[np.argsort(-cos[idx])[:k]]]
