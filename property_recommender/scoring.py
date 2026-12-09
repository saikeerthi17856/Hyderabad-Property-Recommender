"""Algorithm 1 - Context scoring: flood safety (FS), sustainability (SS), proximity (PX)."""
import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0
FLOOD_THRESHOLD = 0.35   # tau_f: FS below this = high flood risk
DECAY_KM = 3.0           # lambda in exp(-d / lambda)

FLOOD_WEIGHTS = {"low_elevation": 0.35, "near_water": 0.35, "flood_history": 0.30}
SUSTAIN_WEIGHTS = {"energy_rating": 0.30, "green_cover_pct": 0.25,
                   "rainwater_harvesting": 0.20, "solar_panels": 0.25}


def minmax(x):
    """Eq. (1): z' = (z - zmin) / (zmax - zmin)."""
    x = np.asarray(x, dtype=float)
    rng = x.max() - x.min()
    return np.zeros_like(x) if rng == 0 else (x - x.min()) / rng


def haversine(lat1, lon1, lat2, lon2):
    """Eq. (4): great-circle distance in km. Accepts numpy broadcasting."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dpsi = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dpsi / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def flood_safety(df):
    """Eq. (2): FS = 1 - sum(w_k * risk_k')."""
    risk = {
        "low_elevation": 1 - minmax(df["elevation_m"]),
        "near_water": 1 - minmax(np.log1p(df["dist_water_km"])),
        "flood_history": minmax(df["flood_events_10y"]),
    }
    return 1 - sum(FLOOD_WEIGHTS[k] * risk[k] for k in FLOOD_WEIGHTS)


def sustainability(df):
    """Eq. (3): SS = sum(b_j * s_j')."""
    return sum(w * minmax(df[col]) for col, w in SUSTAIN_WEIGHTS.items())


def proximity(df, amenities):
    """Eq. (5): mean over amenity types of exp(-d_nearest / lambda)."""
    scores = []
    for a_type, grp in amenities.groupby("type"):
        d = haversine(df["lat"].values[:, None], df["lon"].values[:, None],
                      grp["lat"].values[None, :], grp["lon"].values[None, :])
        scores.append(np.exp(-d.min(axis=1) / DECAY_KM))
    return np.mean(scores, axis=0)


def score_properties(props, amenities):
    """Return a copy of props with FS, SS, PX and high_flood_risk columns (Eq. 6)."""
    out = props.copy()
    out["FS"] = flood_safety(out).round(4)
    out["SS"] = sustainability(out).round(4)
    out["PX"] = proximity(out, amenities).round(4)
    out["high_flood_risk"] = out["FS"] < FLOOD_THRESHOLD
    return out
