"""Run the full experiment: accuracy, flood exposure, speed, sensitivity and tampering.

Outputs go to ./results (results.json, tables and PNG figures).
Numbers come from synthetic data, so they will not exactly match the paper.
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data_gen
from blockchain import OffChainStore, PermissionedLedger, record_of, sha256
from recommender import (ALPHA, property_matrix, recommend, recommend_cbf_only,
                         score_all)
from scoring import FLOOD_THRESHOLD, score_properties

BASE = os.path.dirname(__file__)
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
K = 10
N_RELEVANT = 20
rng = np.random.default_rng(7)


# ---------------------------------------------------------------- ground truth
def true_utility(buyer, props):
    """Hidden 'real' satisfaction of a buyer with every listing (used only for evaluation)."""
    fit_bhk = 1 - np.abs(props["bhk"] - buyer["pref_bhk"]) / 3
    fit_area = np.exp(-np.abs(props["area_sqft"] - buyer["pref_area_sqft"]) / 600)
    value = 1 - props["price_lakhs"] / buyer["budget_lakhs"]
    u = (0.25 * fit_bhk + 0.15 * fit_area + 0.10 * value.clip(-1, 1)
         + 0.5 * (buyer["w_flood"] * props["FS"] + buyer["w_sustain"] * props["SS"]
                  + buyer["w_proximity"] * props["PX"]))
    u = u - 0.4 * props["high_flood_risk"]          # nobody truly wants a flooding home
    return u.values + rng.normal(0, 0.03, len(props))


def relevant_set(util, props, buyer, exclude):
    ok = (props["price_lakhs"].values <= buyer["budget_lakhs"])
    ok[list(exclude)] = False
    idx = np.where(ok)[0]
    return set(idx[np.argsort(-util[idx])[:N_RELEVANT]])


def ndcg_at_k(ranked, relevant, k=K):
    dcg = sum(1 / np.log2(i + 2) for i, p in enumerate(ranked[:k]) if p in relevant)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / idcg if idcg else 0.0


# ---------------------------------------------------------------- CF baseline
def simulate_clicks(utils, props, buyers, n_clicks=8):
    """Sparse implicit feedback: each buyer viewed ~8 affordable listings."""
    R = np.zeros((len(buyers), len(props)))
    for u, (_, b) in enumerate(buyers.iterrows()):
        idx = np.where(props["price_lakhs"].values <= b["budget_lakhs"])[0]
        if len(idx) == 0:
            continue
        p = np.exp(8 * utils[u][idx]); p /= p.sum()
        R[u, rng.choice(idx, size=min(n_clicks, len(idx)), replace=False, p=p)] = 1
    return R


def train_als(R, factors=32, iters=15, reg=0.1, alpha=20):
    """Implicit-feedback ALS (Hu, Koren & Volinsky 2008), plain numpy."""
    n_u, n_i = R.shape
    X = rng.normal(0, 0.01, (n_u, factors))
    Y = rng.normal(0, 0.01, (n_i, factors))
    C = 1 + alpha * R
    I = np.eye(factors)
    for _ in range(iters):
        for u in range(n_u):
            Cu = C[u]
            X[u] = np.linalg.solve((Y.T * Cu) @ Y + reg * I, (Y.T * Cu) @ R[u])
        for i in range(n_i):
            Ci = C[:, i]
            Y[i] = np.linalg.solve((X.T * Ci) @ X + reg * I, (X.T * Ci) @ R[:, i])
    return X, Y


def cf_hybrid_rank(u, buyer, props, X, Y, P, exclude, k=K):
    cf = X[u] @ Y.T
    cf = (cf - cf.min()) / (cf.max() - cf.min() + 1e-12)
    _, cos = score_all(buyer, props, P)
    s = 0.6 * cf + 0.4 * cos
    ok = props["price_lakhs"].values <= buyer["budget_lakhs"]
    ok[list(exclude)] = False
    idx = np.where(ok)[0]
    return list(idx[np.argsort(-s[idx])[:k]])


def proposed_rank(buyer, props, P, exclude, k=K, alpha=ALPHA, use_filters=True):
    score, _ = score_all(buyer, props, P, alpha)
    ok = props["price_lakhs"].values <= buyer["budget_lakhs"]
    if use_filters:
        ok &= props["FS"].values >= FLOOD_THRESHOLD
    ok[list(exclude)] = False
    idx = np.where(ok)[0]
    return list(idx[np.argsort(-score[idx])[:k]])


def cbf_rank(buyer, props, P, exclude, k=K):
    _, cos = score_all(buyer, props, P)
    ok = props["price_lakhs"].values <= buyer["budget_lakhs"]
    ok[list(exclude)] = False
    idx = np.where(ok)[0]
    return list(idx[np.argsort(-cos[idx])[:k]])


# ---------------------------------------------------------------- main
def main():
    os.makedirs(RES, exist_ok=True)
    if not os.path.exists(os.path.join(DATA, "properties.csv")):
        data_gen.main()
    props_raw = pd.read_csv(os.path.join(DATA, "properties.csv"))
    amen = pd.read_csv(os.path.join(DATA, "amenities.csv"))
    buyers = pd.read_csv(os.path.join(DATA, "buyers.csv"))

    props = score_properties(props_raw, amen)
    P = property_matrix(props)
    print(f"High flood-risk listings: {props['high_flood_risk'].mean():.1%}")

    utils = np.array([true_utility(b, props) for _, b in buyers.iterrows()])
    R = simulate_clicks(utils, props, buyers)
    clicked = [set(np.where(R[u])[0]) for u in range(len(buyers))]
    relevant = [relevant_set(utils[u], props, b, clicked[u])
                for u, (_, b) in enumerate(buyers.iterrows())]

    # ---- proposed model
    t0 = time.perf_counter()
    rank_prop = [proposed_rank(b, props, P, clicked[u]) for u, (_, b) in enumerate(buyers.iterrows())]
    t_prop = (time.perf_counter() - t0) * 1000

    # ---- CBF only
    t0 = time.perf_counter()
    rank_cbf = [cbf_rank(b, props, P, clicked[u]) for u, (_, b) in enumerate(buyers.iterrows())]
    t_cbf = (time.perf_counter() - t0) * 1000

    # ---- CF hybrid (training + inference)
    t0 = time.perf_counter()
    X, Y = train_als(R)
    rank_cf = [cf_hybrid_rank(u, b, props, X, Y, P, clicked[u]) for u, (_, b) in enumerate(buyers.iterrows())]
    t_cf = (time.perf_counter() - t0) * 1000

    hr = props["high_flood_risk"].values
    models = {"Proposed (CBF + context + blockchain)": (rank_prop, t_prop),
              "Content-based only": (rank_cbf, t_cbf),
              "CF hybrid (ALS + content)": (rank_cf, t_cf)}
    table = []
    for name, (ranks, t) in models.items():
        nd = np.mean([ndcg_at_k(r, rel) for r, rel in zip(ranks, relevant)])
        pr = np.mean([len(set(r) & rel) / K for r, rel in zip(ranks, relevant)])
        fl = np.mean([hr[r].mean() if r else 0 for r in ranks]) * 100
        table.append({"Model": name, "NDCG@10": round(nd, 4), "Precision@10": round(pr, 4),
                      "High flood-risk in top-10 (%)": round(fl, 2), "Time for 600 buyers (ms)": round(t, 1)})
    tbl = pd.DataFrame(table)
    tbl.to_csv(os.path.join(RES, "table1_model_comparison.csv"), index=False)
    print("\n" + tbl.to_string(index=False))

    # ---- sensitivity to alpha
    alphas = np.round(np.arange(0, 1.01, 0.1), 1)
    sens = []
    for a in alphas:
        rk = [proposed_rank(b, props, P, clicked[u], alpha=a) for u, (_, b) in enumerate(buyers.iterrows())]
        sens.append(np.mean([ndcg_at_k(r, rel) for r, rel in zip(rk, relevant)]))

    # ---- blockchain: storage, hashing cost, tamper attack
    store, ledger = OffChainStore(), PermissionedLedger()
    records = [record_of(r) for _, r in props_raw.iterrows()]
    t0 = time.perf_counter()
    for rec in records:
        store.put(rec)
    ledger.register_properties(records)
    t_hash = (time.perf_counter() - t0) * 1000

    # Attack: a dishonest seller/broker hides flood history on 5% of listings
    # (mostly the risky ones) and inflates their green features.
    risky = props.loc[props["high_flood_risk"], "property_id"].tolist()
    n_t = int(0.05 * len(props_raw))
    pick_risky = list(rng.choice(risky, size=min(len(risky), int(0.7 * n_t)), replace=False))
    others = [p for p in props_raw["property_id"] if p not in set(pick_risky)]
    tampered_ids = pick_risky + list(rng.choice(others, size=n_t - len(pick_risky), replace=False))
    for pid in tampered_ids:
        rec = store.get(pid)
        store.tamper(pid, flood_events_10y=0, elevation_m=round(rec["elevation_m"] + 15, 1),
                     dist_water_km=round(rec["dist_water_km"] + 1.0, 3), energy_rating=5)

    t0 = time.perf_counter()
    flagged = [pid for pid in props_raw["property_id"] if not ledger.verify_record(store.get(pid))]
    t_verify = (time.perf_counter() - t0) * 1000
    detection = len(set(flagged) & set(tampered_ids)) / len(tampered_ids)
    false_alarms = len(set(flagged) - set(tampered_ids))

    # recommendations computed from the (silently) tampered store
    tampered_df = pd.DataFrame([store.get(pid) for pid in props_raw["property_id"]])
    tprops = score_properties(tampered_df, amen)
    tP = property_matrix(tprops)
    tset = set(tampered_ids)
    exposed_no_verify = 0
    exposed_verify = 0
    verified_mask = ~tprops["property_id"].isin(flagged)
    vprops = tprops[verified_mask].reset_index(drop=True)
    vP = property_matrix(vprops)
    for _, b in buyers.iterrows():
        top = recommend(b, tprops, P=tP)
        exposed_no_verify += bool(set(top["property_id"]) & tset)
        topv = recommend(b, vprops, P=vP)
        exposed_verify += bool(set(topv["property_id"]) & tset)
        ledger.log_recommendation(b["buyer_id"], topv["property_id"])

    chain = {
        "listings_hashed": len(records),
        "tampered_listings": len(tampered_ids),
        "detected": len(set(flagged) & set(tampered_ids)),
        "detection_rate_%": round(detection * 100, 2),
        "false_alarms": false_alarms,
        "buyers_exposed_without_verification_%": round(exposed_no_verify / len(buyers) * 100, 2),
        "buyers_exposed_with_verification_%": round(exposed_verify / len(buyers) * 100, 2),
        "hash_and_register_time_ms": round(t_hash, 2),
        "verify_all_time_ms": round(t_verify, 2),
        "offchain_storage_KB": round(store.size_bytes() / 1024, 1),
        "onchain_storage_KB": round(ledger.storage_bytes() / 1024, 1),
        "blocks": len(ledger.chain),
        "chain_valid": ledger.chain_is_valid(),
    }
    print("\nBlockchain layer:")
    for k_, v in chain.items():
        print(f"  {k_}: {v}")

    # ---- figures
    names = ["Proposed", "CBF only", "CF hybrid"]
    colors = ["#2a7ab0", "#9aa5b1", "#d98b3a"]

    def bar(vals, ylabel, title, fname, log=False):
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.bar(names, vals, color=colors)
        if log:
            ax.set_yscale("log")
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.4g}", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(RES, fname), dpi=200); plt.close(fig)

    bar(tbl["NDCG@10"].tolist(), "NDCG@10", "Top-10 recommendation quality", "fig3_ndcg.png")
    bar(tbl["High flood-risk in top-10 (%)"].tolist(), "% of recommended homes",
        "Recommended homes in high flood-risk zones", "fig4_flood_exposure.png")
    bar(tbl["Time for 600 buyers (ms)"].tolist(), "Time (ms, log scale)",
        "Computation time for 600 buyers", "fig5_time.png", log=True)

    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(alphas, sens, marker="o", color="#2a7ab0")
    ax.set_xlabel("Cosine-similarity weight α"); ax.set_ylabel("NDCG@10")
    ax.set_title("Effect of α on NDCG@10", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig6_alpha_sensitivity.png"), dpi=200); plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.4))
    a1.bar(["Off-chain", "On-chain"], [chain["offchain_storage_KB"], chain["onchain_storage_KB"]],
           color=["#9aa5b1", "#2a7ab0"])
    a1.set_ylabel("KB"); a1.set_title("(a) Storage", fontsize=10)
    a2.bar(["No verification", "With verification"],
           [chain["buyers_exposed_without_verification_%"], chain["buyers_exposed_with_verification_%"]],
           color=["#d98b3a", "#2a7ab0"])
    a2.set_ylabel("% buyers shown a tampered listing"); a2.set_title("(b) Tampering attack", fontsize=10)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig2_blockchain.png"), dpi=200); plt.close(fig)

    with open(os.path.join(RES, "results.json"), "w") as f:
        json.dump({"models": table, "alpha_sensitivity": dict(zip(map(str, alphas), map(float, np.round(sens, 4)))),
                   "blockchain": chain}, f, indent=2)
    print(f"\nSaved tables, figures and results.json to {RES}")


if __name__ == "__main__":
    main()
