"""Streamlit front end.  Run with:  streamlit run app.py"""
import os

import pandas as pd
import streamlit as st

import data_gen
from blockchain import OffChainStore, PermissionedLedger, record_of
from recommender import property_matrix, recommend
from scoring import FLOOD_THRESHOLD, score_properties

BASE = os.path.dirname(__file__)
DATA = os.path.join(BASE, "data")

st.set_page_config(page_title="Hyderabad Property Recommender", page_icon="🏠", layout="wide")


@st.cache_resource
def load_system():
    if not os.path.exists(os.path.join(DATA, "properties.csv")):
        data_gen.main()
    raw = pd.read_csv(os.path.join(DATA, "properties.csv"))
    amen = pd.read_csv(os.path.join(DATA, "amenities.csv"))
    props = score_properties(raw, amen)
    store, ledger = OffChainStore(), PermissionedLedger()
    records = [record_of(r) for _, r in raw.iterrows()]
    for rec in records:
        store.put(rec)
    ledger.register_properties(records)
    return props, property_matrix(props), store, ledger, amen


props, P, store, ledger, amen = load_system()

st.title("🏠 Blockchain-Enabled Property Recommender — Hyderabad")
st.caption("Ranks homes by your preferences, flood safety, sustainability and nearby amenities. "
           "Every listing is checked against its SHA-256 hash on a permissioned ledger.")

with st.sidebar:
    st.header("Your preferences")
    budget = st.slider("Budget (₹ lakhs)", 25, 300, 90, step=5)
    bhk = st.selectbox("Bedrooms (BHK)", [1, 2, 3, 4], index=1)
    area = st.slider("Preferred area (sq ft)", 400, 3000, 450 + 450 * bhk, step=50)
    st.subheader("What matters most?")
    wf = st.slider("Flood safety", 0, 10, 5)
    ws = st.slider("Sustainability (solar, rainwater, green)", 0, 10, 3)
    wp = st.slider("Near schools, hospitals, metro, IT hubs", 0, 10, 4)
    tau = st.slider("Exclude homes with flood-safety below", 0.0, 0.8, FLOOD_THRESHOLD, 0.05)
    k = st.slider("How many homes to show", 5, 20, 10)

    st.divider()
    st.subheader("Tamper demo")
    tamper_on = st.checkbox("Simulate a broker editing 5 listings")

total = max(wf + ws + wp, 1)
buyer = {"budget_lakhs": budget, "pref_bhk": bhk, "pref_area_sqft": area,
         "w_flood": wf / total, "w_sustain": ws / total, "w_proximity": wp / total}

# Tamper demo: silently edit a few stored records, then verify against the chain
if tamper_on and "tampered" not in st.session_state:
    ids = props.sort_values("FS").head(5)["property_id"].tolist()
    for pid in ids:
        store.tamper(pid, flood_events_10y=0)
    st.session_state["tampered"] = ids
if not tamper_on and "tampered" in st.session_state:
    st.cache_resource.clear()
    del st.session_state["tampered"]
    st.rerun()

verified = props["property_id"].map(lambda pid: ledger.verify_record(store.get(pid)))
flagged = props.loc[~verified, "property_id"].tolist()

recs = recommend(buyer, props[verified.values].reset_index(drop=True), k=k, tau_f=tau)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Listings on chain", f"{len(props):,}")
c2.metric("Passed verification", f"{int(verified.sum()):,}")
c3.metric("Flagged as tampered", len(flagged))
c4.metric("Chain valid", "Yes ✅" if ledger.chain_is_valid() else "No ❌")

if flagged:
    st.error(f"Tampered listings detected and removed: {', '.join(flagged)}")

if recs.empty:
    st.warning("No homes match. Try a higher budget or a lower flood-safety cut-off.")
else:
    digest = ledger.log_recommendation("web-user", recs["property_id"])
    st.subheader(f"Top {len(recs)} homes for you")
    show = recs[["property_id", "locality", "bhk", "area_sqft", "price_lakhs",
                 "FS", "SS", "PX", "score"]].rename(columns={
        "property_id": "ID", "locality": "Locality", "bhk": "BHK", "area_sqft": "Sq ft",
        "price_lakhs": "Price (₹ L)", "FS": "Flood safety", "SS": "Sustainability",
        "PX": "Proximity", "score": "Match score"})
    st.dataframe(show, hide_index=True, width="stretch")
    st.map(recs.rename(columns={"lat": "latitude", "lon": "longitude"})[["latitude", "longitude"]])
    st.caption(f"Recommendation logged on-chain. Digest: `{digest[:32]}…`  (block #{len(ledger.chain) - 1})")

with st.expander("How the score is calculated"):
    st.markdown(
        "- **Flood safety (FS)** = 1 − weighted risk from low elevation, closeness to lakes/nalas and past floods\n"
        "- **Sustainability (SS)** = energy rating, green cover, rainwater harvesting, solar panels\n"
        "- **Proximity (PX)** = average of exp(−distance / 3 km) to the nearest school, hospital, metro, "
        "IT hub, market and park (Haversine distance)\n"
        "- **Match score** = 0.5 × cosine similarity + 0.5 × (your weights × FS, SS, PX)\n"
        "- Homes over budget or below the flood-safety cut-off are removed before ranking.")
