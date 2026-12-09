# Blockchain-Enabled AI Property Recommender for Hyderabad

This is the implementation of *"Blockchain-Enabled AI Property Recommender for Hyderabad Based on Flood Risk, Sustainability and Proximity."* It ranks homes by:
- the buyer's preferences
- flood safety
- sustainability
- how close they are to amenities

A permissioned blockchain layer catches tampered listings.

## Files

| File | What it does | Paper section |
|---|---|---|
| `data_gen.py` | Generates 1,500 listings across 24 Hyderabad localities, 212 amenities and 600 buyers | Dataset |
| `scoring.py` | Calculates flood safety (FS), sustainability (SS), proximity (PX) and the high-risk flag | Algorithm 1, Eq. 1–6 |
| `recommender.py` | Cosine similarity, personal weighted score, and the budget and flood filters | Algorithm 2 |
| `blockchain.py` | SHA-256 hashing, permissioned ledger, off-chain content-addressed store, verification | Algorithm 3 |
| `evaluate.py` | Compares against CBF-only and the CF hybrid (ALS); measures NDCG@10, flood exposure and time; runs the α sensitivity test and the tamper attack | Results |
| `app.py` | Streamlit web app with a live tamper demo | Demo |

## How to run

```bash
pip install -r requirements.txt
python data_gen.py        # create data/ (about 1 second)
python evaluate.py        # run the experiments; writes results/ (about 30 seconds)
streamlit run app.py      # open the web app in the browser
```

## Output (`results/`)

- `table1_model_comparison.csv`: NDCG@10, Precision@10, flood exposure and time
- `fig2_blockchain.png`: (a) storage; (b) the tampering attack
- `fig3_ndcg.png`, `fig4_flood_exposure.png`, `fig5_time.png`, `fig6_alpha_sensitivity.png`
- `results.json`: every number in one file

## Sample results (seed 42)

| Model | NDCG@10 | High-risk in top-10 | Time, 600 buyers |
|---|---|---|---|
| Proposed | 0.414 | 0.00% | about 130 ms |
| Content-based only | 0.208 | 0.40% | about 105 ms |
| CF hybrid (ALS + content) | 0.103 | 0.31% | about 4,100 ms |

Blockchain test: 75 tampered listings, all 75 detected, 0 false alarms. Without verification, 85.7% of buyers would have been shown at least one tampered home. With verification, 0% were.

## Important notes

- **The data is synthetic.** The listings, flood indicators and amenities are simulated, so these numbers won't match the paper exactly. Timings also depend on the computer.
- **The ground truth overlaps with the model.** The buyers' "true satisfaction" uses the same flood, sustainability and proximity ideas as the proposed model, which favours the proposed model. If you report these results, say this, or use real listings and real buyer feedback.
- **The blockchain is a Python simulation.** It models a permissioned ledger with authorised validators: RERA-Telangana, GHMC and Registrar. To deploy on a real chain, write the hashes to Hyperledger Fabric or to an Ethereum test network such as Ganache with a Solidity contract.
- **Real data sources** you could use: listings scraped from property portals, elevation from SRTM/Bhuvan, lakes and nalas from GHMC/HMDA maps, flood history from news reports or the October 2020 flood records, and amenities from OpenStreetMap.
