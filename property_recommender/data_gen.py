"""Generate synthetic Hyderabad property listings, amenities and buyer profiles.

Outputs (in ./data):
    properties.csv  - 1,500 listings
    amenities.csv   - schools, hospitals, metro, IT hubs, markets, parks
    buyers.csv      - 600 buyer preference profiles
"""
import os
import numpy as np
import pandas as pd

SEED = 42
N_PROPERTIES = 1500
N_BUYERS = 600
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# (locality, lat, lon, base price per sqft in Rs, flood-prone factor 0..1)
LOCALITIES = [
    ("Gachibowli", 17.4401, 78.3489, 8500, 0.25),
    ("HITEC City", 17.4474, 78.3762, 9500, 0.20),
    ("Financial District", 17.4126, 78.3400, 9000, 0.15),
    ("Kondapur", 17.4690, 78.3640, 8000, 0.30),
    ("Madhapur", 17.4483, 78.3915, 9200, 0.35),
    ("Kukatpally", 17.4849, 78.4138, 6500, 0.45),
    ("Miyapur", 17.4968, 78.3614, 5800, 0.40),
    ("Banjara Hills", 17.4156, 78.4347, 12000, 0.20),
    ("Jubilee Hills", 17.4326, 78.4071, 13000, 0.15),
    ("Ameerpet", 17.4375, 78.4482, 7500, 0.50),
    ("Begumpet", 17.4440, 78.4620, 7800, 0.55),
    ("Secunderabad", 17.4399, 78.4983, 6800, 0.50),
    ("Uppal", 17.4058, 78.5591, 5200, 0.60),
    ("LB Nagar", 17.3457, 78.5522, 5000, 0.75),
    ("Dilsukhnagar", 17.3688, 78.5247, 5500, 0.70),
    ("Malakpet", 17.3725, 78.5000, 5000, 0.80),
    ("Tolichowki", 17.3990, 78.4150, 6000, 0.65),
    ("Mehdipatnam", 17.3959, 78.4331, 6200, 0.60),
    ("Manikonda", 17.4050, 78.3860, 6800, 0.45),
    ("Narsingi", 17.3860, 78.3570, 7000, 0.30),
    ("Kokapet", 17.3920, 78.3260, 8200, 0.20),
    ("Tellapur", 17.4630, 78.2850, 6000, 0.25),
    ("Kompally", 17.5360, 78.4870, 5300, 0.35),
    ("Shamshabad", 17.2543, 78.4011, 4500, 0.30),
]

AMENITY_TYPES = ["school", "hospital", "metro", "it_hub", "market", "park"]


def make_amenities(rng):
    rows = []
    lat0, lon0 = 17.40, 78.45
    for a_type in AMENITY_TYPES:
        n = 12 if a_type == "it_hub" else 40
        for i in range(n):
            if a_type == "it_hub":  # IT hubs cluster in the west
                lat = rng.normal(17.44, 0.03)
                lon = rng.normal(78.36, 0.03)
            else:
                lat = rng.normal(lat0, 0.07)
                lon = rng.normal(lon0, 0.08)
            rows.append({"amenity_id": f"{a_type}_{i}", "type": a_type,
                         "lat": round(lat, 5), "lon": round(lon, 5)})
    return pd.DataFrame(rows)


def make_properties(rng):
    rows = []
    for pid in range(N_PROPERTIES):
        loc, lat, lon, ppsf, flood_f = LOCALITIES[rng.integers(len(LOCALITIES))]
        bhk = int(rng.choice([1, 2, 3, 4], p=[0.15, 0.40, 0.35, 0.10]))
        area = int(rng.normal(450 + 450 * bhk, 120))
        area = max(area, 400)
        price = area * ppsf * rng.uniform(0.85, 1.2) / 1e5  # in lakhs

        # Flood indicators (higher = riskier, except elevation)
        elevation = rng.normal(575 - 90 * flood_f, 8)              # metres
        dist_water = max(0.05, rng.gamma(2, 1.5 * (1.0 - flood_f) + 0.05))  # km to lake/nala
        inundations = rng.poisson(8 * flood_f ** 2)                  # floods in last 10 yrs

        # Sustainability indicators
        energy = int(rng.integers(1, 6))                    # star rating 1-5
        green = float(np.clip(rng.normal(25, 12), 0, 70))   # % green cover
        rainwater = int(rng.random() < 0.55)
        solar = int(rng.random() < 0.35)

        rows.append({
            "property_id": f"P{pid:04d}",
            "locality": loc,
            "lat": round(lat + rng.normal(0, 0.008), 5),
            "lon": round(lon + rng.normal(0, 0.008), 5),
            "bhk": bhk,
            "area_sqft": area,
            "price_lakhs": round(price, 2),
            "elevation_m": round(elevation, 1),
            "dist_water_km": round(dist_water, 3),
            "flood_events_10y": int(inundations),
            "energy_rating": energy,
            "green_cover_pct": round(green, 1),
            "rainwater_harvesting": rainwater,
            "solar_panels": solar,
        })
    return pd.DataFrame(rows)


def make_buyers(rng):
    rows = []
    for bid in range(N_BUYERS):
        bhk = int(rng.choice([1, 2, 3, 4], p=[0.15, 0.40, 0.35, 0.10]))
        budget = float(np.clip(rng.normal(40 + 35 * bhk, 25), 25, 300))
        w = rng.dirichlet([2, 2, 2])  # flood / sustainability / proximity importance
        rows.append({
            "buyer_id": f"B{bid:03d}",
            "budget_lakhs": round(budget, 1),
            "pref_bhk": bhk,
            "pref_area_sqft": int(450 + 450 * bhk),
            "w_flood": round(w[0], 3),
            "w_sustain": round(w[1], 3),
            "w_proximity": round(w[2], 3),
        })
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    os.makedirs(DATA_DIR, exist_ok=True)
    amen = make_amenities(rng)
    props = make_properties(rng)
    buyers = make_buyers(rng)
    amen.to_csv(os.path.join(DATA_DIR, "amenities.csv"), index=False)
    props.to_csv(os.path.join(DATA_DIR, "properties.csv"), index=False)
    buyers.to_csv(os.path.join(DATA_DIR, "buyers.csv"), index=False)
    print(f"Saved {len(props)} properties, {len(amen)} amenities, {len(buyers)} buyers to {DATA_DIR}")


if __name__ == "__main__":
    main()
