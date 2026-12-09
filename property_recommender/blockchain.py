"""Algorithm 3 - Off-chain storage + on-chain SHA-256 hashes on a permissioned ledger.

Raw listing records live in a content-addressed off-chain store. Only their
SHA-256 digests (and ranking-output digests) are written to the chain. A
verification "smart contract" recomputes each record's hash and flags any
mismatch as tampered.
"""
import hashlib
import json
import time

HASH_FIELDS = ["property_id", "locality", "lat", "lon", "bhk", "area_sqft",
               "price_lakhs", "elevation_m", "dist_water_km", "flood_events_10y",
               "energy_rating", "green_cover_pct", "rainwater_harvesting", "solar_panels"]


def sha256(obj):
    data = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(data).hexdigest()


def record_of(row):
    return {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in HASH_FIELDS}


class Block:
    def __init__(self, index, payload, prev_hash, validator):
        self.index = index
        self.timestamp = time.time()
        self.payload = payload          # dict: kind -> data
        self.prev_hash = prev_hash
        self.validator = validator
        self.hash = self.compute_hash()

    def compute_hash(self):
        return sha256({"i": self.index, "t": self.timestamp, "p": self.payload,
                       "prev": self.prev_hash, "v": self.validator})


class PermissionedLedger:
    """Append-only chain; only authorised validators may add blocks."""

    def __init__(self, validators=("RERA-Telangana", "GHMC", "Registrar")):
        self.validators = set(validators)
        self.chain = [Block(0, {"kind": "genesis"}, "0" * 64, "system")]
        self.property_hash = {}   # property_id -> on-chain hash (index for lookup)

    def add_block(self, payload, validator):
        if validator not in self.validators:
            raise PermissionError(f"{validator} is not an authorised validator")
        blk = Block(len(self.chain), payload, self.chain[-1].hash, validator)
        self.chain.append(blk)
        return blk

    def register_properties(self, records, validator="RERA-Telangana", batch=250):
        """Write property hashes in batches (one block per batch)."""
        items = [(r["property_id"], sha256(r)) for r in records]
        for s in range(0, len(items), batch):
            chunk = dict(items[s:s + batch])
            self.add_block({"kind": "property_hashes", "hashes": chunk}, validator)
            self.property_hash.update(chunk)

    def log_recommendation(self, buyer_id, property_ids, validator="Registrar"):
        digest = sha256({"buyer": buyer_id, "top": list(property_ids)})
        self.add_block({"kind": "recommendation", "buyer": buyer_id, "digest": digest}, validator)
        return digest

    def chain_is_valid(self):
        for prev, cur in zip(self.chain, self.chain[1:]):
            if cur.prev_hash != prev.hash or cur.hash != cur.compute_hash():
                return False
        return True

    def verify_record(self, record):
        """Smart-contract check: recompute h'_p and compare with on-chain h_p."""
        on_chain = self.property_hash.get(record["property_id"])
        return on_chain is not None and on_chain == sha256(record)

    def storage_bytes(self):
        return sum(len(json.dumps(b.payload)) + 64 * 2 for b in self.chain)


class OffChainStore:
    """Content-addressed store: key = SHA-256 of the record (like IPFS CIDs)."""

    def __init__(self):
        self.by_cid = {}
        self.cid_of = {}

    def put(self, record):
        cid = sha256(record)
        self.by_cid[cid] = dict(record)
        self.cid_of[record["property_id"]] = cid
        return cid

    def get(self, property_id):
        return self.by_cid[self.cid_of[property_id]]

    def tamper(self, property_id, **changes):
        """Simulate a broker/operator silently editing a stored record."""
        self.by_cid[self.cid_of[property_id]].update(changes)

    def size_bytes(self):
        return sum(len(json.dumps(r)) for r in self.by_cid.values())
