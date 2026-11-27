"""Validated, idempotent shadow scoring and human feedback."""
from datetime import datetime, timezone
from math import isfinite
from .features import build_features, parse_time
from .model import decide


def validate(tx):
    allowed = {"transaction_id", "ts", "card_id", "amount", "merchant", "device_id", "lat", "lon", "channel"}
    if not allowed.issubset(tx) or set(tx) - allowed - {"merchant_category"}:
        raise ValueError("transaction fields invalid; labels and scenario fields cannot enter scoring")
    for key in ("transaction_id", "card_id", "merchant", "device_id", "channel"):
        if not isinstance(tx[key], str) or not 1 <= len(tx[key]) <= 100:
            raise ValueError(f"invalid {key}")
    if "merchant_category" in tx and (not isinstance(tx["merchant_category"], str) or len(tx["merchant_category"]) > 100):
        raise ValueError("invalid merchant_category")
    parse_time(tx["ts"])
    for key in ("amount", "lat", "lon"):
        if isinstance(tx[key], bool) or not isinstance(tx[key], (int, float)) or not isfinite(tx[key]):
            raise ValueError(f"invalid {key}")
    if not 0 < tx["amount"] <= 1000000 or not -90 <= tx["lat"] <= 90 or not -180 <= tx["lon"] <= 180:
        raise ValueError("amount or location out of range")


class Service:
    def __init__(self, store, model):
        self.store, self.model = store, model

    def score(self, tx, run_id, label=None, scenario="", history_override=None,
              policy_profile="sparkov_proxy"):
        validate(tx)
        if not run_id or len(run_id) > 100:
            raise ValueError("invalid run id")
        if label is not None and label not in (0, 1):
            raise ValueError("invalid ground truth")
        with self.store.lock:
            old = self.store.get(run_id, tx["transaction_id"])
            if old:
                if old["payload"] != tx:
                    raise ValueError("transaction id reused with different payload")
                return old, False
            history = self.store.history(run_id, tx["card_id"], tx["ts"]) if history_override is None else history_override
            if history_override is not None and any(
                prior["card_id"] != tx["card_id"] or prior["ts"] >= tx["ts"]
                for prior in history
            ):
                raise ValueError("historical replay context must be prior activity for this card")
            features = build_features(tx, history)
            sector_mean, sector_count = self.store.prior_sector_mean(
                run_id, tx.get("merchant_category", "unknown"), tx["ts"])
            features["run_sector_prior_mean_amount"] = sector_mean
            features["run_sector_prior_count"] = sector_count
            decision = decide(features, self.model, self.store.graph_cross_cards(run_id, tx), policy_profile)
            return self.store.put(run_id, tx, features, decision, label, scenario)

    def feedback(self, event_id, outcome, note, actor, finalized=False):
        if outcome not in ("confirmed_fraud", "legitimate", "needs_review"):
            raise ValueError("invalid outcome")
        if not isinstance(note, str) or len(note) > 1000:
            raise ValueError("invalid note")
        if not isinstance(finalized, bool) or (finalized and outcome == "needs_review"):
            raise ValueError("finalized feedback requires a fraud or legitimate outcome")
        return self.store.feedback(int(event_id), outcome, note, actor, datetime.now(timezone.utc).isoformat(), finalized)
