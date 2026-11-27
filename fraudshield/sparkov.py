"""Sparkov CSV adapter. Never send names, addresses, or raw card numbers to scoring."""
import csv
import hashlib
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

REQUIRED = {"trans_date_trans_time", "cc_num", "merchant", "category", "amt",
            "trans_num", "merch_lat", "merch_long", "is_fraud"}


def rows(path: str | Path):
    with open(path, newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError(f"Sparkov schema missing: {sorted(REQUIRED - set(reader.fieldnames or []))}")
        for raw in reader:
            if raw["trans_date_trans_time"] == "trans_date_trans_time":
                continue  # external sort may retain the source header at the end
            # cc_num in Sparkov is simulated, but the adapter still tokenizes it.
            card = hashlib.sha256(("sparkov-v1:" + raw["cc_num"]).encode()).hexdigest()[:20]
            stamp = datetime.fromisoformat(raw["trans_date_trans_time"]).replace(tzinfo=timezone.utc)
            tx = {"transaction_id": raw["trans_num"], "ts": stamp.isoformat(),
                  "card_id": card, "amount": float(raw["amt"]), "merchant": raw["merchant"],
                  "merchant_category": raw["category"], "device_id": "unavailable",
                  "lat": float(raw["merch_lat"]), "lon": float(raw["merch_long"]),
                  "channel": "unknown"}
            yield tx, int(raw["is_fraud"])


def replay_window(train_path: str | Path, test_path: str | Path, start_index=1600, count=300):
    """Yield a selected held-out slice with the same past-only context as training.

    This is a presentation slice, not an unbiased evaluation cohort. The source
    files must be chronologically sorted, as recorded in the model manifest.
    """
    if start_index < 0 or count < 1:
        raise ValueError("invalid Sparkov replay window")
    state = defaultdict(lambda: deque(maxlen=30))
    pending = []
    previous = None

    def advance(tx):
        nonlocal previous
        if previous and tx["ts"] < previous:
            raise ValueError("Sparkov replay files must be chronological")
        if previous and tx["ts"] != previous:
            for prior in pending:
                state[prior["card_id"]].append(prior)
            pending.clear()
        previous = tx["ts"]

    for tx, _ in rows(train_path):
        advance(tx)
        pending.append(tx)
    emitted = 0
    for index, (tx, label) in enumerate(rows(test_path)):
        advance(tx)
        if index >= start_index:
            yield tx, label, list(state[tx["card_id"]])
            emitted += 1
            if emitted >= count:
                return
        pending.append(tx)
    if emitted == 0:
        raise ValueError("Sparkov replay window is outside the held-out file")
