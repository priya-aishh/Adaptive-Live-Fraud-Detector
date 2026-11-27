"""Past-only features shared by training and live scoring."""

from __future__ import annotations

from datetime import datetime, timezone
from math import asin, cos, log1p, radians, sin, sqrt
from statistics import median
from functools import lru_cache

FEATURE_NAMES = [
    "amount_log", "hour_sin", "hour_cos", "prior_10m_count",
    "prior_1h_count", "prior_24h_amount", "amount_to_prior_mean",
    "merchant_seen_before", "device_seen_before", "distance_from_last_km",
    "minutes_since_last", "card_history_count", "amount_to_customer_p90",
    "amount_to_category_median", "category_seen_before", "customer_hour_familiarity",
    "device_observed",
]


@lru_cache(maxsize=100000)
def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include a timezone")
    return parsed.astimezone(timezone.utc)


def distance_km(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> float:
    radius = 6371.0
    lat1, lat2 = radians(a_lat), radians(b_lat)
    dlat, dlon = lat2 - lat1, radians(b_lon - a_lon)
    h = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * radius * asin(min(1.0, sqrt(h)))


def build_features(transaction: dict, history: list[dict]) -> dict[str, float]:
    """Compute only from same-card events strictly earlier than this event time."""
    now = parse_time(transaction["ts"])
    past = [h for h in history if h["card_id"] == transaction["card_id"] and parse_time(h["ts"]) < now]
    past.sort(key=lambda h: (h["ts"], h["transaction_id"]))
    past = past[-30:]  # bounded personal baseline, identical in replay and serving
    w10, w1h, w24h = [], [], []
    for h in past:
        age = (now - parse_time(h["ts"])).total_seconds()
        if age <= 600:
            w10.append(h)
        if age <= 3600:
            w1h.append(h)
        if age <= 86400:
            w24h.append(h)
    amount = float(transaction["amount"])
    prior_mean = sum(float(h["amount"]) for h in past) / len(past) if past else amount
    amounts = sorted(float(h["amount"]) for h in past)
    p90 = amounts[min(len(amounts)-1, int(.9 * len(amounts)))] if amounts else amount
    category = transaction.get("merchant_category", "unknown")
    category_amounts = [float(h["amount"]) for h in past if h.get("merchant_category", "unknown") == category]
    category_median = median(category_amounts) if category_amounts else amount
    hour_bucket = now.hour // 4
    familiar_hour = sum(parse_time(h["ts"]).hour // 4 == hour_bucket for h in past) / len(past) if past else 0.0
    device = transaction.get("device_id", "unavailable")
    device_observed = device != "unavailable"
    last = past[-1] if past else None
    hour = now.hour + now.minute / 60
    return {
        "amount_log": log1p(amount),
        "hour_sin": sin(2 * 3.141592653589793 * hour / 24),
        "hour_cos": cos(2 * 3.141592653589793 * hour / 24),
        "prior_10m_count": float(len(w10)),
        "prior_1h_count": float(len(w1h)),
        "prior_24h_amount": sum(float(h["amount"]) for h in w24h),
        "amount_to_prior_mean": min(30.0, amount / max(1.0, prior_mean)),
        "merchant_seen_before": float(any(h["merchant"] == transaction["merchant"] for h in past)),
        "device_seen_before": float(device_observed and any(h.get("device_id") == device for h in past)),
        "distance_from_last_km": min(20000.0, distance_km(float(last["lat"]), float(last["lon"]), float(transaction["lat"]), float(transaction["lon"]))) if last else 0.0,
        "minutes_since_last": min(10080.0, (now - parse_time(last["ts"])).total_seconds() / 60) if last else 10080.0,
        "card_history_count": float(len(past)),
        "amount_to_customer_p90": min(30.0, amount / max(1.0, p90)),
        "amount_to_category_median": min(30.0, amount / max(1.0, category_median)),
        "category_seen_before": float(bool(category_amounts)),
        "customer_hour_familiarity": familiar_hour,
        "device_observed": float(device_observed),
        # Display context, never included in FEATURE_NAMES or model inference.
        # Null means that no earlier observation supports this baseline.
        "personal_prior_mean_amount": round(prior_mean, 2) if past else None,
        "personal_category_prior_mean_amount": round(sum(category_amounts) / len(category_amounts), 2) if category_amounts else None,
        "personal_category_prior_count": len(category_amounts),
        "personal_prior_p90_amount": round(p90, 2) if past else None,
    }


def feature_vector(features: dict[str, float]) -> list[float]:
    return [float(features[name]) for name in FEATURE_NAMES]
