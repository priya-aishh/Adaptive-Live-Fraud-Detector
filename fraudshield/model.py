"""Versioned supervised model and explicit shadow decision policy."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from math import log1p
from .features import FEATURE_NAMES, feature_vector

POLICY_VERSION = "shadow-policy-v5"


def risk_index(raw: float, challenge_anchor: float, fraud_anchor: float) -> float:
    """Monotone policy index: 80 starts challenge, 90 starts potential fraud.

    This is an index for action bands, not a calibrated fraud probability.
    """
    if raw < challenge_anchor:
        return .8 * raw / max(challenge_anchor, 1e-9)
    if raw < fraud_anchor:
        return .8 + .1 * (raw - challenge_anchor) / max(fraud_anchor - challenge_anchor, 1e-9)
    return .9 + .1 * (raw - fraud_anchor) / max(1 - fraud_anchor, 1e-9)


class ModelBundle:
    def __init__(self, directory: str | Path):
        directory = Path(directory)
        metadata_path = directory / "metadata.json"
        model_path = directory / "xgboost.json"
        if not metadata_path.exists() or not model_path.exists():
            raise FileNotFoundError("approved model bundle missing; run `python3 scripts/train.py --demo` first")
        self.metadata = json.loads(metadata_path.read_text())
        if self.metadata.get("feature_names") != FEATURE_NAMES:
            raise ValueError("model feature contract does not match runtime")
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if digest != self.metadata.get("sha256"):
            raise ValueError("model artifact hash mismatch")
        import xgboost as xgb
        self.booster = xgb.Booster()
        self.booster.load_model(str(model_path))
        isolation_path = directory / "isolation.joblib"
        if hashlib.sha256(isolation_path.read_bytes()).hexdigest() != self.metadata.get("isolation_sha256"):
            raise ValueError("anomaly artifact hash mismatch")
        import joblib
        self.isolation = joblib.load(isolation_path)
        self.version = self.metadata["version"]

    def probability(self, features: dict[str, float]) -> float:
        import numpy as np
        import xgboost as xgb
        matrix = xgb.DMatrix(np.array([feature_vector(features)], dtype=float), feature_names=FEATURE_NAMES)
        raw = float(self.booster.predict(matrix)[0])
        calibration = self.metadata.get("calibration")
        if calibration:
            return float(np.interp(raw, calibration["x"], calibration["y"]))
        return max(0.0, min(1.0, raw))

    def anomaly(self, features: dict[str, float]) -> float:
        import numpy as np
        values = feature_vector(features)
        if self.metadata.get("kind") == "sparkov_synthetic_proxy":
            values[FEATURE_NAMES.index("device_seen_before")] = 0.0
            values[FEATURE_NAMES.index("device_observed")] = 0.0
        raw = -float(self.isolation.decision_function(np.array([values]))[0])
        lo, hi = self.metadata["isolation_scale"]
        return max(0.0, min(1.0, (raw - lo) / max(1e-9, hi-lo)))

    def contributions(self, features: dict[str, float]) -> list[dict]:
        """TreeSHAP log-odds contributions for the supervised model, not causal effects."""
        import numpy as np
        import xgboost as xgb
        matrix = xgb.DMatrix(np.array([feature_vector(features)], dtype=float), feature_names=FEATURE_NAMES)
        values = self.booster.predict(matrix, pred_contribs=True)[0][:-1]
        order = np.argsort(np.abs(values))[::-1][:5]
        return [{"feature": FEATURE_NAMES[i], "value": round(float(features[FEATURE_NAMES[i]]), 4),
                 "log_odds_contribution": round(float(values[i]), 4)} for i in order]


def anomaly_signal(f: dict[str, float]) -> float:
    """Documented behavioural signal; it is not a fraud probability."""
    mature = min(f["card_history_count"], 5) / 5
    return min(1.0, 0.30 * min(f["prior_10m_count"], 5) / 5
               + 0.32 * min(max(0, f["amount_to_customer_p90"] - 1), 5) / 5 * mature
               + 0.24 * min(f["distance_from_last_km"], 500) / 500 * mature
               + 0.14 * f["device_observed"] * (1 - f["device_seen_before"]) * mature)


def triggered_rules(f: dict[str, float], simulated_profile=False) -> list[str]:
    rules = []
    if f["prior_10m_count"] >= 4:
        rules.append("R01 rapid card activity")
        if f["amount_log"] <= log1p(20):
            rules.append("R05 rapid low-value attempts")
    if simulated_profile and f["prior_10m_count"] >= 2 and f["amount_log"] <= log1p(20):
        rules.append("R06 repeated low-value attempts")
    if f["card_history_count"] >= 5 and f["amount_to_customer_p90"] >= 4 and f["amount_to_category_median"] >= 4:
        rules.append("R02 amount exceeds personal and category baselines")
    if f["distance_from_last_km"] >= 500 and f["minutes_since_last"] < 60:
        rules.append("R03 improbable location change")
    if f["device_observed"] and f["card_history_count"] >= 2 and not f["device_seen_before"] and f["prior_1h_count"] >= 2:
        rules.append("R04 new device with activity")
    return rules


def decide(features: dict[str, float], model: ModelBundle, graph_cross_cards: int = 0,
           policy_profile: str = "sparkov_proxy") -> dict:
    if policy_profile not in ("sparkov_proxy", "synthetic_demo"):
        raise ValueError("unknown policy profile")
    probability = model.probability(features)
    anomaly = model.anomaly(features)
    behaviour = anomaly_signal(features)
    rules = triggered_rules(features, policy_profile == "synthetic_demo")
    if graph_cross_cards and features["device_observed"]:
        rules.append("G01 device shared across cards")
    graph = min(1.0, graph_cross_cards / 2) if features["device_observed"] else 0.0
    risk = min(1.0, 0.72 * probability + 0.10 * anomaly + 0.08 * behaviour + 0.10 * graph + 0.12 * min(len(rules), 2))
    anchors = model.metadata.get("policy_thresholds", {"challenge": 0.35, "decline": 0.75})
    score = risk_index(risk, anchors["challenge"], anchors["decline"])
    thresholds = {"challenge": .8, "decline": .9}
    recommendation = "approve" if score < .8 else "challenge" if score < .9 else "decline"
    if any(r.startswith(("R05", "R06")) for r in rules) and recommendation == "approve":
        recommendation = "challenge"
        score = .8
    if policy_profile == "synthetic_demo" and not rules and recommendation != "approve":
        # Synthetic domain mismatch: require a second saved signal before alerting.
        recommendation = "approve"
        score = min(score, .7999)
    contributions = model.contributions(features)
    return {
        "risk_score": round(score, 4), "raw_risk": round(risk, 4), "risk_scale": "policy_index_not_probability",
        "model_probability": round(probability, 4),
        "anomaly_signal": round(anomaly, 4), "behaviour_signal": round(behaviour, 4),
        "graph_signal": round(graph, 4), "graph_cross_cards": graph_cross_cards, "rules": rules,
        "recommendation": recommendation, "model_version": model.version,
        "policy_version": POLICY_VERSION + ("-synthetic-profile" if policy_profile == "synthetic_demo" else ""),
        "policy_profile": policy_profile, "policy_thresholds": thresholds,
        "reason_features": [c["feature"] for c in contributions],
        "model_contributions": contributions,
        "shadow": True,
    }
