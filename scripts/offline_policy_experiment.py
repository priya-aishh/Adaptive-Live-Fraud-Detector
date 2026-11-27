#!/usr/bin/env python3
"""Run a fixed threshold-sensitivity test after reviewer approval.

This is a synthetic mechanics test. It is not a bank-data model validation or
permission to promote a policy. The candidate change comes from a fixed,
reviewable rule and never from executable LLM output.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fraudshield.model import ModelBundle
from fraudshield.service import Service
from fraudshield.simulator import stream
from fraudshield.store import Store


def counts(rows):
    tp = sum(alert and label == 1 for alert, label in rows)
    fp = sum(alert and label == 0 for alert, label in rows)
    fn = sum(not alert and label == 1 for alert, label in rows)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None}


def evaluate(proposal_id, db_path, rows=500, seed=901):
    source = Store(db_path)
    proposal = next((p for p in source.proposals() if p["id"] == proposal_id), None)
    if proposal is None or proposal["status"] != "approved_for_offline_test":
        source.db.close()
        raise ValueError("proposal must be explicitly approved for offline testing")
    source_ids = set(proposal["response"].get("feedback_ids", []))
    cases = [c for c in source.disagreement_cases() if c["feedback_id"] in source_ids]
    if not cases or {c["feedback_id"] for c in cases} != source_ids:
        source.db.close()
        raise ValueError("approved proposal no longer has eligible finalized feedback")
    fp_count = sum(c["type"] == "false_positive" for c in cases)
    fn_count = sum(c["type"] == "false_negative" for c in cases)
    model = ModelBundle(ROOT / "models")
    old = model.metadata["policy_thresholds"]["challenge"]
    candidate = min(.95, old + .03) if fp_count >= fn_count else max(.05, old - .03)
    with tempfile.TemporaryDirectory() as temp:
        service = Service(Store(Path(temp) / "evaluation.sqlite3"), model)
        incumbent_rows, candidate_rows = [], []
        for tx, label, scenario in stream(seed=seed, count=rows):
            event, _ = service.score(tx, "offline", label, scenario)
            decision = event["decision"]
            old_alert = decision["recommendation"] != "approve"
            new_alert = decision["risk_score"] >= candidate or "R05 rapid low-value attempts" in decision["rules"]
            incumbent_rows.append((old_alert, label))
            candidate_rows.append((new_alert, label))
    baseline = counts(incumbent_rows)
    challenger = counts(candidate_rows)
    report = {"status": "offline_test_only_no_release", "proposal_id": proposal_id,
              "feedback_ids": sorted(source_ids), "feedback_mix": {"false_positive": fp_count, "false_negative": fn_count},
              "scope": "Predefined threshold-sensitivity baseline; does not implement every change in the LLM proposal",
              "dataset": "fresh synthetic simulator seed; not Sparkov or bank validation",
              "seed": seed, "rows": rows, "model_version": model.version,
              "incumbent_challenge_threshold": old, "candidate_challenge_threshold": candidate,
              "incumbent": baseline, "candidate": challenger,
              "candidate_meets_simple_screen": challenger["tp"] >= baseline["tp"] and challenger["fp"] < baseline["fp"],
              "release_allowed": False}
    source.db.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--proposal-id", type=int, required=True)
    parser.add_argument("--db", default=str(ROOT / "data" / "demo.sqlite3"))
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--seed", type=int, default=901)
    parser.add_argument("--out", default=str(ROOT / "data" / "offline_policy_experiment.json"))
    args = parser.parse_args()
    if not 50 <= args.rows <= 5000:
        raise SystemExit("rows must be between 50 and 5000")
    result = evaluate(args.proposal_id, args.db, args.rows, args.seed)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
