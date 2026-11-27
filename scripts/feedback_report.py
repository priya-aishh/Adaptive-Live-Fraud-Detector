#!/usr/bin/env python3
"""Governed feedback review export; never changes the active model."""
import argparse
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=str(ROOT / "data" / "demo.sqlite3"))
    p.add_argument("--out", default=str(ROOT / "data" / "feedback_review.json"))
    args = p.parse_args()
    db = sqlite3.connect(args.db)
    db.row_factory = sqlite3.Row
    rows = db.execute("""SELECT f.id feedback_id,f.created_at,f.actor,f.outcome,f.note,f.finalized,
        e.run_id,e.transaction_id,e.features,e.decision,t.label simulator_label
        FROM feedback f JOIN events e ON e.id=f.event_id
        LEFT JOIN truth t ON t.event_id=e.id ORDER BY f.id""").fetchall()
    report = []
    for row in rows:
        item = dict(row)
        item["features"] = json.loads(item["features"])
        item["decision"] = json.loads(item["decision"])
        item["disagreement"] = bool(item["finalized"]) and ((item["outcome"] == "confirmed_fraud" and item["decision"]["recommendation"] == "approve") or (item["outcome"] == "legitimate" and item["decision"]["recommendation"] != "approve"))
        report.append(item)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"status":"review_only_no_model_change","feedback_count":len(report),
        "potential_corrections":sum(x["disagreement"] for x in report),"items":report}, indent=2)+"\n")
    print(f"Wrote {len(report)} feedback records to {args.out}; active model unchanged")


if __name__ == "__main__": main()
