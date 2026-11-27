"""SQLite event, decision, truth, feedback and audit store for the local demo."""
import json
import os
import sqlite3
import threading
from pathlib import Path


class Store:
    def __init__(self, path):
        self.path = Path(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, run_id TEXT NOT NULL,
          transaction_id TEXT NOT NULL, ts TEXT NOT NULL, card_id TEXT NOT NULL,
          payload TEXT NOT NULL, features TEXT NOT NULL, decision TEXT NOT NULL,
          UNIQUE(run_id, transaction_id));
        CREATE TABLE IF NOT EXISTS truth(event_id INTEGER PRIMARY KEY, label INTEGER NOT NULL,
          scenario TEXT NOT NULL, FOREIGN KEY(event_id) REFERENCES events(id));
        CREATE TABLE IF NOT EXISTS pending_truth(run_id TEXT NOT NULL, transaction_id TEXT NOT NULL,
          label INTEGER NOT NULL, scenario TEXT NOT NULL, PRIMARY KEY(run_id, transaction_id));
        CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY, event_id INTEGER NOT NULL,
          outcome TEXT NOT NULL, note TEXT NOT NULL, actor TEXT NOT NULL, created_at TEXT NOT NULL,
          FOREIGN KEY(event_id) REFERENCES events(id));
        CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, action TEXT NOT NULL,
          actor TEXT NOT NULL, detail TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS explanations(event_id INTEGER PRIMARY KEY, response TEXT NOT NULL,
          created_at TEXT NOT NULL, FOREIGN KEY(event_id) REFERENCES events(id));
        CREATE TABLE IF NOT EXISTS memory_proposals(id INTEGER PRIMARY KEY, response TEXT NOT NULL,
          status TEXT NOT NULL, actor TEXT NOT NULL, created_at TEXT NOT NULL);
        """)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(feedback)")}
        if "finalized" not in cols:
            self.db.execute("ALTER TABLE feedback ADD COLUMN finalized INTEGER NOT NULL DEFAULT 0")
        self.db.commit()

    def get(self, run_id, transaction_id):
        with self.lock:
            row = self.db.execute("SELECT * FROM events WHERE run_id=? AND transaction_id=?", (run_id, transaction_id)).fetchone()
            return self._event(row) if row else None

    def history(self, run_id, card_id, ts):
        with self.lock:
            rows = self.db.execute("SELECT payload FROM events WHERE run_id=? AND card_id=? AND ts<? ORDER BY ts,id", (run_id, card_id, ts)).fetchall()
            return [json.loads(r[0]) for r in rows]

    def prior_sector_mean(self, run_id, category, ts):
        """Observed category mean from earlier events in this run only."""
        with self.lock:
            row = self.db.execute(
                "SELECT COUNT(*) AS n, AVG(json_extract(payload, '$.amount')) AS mean "
                "FROM events WHERE run_id=? AND ts<? "
                "AND COALESCE(json_extract(payload, '$.merchant_category'), 'unknown')=?",
                (run_id, ts, category),
            ).fetchone()
            return (round(row["mean"], 2) if row["n"] else None, row["n"])

    def graph_cross_cards(self, run_id, transaction):
        """Count prior distinct cards sharing this device within the same run."""
        if transaction["device_id"] == "unavailable":
            return 0
        with self.lock:
            rows = self.db.execute("SELECT card_id,payload FROM events WHERE run_id=? AND ts<?",
                (run_id, transaction["ts"])).fetchall()
            return len({r["card_id"] for r in rows if r["card_id"] != transaction["card_id"]
                        and json.loads(r["payload"])["device_id"] == transaction["device_id"]})

    def put(self, run_id, transaction, features, decision, label=None, scenario=""):
        with self.lock:
            existing = self.get(run_id, transaction["transaction_id"])
            if existing:
                return existing, False
            cur = self.db.execute("INSERT INTO events(run_id,transaction_id,ts,card_id,payload,features,decision) VALUES(?,?,?,?,?,?,?)",
                (run_id, transaction["transaction_id"], transaction["ts"], transaction["card_id"], json.dumps(transaction), json.dumps(features), json.dumps(decision)))
            if label is not None:
                self.db.execute("INSERT INTO truth(event_id,label,scenario) VALUES(?,?,?)", (cur.lastrowid, int(label), scenario))
            else:
                pending = self.db.execute("SELECT label,scenario FROM pending_truth WHERE run_id=? AND transaction_id=?",
                    (run_id, transaction["transaction_id"])).fetchone()
                if pending:
                    self.db.execute("INSERT INTO truth(event_id,label,scenario) VALUES(?,?,?)", (cur.lastrowid, pending["label"], pending["scenario"]))
                    self.db.execute("DELETE FROM pending_truth WHERE run_id=? AND transaction_id=?", (run_id, transaction["transaction_id"]))
            self.db.commit()
            return self.get(run_id, transaction["transaction_id"]), True

    def attach_truth(self, run_id, transaction_id, label, scenario):
        if label not in (0, 1):
            raise ValueError("invalid label")
        with self.lock:
            row = self.db.execute("SELECT id FROM events WHERE run_id=? AND transaction_id=?", (run_id, transaction_id)).fetchone()
            if row:
                self.db.execute("INSERT INTO truth(event_id,label,scenario) VALUES(?,?,?) ON CONFLICT(event_id) DO UPDATE SET label=excluded.label, scenario=excluded.scenario",
                    (row["id"], label, scenario))
            else:
                self.db.execute("INSERT INTO pending_truth(run_id,transaction_id,label,scenario) VALUES(?,?,?,?) ON CONFLICT(run_id,transaction_id) DO UPDATE SET label=excluded.label, scenario=excluded.scenario",
                    (run_id, transaction_id, label, scenario))
            self.db.commit()

    @staticmethod
    def _event(row):
        result = dict(row)
        for key in ("payload", "features", "decision"):
            result[key] = json.loads(result[key])
        return result

    def events(self, run_id=None, limit=200):
        with self.lock:
            sql = "SELECT e.*,t.label,t.scenario FROM events e LEFT JOIN truth t ON e.id=t.event_id"
            args = []
            if run_id:
                sql += " WHERE e.run_id=?"
                args.append(run_id)
            sql += " ORDER BY e.id DESC LIMIT ?"
            args.append(limit)
            return [self._event(r) for r in self.db.execute(sql, args).fetchall()]

    def feedback(self, event_id, outcome, note, actor, now, finalized=False):
        with self.lock:
            row = self.db.execute("SELECT id FROM events WHERE id=?", (event_id,)).fetchone()
            if not row:
                raise ValueError("transaction not found")
            cur = self.db.execute("INSERT INTO feedback(event_id,outcome,note,actor,created_at,finalized) VALUES(?,?,?,?,?,?)",
                (event_id, outcome, note, actor, now, int(finalized)))
            self.db.execute("INSERT INTO audit(action,actor,detail,created_at) VALUES(?,?,?,?)",
                ("feedback", actor, json.dumps({"event_id": event_id, "outcome": outcome, "feedback_id": cur.lastrowid}), now))
            self.db.commit()
            return cur.lastrowid

    def feedback_for(self, event_id):
        with self.lock:
            return [dict(r) for r in self.db.execute("SELECT * FROM feedback WHERE event_id=? ORDER BY id DESC", (event_id,))]

    def event_by_id(self, event_id):
        with self.lock:
            row = self.db.execute("SELECT e.*,t.label,t.scenario FROM events e LEFT JOIN truth t ON e.id=t.event_id WHERE e.id=?", (event_id,)).fetchone()
            return self._event(row) if row else None

    def explanation_for(self, event_id):
        with self.lock:
            row = self.db.execute("SELECT response FROM explanations WHERE event_id=?", (event_id,)).fetchone()
            return json.loads(row[0]) if row else None

    def save_explanation(self, event_id, response, now):
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO explanations(event_id,response,created_at) VALUES(?,?,?)",
                            (event_id, json.dumps(response), now))
            self.db.commit()

    def disagreement_cases(self):
        with self.lock:
            rows = self.db.execute("""SELECT f.id AS feedback_id,f.event_id,f.outcome,f.note,f.created_at,e.features,e.decision FROM feedback f
                JOIN events e ON e.id=f.event_id WHERE f.finalized=1
                AND f.outcome IN ('confirmed_fraud','legitimate') ORDER BY f.id DESC LIMIT 500""").fetchall()
        cases = []
        seen = set()
        for row in rows:
            if row["event_id"] in seen:
                continue
            seen.add(row["event_id"])
            decision = json.loads(row["decision"])
            false_negative = row["outcome"] == "confirmed_fraud" and decision["recommendation"] == "approve"
            false_positive = row["outcome"] == "legitimate" and decision["recommendation"] != "approve"
            if false_negative or false_positive:
                cases.append({"type": "false_negative" if false_negative else "false_positive",
                              "feedback_id": row["feedback_id"], "event_id": row["event_id"],
                              "reviewed_at": row["created_at"],
                              "investigator_reason": row["note"][:500],
                              "features": json.loads(row["features"]),
                              "recommendation": decision["recommendation"],
                              "model_version": decision["model_version"]})
        return cases

    def save_proposal(self, response, actor, now):
        with self.lock:
            cur = self.db.execute("INSERT INTO memory_proposals(response,status,actor,created_at) VALUES(?,?,?,?)",
                                  (json.dumps(response), "proposed", actor, now))
            self.db.execute("INSERT INTO audit(action,actor,detail,created_at) VALUES(?,?,?,?)",
                            ("memory_proposal", actor, json.dumps({"proposal_id": cur.lastrowid}), now))
            self.db.commit()
            self._write_proposal_report(cur.lastrowid)
            return cur.lastrowid

    def _write_proposal_report(self, proposal_id):
        """Write a key-free, local review artifact; never an executable model change."""
        row = self.db.execute("SELECT * FROM memory_proposals WHERE id=?", (proposal_id,)).fetchone()
        response = json.loads(row["response"])
        def safe(value):
            return str(value or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\r", " ").replace("\n", " ")
        lines = [f"# FraudShield improvement proposal {proposal_id}", "",
                 f"Status: {safe(row['status'])}  ", f"Created: {safe(row['created_at'])}  ",
                 f"Model used: {safe(response.get('model'))}  ",
                 f"Source feedback IDs: {', '.join(str(int(x)) for x in response.get('feedback_ids', []))}", "",
                 "## Hypothesis", safe(response.get("hypothesis")), "",
                 "## Proposed change", safe(response.get("proposed_change")), "",
                 "## Evaluation plan", safe(response.get("evaluation_plan")), "",
                 "## Risks", safe(response.get("risks")), "",
                 "This is a review proposal. It does not retrain, modify, or release the live model.", ""]
        directory = self.path.parent / "reports"
        directory.mkdir(mode=0o700, exist_ok=True)
        output = directory / f"memory-proposal-{proposal_id}.md"
        temporary = directory / f".memory-proposal-{proposal_id}.tmp"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as target:
            target.write("\n".join(lines))
        temporary.replace(output)

    def proposals(self):
        with self.lock:
            return [{**dict(r), "response": json.loads(r["response"])} for r in
                    self.db.execute("SELECT * FROM memory_proposals ORDER BY id DESC LIMIT 50")]

    def review_proposal(self, proposal_id, status, actor, now):
        if status not in ("approved_for_offline_test", "rejected"):
            raise ValueError("invalid proposal status")
        with self.lock:
            cur = self.db.execute("UPDATE memory_proposals SET status=?,actor=? WHERE id=? AND status='proposed'",
                                  (status, actor, proposal_id))
            if cur.rowcount != 1:
                raise ValueError("proposal not found or already reviewed")
            self.db.execute("INSERT INTO audit(action,actor,detail,created_at) VALUES(?,?,?,?)",
                            ("memory_review", actor, json.dumps({"proposal_id": proposal_id, "status": status}), now))
            self.db.commit()
            self._write_proposal_report(proposal_id)

    def summary(self, run_id=None):
        rows = self.events(run_id, 100000)
        n = len(rows)
        alerted = [r for r in rows if r["decision"]["recommendation"] != "approve"]
        known = [r for r in rows if r["label"] is not None]
        tp = sum(r["label"] == 1 for r in alerted if r["label"] is not None)
        fp = sum(r["label"] == 0 for r in alerted if r["label"] is not None)
        fn = sum(r["label"] == 1 and r["decision"]["recommendation"] == "approve" for r in known)
        return {"transactions": n, "alerts": len(alerted), "alert_rate": round(len(alerted)/n, 4) if n else 0,
                "flagged_value": round(sum(r["payload"]["amount"] for r in alerted), 2),
                "truth_available": len(known), "tp": tp, "fp": fp, "fn": fn,
                "precision": round(tp/(tp+fp), 4) if tp+fp else None,
                "recall": round(tp/(tp+fn), 4) if tp+fn else None}
