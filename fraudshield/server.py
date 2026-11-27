"""Local stakeholder demo API and static dashboard, standard library only."""
import json
import os
import hmac
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from .model import ModelBundle
from .service import Service
from .simulator import stream
from .sparkov import replay_window
from .store import Store
from .llm import explain, memory_proposal, fallback, evidence, MODEL, FALLBACK_MODEL, LLMUnavailable, GeminiRateLimited

ROOT = Path(__file__).resolve().parents[1]


class Demo:
    def __init__(self, db_path=None, model_path=None):
        self.store = Store(db_path or os.environ.get("FRAUDSHIELD_DB_PATH") or ROOT / "data" / "demo.sqlite3")
        self.model = ModelBundle(model_path or ROOT / "models")
        policy_file = Path(model_path or ROOT / "models") / "policy_validation.json"
        self.policy_validation = json.loads(policy_file.read_text()) if policy_file.exists() else None
        self.service = Service(self.store, self.model)
        self.run_id = None
        self.mode = None
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        self.explanation_lock = threading.Lock()
        self.ai_ready = False
        self.ai_message = "Transaction scoring is ready. Open an alert to request Gemini reasoning"

    def validate_ai_key(self, gemini_key):
        if not self.run_id:
            raise ValueError("Start a transaction run before using Gemini")
        if not isinstance(gemini_key, str) or not 20 <= len(gemini_key) <= 256 or any(c.isspace() for c in gemini_key):
            raise ValueError("Enter a valid Gemini API key for this run")
        return gemini_key

    def start(self, count=300, pace=.25, mode="simulation"):
        if mode not in ("simulation", "replay", "sparkov"):
            raise ValueError("invalid demonstration mode")
        train_csv = ROOT / "data" / "processed" / "fraudTrain.sorted.csv"
        test_csv = ROOT / "data" / "processed" / "fraudTest.sorted.csv"
        if mode == "sparkov" and (not train_csv.exists() or not test_csv.exists()):
            raise ValueError("sorted Sparkov files are required for historical replay")
        if self.running:
            raise ValueError("a simulation is already running")
        with self.lock:
            if self.running:
                raise ValueError("a simulation is already running")
            prefix = {"simulation": "DEMO-", "replay": "SYNTHETIC-", "sparkov": "SPARKOV-"}[mode]
            self.run_id = prefix + uuid.uuid4().hex[:8].upper()
            self.mode = mode
            self.running = True
            run_id = self.run_id
            self.ai_ready = False
            self.ai_message = "Scoring needs no Gemini key. Open an alert to request reasoning"
        def work():
            try:
                seed = 99 if mode == "replay" else int(uuid.uuid4().int % 100000)
                if mode == "sparkov":
                    for tx, label, history in replay_window(train_csv, test_csv, count=count):
                        if not self.running:
                            break
                        self.service.score(tx, run_id, label, "curated_sparkov_holdout", history_override=history)
                        time.sleep(pace)
                else:
                    for tx, label, scenario in stream(seed=seed, count=count):
                        if not self.running:
                            break
                        self.service.score(tx, run_id, label, scenario, policy_profile="synthetic_demo")
                        time.sleep(pace)
            finally:
                self.running = False
        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()
        return run_id


def handler_factory(demo):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def send(self, status, body, content_type="application/json"):
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            url = urlparse(self.path)
            token = os.environ.get("FRAUDSHIELD_DEMO_TOKEN")
            if url.path.startswith("/api/") and token and not hmac.compare_digest(self.headers.get("X-Demo-Token", ""), token):
                return self.send(401, {"error":"demo token required"})
            q = parse_qs(url.query)
            run = q.get("run", [demo.run_id])[0]
            if url.path == "/api/status":
                experiment_path = ROOT / "data" / "offline_policy_experiment.json"
                experiment = json.loads(experiment_path.read_text()) if experiment_path.exists() else None
                return self.send(200, {"run_id":demo.run_id,"running":demo.running,"mode":demo.mode,"model":demo.model.metadata,
                                       "policy_validation":demo.policy_validation,
                                       "offline_experiment": experiment,
                                       "agent": {"ready": demo.ai_ready,
                                                 "key_present": False,
                                                 "provider": "gemini", "model": MODEL,
                                                 "fallback_model": FALLBACK_MODEL,
                                                 "message":demo.ai_message},
                                       "memory_candidates": len(demo.store.disagreement_cases()),
                                       "summary":demo.store.summary(run) if run else {
                                           "transactions":0,"alerts":0,"alert_rate":0,"flagged_value":0,
                                           "truth_available":0,"tp":0,"fp":0,"fn":0,
                                           "precision":None,"recall":None}})
            if url.path == "/api/events":
                return self.send(200, demo.store.events(run, min(500, int(q.get("limit", [200])[0]))) if run else [])
            if url.path == "/api/memory/proposals":
                return self.send(200, demo.store.proposals())
            if url.path.startswith("/api/events/"):
                parts = url.path.strip("/").split("/")
                event_id = int(parts[2])
                row = demo.store.event_by_id(event_id)
                if not row:
                    return self.send(404, {"error":"not found"})
                if len(parts) == 4 and parts[3] == "explanation":
                    if row["decision"]["recommendation"] == "approve":
                        return self.send(400, {"error": "Approved transactions do not trigger Gemini explanations"})
                    cached = demo.store.explanation_for(event_id)
                    return self.send(200, cached) if cached else self.send(404, {"error": "No explanation generated for this case"})
                row["feedback"] = demo.store.feedback_for(event_id)
                return self.send(200, row)
            file = "index.html" if url.path == "/" else url.path.lstrip("/")
            if file not in ("index.html", "style.css", "app.js"):
                return self.send(404, {"error":"not found"})
            path = ROOT / "web" / file
            mime = "text/html; charset=utf-8" if file.endswith(".html") else "text/css" if file.endswith(".css") else "application/javascript"
            return self.send(200, path.read_bytes(), mime)

        def do_POST(self):
            try:
                token = os.environ.get("FRAUDSHIELD_DEMO_TOKEN")
                if token and not hmac.compare_digest(self.headers.get("X-Demo-Token", ""), token):
                    return self.send(401, {"error":"demo token required"})
                length = int(self.headers.get("Content-Length", "0"))
                if length > 16384:
                    return self.send(413, {"error":"request too large"})
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/api/start":
                    run = demo.start(count=min(1000, max(1, int(body.get("count", 300)))),
                                     pace=max(.03, min(5, float(body.get("pace", .25)))),
                                     mode=body.get("mode", "simulation"))
                    return self.send(200, {"run_id":run,"ai_ready":False,
                                           "notice":"Transactions are scoring. Open a flagged case for on-demand Gemini reasoning."})
                if self.path == "/api/stop":
                    demo.running = False
                    demo.ai_ready = False
                    demo.ai_message = "Transaction scoring is ready. Open an alert to request Gemini reasoning"
                    return self.send(200, {"stopped":True})
                if self.path.startswith("/api/events/") and self.path.endswith("/explanation"):
                    parts = self.path.strip("/").split("/")
                    if len(parts) != 4:
                        return self.send(404, {"error":"not found"})
                    event_id = int(parts[2])
                    row = demo.store.event_by_id(event_id)
                    if not row:
                        return self.send(404, {"error":"not found"})
                    if row["decision"]["recommendation"] == "approve":
                        return self.send(400, {"error":"Approved transactions do not trigger Gemini explanations"})
                    if row["run_id"] != demo.run_id:
                        return self.send(400, {"error":"Only cases from the current run can request Gemini reasoning"})
                    with demo.explanation_lock:
                        cached = demo.store.explanation_for(event_id)
                        if cached:
                            return self.send(200, cached)
                        if body.get("gemini_key") is None:
                            return self.send(428, {"error":"Enter a Gemini key in this browser session to generate reasoning"})
                        key = demo.validate_ai_key(body["gemini_key"])
                        try:
                            result = explain(row, api_key=key)
                        except LLMUnavailable as exc:
                            demo.ai_ready = False
                            demo.ai_message = str(exc)
                            return self.send(429 if isinstance(exc, GeminiRateLimited) else 503,
                                             {"error":str(exc), "evidence_summary":fallback(
                                                 evidence(row), status="Gemini unavailable; rule-based summary only")})
                        demo.ai_ready = True
                        demo.ai_message = f"Last explanation used {result['model']}"
                        demo.store.save_explanation(event_id, result, datetime.now(timezone.utc).isoformat())
                        return self.send(200, result)
                if self.path == "/api/feedback":
                    actor = str(body.get("actor", "demo-investigator"))[:100]
                    fid = demo.service.feedback(body["event_id"], body["outcome"], body.get("note", ""), actor,
                                                body.get("finalized", False))
                    return self.send(200, {"feedback_id":fid,"active_model_unchanged":True})
                if self.path == "/api/memory/propose":
                    if body.get("gemini_key") is None:
                        return self.send(428, {"error": "Enter a Gemini key in this browser session for the memory proposal"})
                    key = demo.validate_ai_key(body["gemini_key"])
                    cases = demo.store.disagreement_cases()
                    try:
                        response = memory_proposal(cases, api_key=key)
                    except LLMUnavailable as exc:
                        demo.ai_ready = False
                        demo.ai_message = str(exc)
                        return self.send(429 if isinstance(exc, GeminiRateLimited) else 503, {"error": str(exc)})
                    demo.ai_ready = True
                    demo.ai_message = f"Last memory proposal used {response['model']}"
                    pid = demo.store.save_proposal(response, str(body.get("actor", "demo-reviewer"))[:100],
                                                   datetime.now(timezone.utc).isoformat())
                    return self.send(200, {"proposal_id": pid, "proposal": response,
                                           "status": "proposed", "active_model_unchanged": True})
                if self.path == "/api/memory/review":
                    demo.store.review_proposal(int(body["proposal_id"]), body["status"],
                                               str(body.get("actor", "demo-reviewer"))[:100],
                                               datetime.now(timezone.utc).isoformat())
                    return self.send(200, {"status": body["status"], "active_model_unchanged": True})
                return self.send(404, {"error":"not found"})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                return self.send(400, {"error":str(exc)})
    return Handler


def serve(host="127.0.0.1", port=8765):
    demo = Demo()
    server = ThreadingHTTPServer((host, port), handler_factory(demo))
    print(f"FraudShield local demo: http://{host}:{port} (synthetic, shadow decisions)", flush=True)
    server.serve_forever()
