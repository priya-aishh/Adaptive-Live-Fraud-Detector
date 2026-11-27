"""Optional Kafka transport for the same validated scoring service."""
import json
import os
import sys
import time
from pathlib import Path

from .model import ModelBundle
from .service import Service
from .simulator import stream
from .store import Store

ROOT = Path(__file__).resolve().parents[1]


def producer(broker, run_id="KAFKA-DEMO", count=300, pace=.2):
    from kafka import KafkaProducer
    p = KafkaProducer(bootstrap_servers=broker, value_serializer=lambda x: json.dumps(x).encode(),
                      key_serializer=lambda x: x.encode())
    for tx, label, scenario in stream(seed=29, count=count):
        # Training labels and scenario names never enter the transaction topic.
        p.send("fraudshield.transactions", key=tx["card_id"], value={"run_id":run_id,"transaction":tx})
        # Ground truth travels separately for demo evaluation only.
        p.send("fraudshield.truth", key=tx["card_id"], value={"run_id":run_id,"transaction_id":tx["transaction_id"],"label":label,"scenario":scenario})
        time.sleep(pace)
    p.flush()


def consumer(broker, db_path=None):
    from kafka import KafkaConsumer, KafkaProducer
    svc = Service(Store(db_path or ROOT / "data" / "kafka.sqlite3"), ModelBundle(ROOT / "models"))
    c = KafkaConsumer("fraudshield.transactions", "fraudshield.truth", bootstrap_servers=broker, group_id="fraudshield-scorer-v1",
                      auto_offset_reset="earliest", enable_auto_commit=False, value_deserializer=json.loads)
    out = KafkaProducer(bootstrap_servers=broker, value_serializer=lambda x: json.dumps(x).encode())
    for message in c:
        event = message.value
        try:
            if message.topic == "fraudshield.truth":
                svc.store.attach_truth(event["run_id"], event["transaction_id"], event["label"], event["scenario"])
            else:
                row, created = svc.score(event["transaction"], event["run_id"])
                out.send("fraudshield.decisions", value={"run_id":event["run_id"],"transaction_id":row["transaction_id"],
                                                        "decision":row["decision"],"created":created}).get(timeout=15)
            c.commit()
        except Exception as exc:
            print(f"Scoring failed; offset left uncommitted: {exc}", file=sys.stderr, flush=True)
            time.sleep(2)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv)>1 else ""
    broker = os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092")
    if mode == "produce": producer(broker)
    elif mode == "consume": consumer(broker)
    else: raise SystemExit("usage: python3 -m fraudshield.kafka_worker produce|consume")
