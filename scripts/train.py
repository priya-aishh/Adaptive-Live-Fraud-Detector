#!/usr/bin/env python3
"""Train a Sparkov model with chronological validation and untouched future test."""
import argparse
import hashlib
import json
import sys
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fraudshield.features import FEATURE_NAMES, build_features, feature_vector
from fraudshield.simulator import stream
from fraudshield.sparkov import rows as sparkov_rows


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "bytes": Path(path).stat().st_size}


def load(args):
    state = defaultdict(lambda: deque(maxlen=30))
    sets = {name: ([], []) for name in ("train", "validation", "test")}
    ranges = {name: [None, None] for name in sets}
    if args.demo:
        source = ((tx, label, "train" if i < 2800 else "test")
                  for i, (tx, label, _) in enumerate(stream(seed=17, count=3500)))
    else:
        if not Path(args.train_csv).exists() or not Path(args.test_csv).exists():
            raise FileNotFoundError("Sparkov CSVs missing: provide fraudTrain.csv and fraudTest.csv")
        def source_rows():
            for tx, label in sparkov_rows(args.train_csv):
                yield tx, label, "train" if tx["ts"] < args.validation_start else "validation"
            for tx, label in sparkov_rows(args.test_csv):
                yield tx, label, "test"
        source = source_rows()
    previous = None
    pending_same_time = []
    for i, (tx, label, part) in enumerate(source):
        if previous and tx["ts"] < previous:
            raise ValueError("Sparkov rows must be chronological")
        if previous and tx["ts"] != previous:
            for prior in pending_same_time:
                state[prior["card_id"]].append(prior)
            pending_same_time.clear()
        previous = tx["ts"]
        card = tx["card_id"]
        features = build_features(tx, list(state[card]))
        pending_same_time.append(tx)
        keep = part != "train" or label == 1 or args.demo or int(hashlib.sha256(tx["transaction_id"].encode()).hexdigest()[:8], 16) % 5 == 0
        if keep:
            sets[part][0].append(feature_vector(features))
            sets[part][1].append(label)
        if ranges[part][0] is None:
            ranges[part][0] = tx["ts"]
        ranges[part][1] = tx["ts"]
        if (i + 1) % 250000 == 0:
            print(f"Feature rows processed: {i+1:,}", flush=True)
    if not args.demo and (not sets["validation"][0] or not sets["test"][0]):
        raise ValueError("validation or test period empty")
    return sets, ranges


def metrics(y, p, threshold):
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
    truth = np.asarray(y, dtype=int)
    predicted = np.asarray(p) >= threshold
    tp = int(np.sum(predicted & (truth == 1)))
    fp = int(np.sum(predicted & (truth == 0)))
    fn = int(np.sum(~predicted & (truth == 1)))
    return {"rows": len(y), "fraud_rows": int(truth.sum()),
            "prevalence": round(float(truth.mean()), 6),
            "pr_auc": round(float(average_precision_score(truth, p)), 5),
            "roc_auc": round(float(roc_auc_score(truth, p)), 5),
            "brier": round(float(brier_score_loss(truth, p)), 6),
            "threshold": round(float(threshold), 5),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / (tp + fp), 5) if tp + fp else None,
            "recall": round(tp / (tp + fn), 5) if tp + fn else None,
            "alerts_per_1000": round(float(predicted.mean()) * 1000, 3)}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--dataset", choices=["sparkov"])
    parser.add_argument("--train-csv", default=str(ROOT / "data/processed/fraudTrain.sorted.csv"))
    parser.add_argument("--test-csv", default=str(ROOT / "data/processed/fraudTest.sorted.csv"))
    parser.add_argument("--validation-start", default="2020-04-01")
    parser.add_argument("--out", default=str(ROOT / "models"))
    args = parser.parse_args()
    import numpy as np
    import xgboost as xgb
    import joblib
    from sklearn.ensemble import IsolationForest
    from sklearn.isotonic import IsotonicRegression
    sets, ranges = load(args)
    train_x, train_y = sets["train"]
    val_x, val_y = sets["validation"]
    test_x, test_y = sets["test"]
    matrix = xgb.DMatrix(np.asarray(train_x, dtype=np.float32), label=np.asarray(train_y), feature_names=FEATURE_NAMES)
    booster = xgb.train({"objective": "binary:logistic", "eval_metric": "aucpr",
                         "max_depth": 4, "eta": .07, "subsample": .8,
                         "colsample_bytree": .9, "seed": 17, "nthread": 4},
                        matrix, num_boost_round=160)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model_file = out / "xgboost.json"
    booster.save_model(str(model_file))
    sample = np.asarray(train_x[:100000], dtype=np.float32)
    forest = IsolationForest(n_estimators=80, max_samples=512, contamination=.01,
                             random_state=17, n_jobs=4).fit(sample)
    isolation_file = out / "isolation.joblib"
    joblib.dump(forest, isolation_file)
    anomaly = -forest.decision_function(sample)
    scale = [float(np.quantile(anomaly, .50)), float(np.quantile(anomaly, .99))]
    def predict(x):
        return booster.predict(xgb.DMatrix(np.asarray(x, dtype=np.float32), feature_names=FEATURE_NAMES))
    if val_x:
        raw_val = predict(val_x)
        calibrator = IsotonicRegression(out_of_bounds="clip").fit(raw_val, val_y)
        calibrated_val = calibrator.predict(raw_val)
        calibration = {"x": calibrator.X_thresholds_.tolist(), "y": calibrator.y_thresholds_.tolist()}
        threshold = float(max(.05, np.quantile(calibrated_val, .99)))
        validation_metrics = metrics(val_y, calibrated_val, threshold)
    else:
        calibration = None
        threshold = .5
        validation_metrics = None
    raw_test = predict(test_x)
    calibrated_test = np.interp(raw_test, calibration["x"], calibration["y"]) if calibration else raw_test
    test_metrics = metrics(test_y, calibrated_test, threshold)
    metadata = {"version": "synthetic-smoke-v3" if args.demo else "sparkov-temporal-v1",
                "kind": "synthetic_demo_only" if args.demo else "sparkov_synthetic_proxy",
                "source": "local simulator" if args.demo else "https://www.kaggle.com/datasets/kartik2112/fraud-detection",
                "feature_names": FEATURE_NAMES,
                "sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
                "isolation_sha256": hashlib.sha256(isolation_file.read_bytes()).hexdigest(),
                "isolation_scale": scale, "calibration": calibration,
                "threshold": threshold, "time_ranges": ranges,
                "training_sample_rows": len(train_x), "train_sample_fraud_rows": sum(train_y),
                "validation": validation_metrics, "temporal_test": test_metrics,
                "warning": "Sparkov is simulated; performance does not establish bank production validity."}
    if not args.demo:
        metadata["input_manifest"] = {"train_sorted": file_digest(args.train_csv),
                                      "test_sorted": file_digest(args.test_csv)}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metadata.items() if k != "calibration"}, indent=2))


if __name__ == "__main__":
    main()
