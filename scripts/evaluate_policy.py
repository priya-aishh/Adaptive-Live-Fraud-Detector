#!/usr/bin/env python3
"""Measure the complete shadow decision policy on the Sparkov future periods."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fraudshield.features import FEATURE_NAMES
from fraudshield.model import ModelBundle, POLICY_VERSION
from scripts.train import load, metrics


def signals(bundle, x):
    import numpy as np
    import xgboost as xgb
    a = np.asarray(x, dtype=np.float32)
    col = lambda name: a[:, FEATURE_NAMES.index(name)]
    raw = bundle.booster.predict(xgb.DMatrix(a, feature_names=FEATURE_NAMES))
    calibration = bundle.metadata.get("calibration")
    probability = np.interp(raw, calibration["x"], calibration["y"]) if calibration else raw
    anomaly_input = a.copy()
    anomaly_input[:, FEATURE_NAMES.index("device_seen_before")] = 0
    anomaly_input[:, FEATURE_NAMES.index("device_observed")] = 0
    anomaly_raw = -bundle.isolation.decision_function(anomaly_input)
    lo, hi = bundle.metadata["isolation_scale"]
    anomaly = np.clip((anomaly_raw - lo) / max(1e-9, hi-lo), 0, 1)
    mature = np.minimum(col("card_history_count"), 5) / 5
    behaviour = np.clip(.30 * np.minimum(col("prior_10m_count"), 5) / 5
        + .32 * np.minimum(np.maximum(0, col("amount_to_customer_p90")-1), 5) / 5 * mature
        + .24 * np.minimum(col("distance_from_last_km"), 500) / 500 * mature
        + .14 * col("device_observed") * (1-col("device_seen_before")) * mature, 0, 1)
    rapid = col("prior_10m_count") >= 4
    rapid_small = rapid & (col("amount_log") <= np.log1p(20))
    amount = (col("card_history_count") >= 5) & (col("amount_to_customer_p90") >= 4) & (col("amount_to_category_median") >= 4)
    location = (col("distance_from_last_km") >= 500) & (col("minutes_since_last") < 60)
    device = (col("device_observed") > 0) & (col("card_history_count") >= 2) & (col("device_seen_before") == 0) & (col("prior_1h_count") >= 2)
    rule_count = rapid.astype(int)+rapid_small.astype(int)+amount.astype(int)+location.astype(int)+device.astype(int)
    risk = np.clip(.72*probability+.10*anomaly+.08*behaviour+.12*np.minimum(rule_count,2),0,1)
    return risk, rapid_small


def policy_metrics(y, risk, rapid_small, threshold):
    import numpy as np
    truth = np.asarray(y, dtype=int)
    alerted = (risk >= threshold) | rapid_small
    tp = int(np.sum(alerted & (truth == 1)))
    fp = int(np.sum(alerted & (truth == 0)))
    fn = int(np.sum(~alerted & (truth == 1)))
    return {"rows": len(y), "fraud_rows": int(truth.sum()),
            "threshold": round(float(threshold),5),
            "tp":tp,"fp":fp,"fn":fn,
            "precision": round(tp/(tp+fp),5) if tp+fp else None,
            "recall": round(tp/(tp+fn),5) if tp+fn else None,
            "alerts_per_1000": round(float(alerted.mean())*1000,3)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train-csv", default=str(ROOT/"data/processed/fraudTrain.sorted.csv"))
    p.add_argument("--test-csv", default=str(ROOT/"data/processed/fraudTest.sorted.csv"))
    p.add_argument("--validation-start", default="2020-04-01")
    p.add_argument("--model-dir", default=str(ROOT/"models"))
    args=p.parse_args()
    bundle=ModelBundle(args.model_dir)
    if bundle.metadata["kind"] != "sparkov_synthetic_proxy":
        raise ValueError("policy evaluation requires Sparkov bundle")
    sets,ranges=load(SimpleNamespace(demo=False,train_csv=args.train_csv,test_csv=args.test_csv,
                                     validation_start=args.validation_start))
    import numpy as np
    val_x,val_y=sets["validation"];test_x,test_y=sets["test"]
    risk_val, rapid_val=signals(bundle,val_x)
    # The validation capacity target excludes mandatory rapid-low-value challenges.
    threshold=float(np.quantile(risk_val,.99))
    risk_test, rapid_test=signals(bundle,test_x)
    result={"policy_version":POLICY_VERSION,"time_ranges":ranges,
            "validation":policy_metrics(val_y,risk_val,rapid_val,threshold),
            "temporal_test":policy_metrics(test_y,risk_test,rapid_test,threshold),
            "note":"Full shadow policy including anomaly and rules; Sparkov has no device graph."}
    path=Path(args.model_dir)/"policy_validation.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    metadata_path=Path(args.model_dir)/"metadata.json"
    meta=json.loads(metadata_path.read_text())
    meta["policy_thresholds"]={"challenge":threshold,"decline":max(.75,float(np.quantile(risk_val,.999)))}
    meta["policy_validation_file"]=path.name
    metadata_path.write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
