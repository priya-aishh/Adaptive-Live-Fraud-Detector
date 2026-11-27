#!/usr/bin/env python3
"""Exploratory Sparkov candidate screen; never promotes or rewrites the active model."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.isotonic import IsotonicRegression
from scripts.train import load
from fraudshield.features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
sets, ranges = load(SimpleNamespace(demo=False,
    train_csv=str(ROOT/'data/processed/fraudTrain.sorted.csv'),
    test_csv=str(ROOT/'data/processed/fraudTest.sorted.csv'),
    validation_start='2020-04-01'))
train_x,train_y=sets['train']; val_x,val_y=sets['validation']; test_x,test_y=sets['test']
train=xgb.DMatrix(np.asarray(train_x,dtype=np.float32),label=np.asarray(train_y),feature_names=FEATURE_NAMES)
val=np.asarray(val_x,dtype=np.float32); truth=np.asarray(val_y)
test=np.asarray(test_x,dtype=np.float32); future=np.asarray(test_y)
results=[]
for depth,rounds,eta in [(4,160,.07),(5,240,.05),(6,300,.04)]:
    model=xgb.train({'objective':'binary:logistic','eval_metric':'aucpr','max_depth':depth,
                     'eta':eta,'subsample':.8,'colsample_bytree':.9,'seed':17,'nthread':4},train,num_boost_round=rounds)
    pv=model.predict(xgb.DMatrix(val,feature_names=FEATURE_NAMES))
    pt=model.predict(xgb.DMatrix(test,feature_names=FEATURE_NAMES))
    # Calibration is fitted on the first half of the validation time range only.
    cut=len(pv)//2
    iso=IsotonicRegression(out_of_bounds='clip').fit(pv[:cut],truth[:cut])
    cv=iso.predict(pv[cut:]); ct=iso.predict(pt)
    threshold=float(np.quantile(cv,.99))
    def score(y,p):
        hit=p>=threshold
        tp=int(np.sum(hit & (y==1))); fp=int(np.sum(hit & (y==0))); fn=int(np.sum(~hit & (y==1)))
        return {'rows':len(y),'pr_auc':round(float(average_precision_score(y,p)),5),
                'brier':round(float(brier_score_loss(y,p)),6),'precision':round(tp/(tp+fp),5) if tp+fp else None,
                'recall':round(tp/(tp+fn),5) if tp+fn else None,'tp':tp,'fp':fp,'fn':fn}
    item={'depth':depth,'rounds':rounds,'eta':eta,'threshold':threshold,
          'validation_later_half':score(truth[cut:],cv), 'future_test_exploratory':score(future,ct)}
    results.append(item);print(json.dumps(item),flush=True)
    model.save_model(str(ROOT/f'data/candidate_xgb_d{depth}.json'))
    (ROOT/f'data/candidate_calibration_d{depth}.json').write_text(json.dumps({'x':iso.X_thresholds_.tolist(),'y':iso.y_thresholds_.tolist()}))
(ROOT/'data/model_comparison.json').write_text(json.dumps({'note':'Future test was examined by earlier project work; exploratory, not an untouched final test.',
    'ranges':ranges,'candidates':results},indent=2)+'\n')
