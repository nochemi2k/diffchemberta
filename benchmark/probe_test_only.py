"""Frozen-embedding probing of the five models on the MoleculeNet random splits, metrics on the TEST split only.

Why this script exists: the original notebook (notebooks/benchmarking.ipynb) evaluated the final probe on the concatenation
validation + test ("External validation and test metrics"), so every number in best_*_roc_auc_rmse.csv is a val+test number.
Here the same protocol is kept (mean-pooled last-layer embeddings, StandardScaler + LogisticRegression/XGBClassifier or
Ridge/XGBRegressor with library defaults, fit on the train split) but val and test are scored separately and nothing is selected on test.
RMSE and MAE are divided by the standard deviation of the training targets (population std, as in the notebook).
A target whose test split has a single class has no ROC-AUC: it is skipped for that target (and reported in 'n_targets').

Output: benchmark/results_test/<model>/<task>_random.json
    {"val": {<estimator>: {<target>: {metric: value}}}, "test": {...}, "n_train", "n_val", "n_test"}

Run on the GPU server from the repository root (about as long as the original probing; one model at a time is fine):
    python benchmark/probe_test_only.py --models mlm15,mlm50,mdlm,dit,gpt2 --n-jobs 32
For the DiT checkpoint-stability analysis add  --dit-steps 200000,400000,600000,800000  (the 1,000,000 step is the main DiT run).
Resumable: finished (model, task) pairs are skipped.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:  # scikit-learn < 1.4
    def root_mean_squared_error(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(REPO, 'tdc_admet'))
from encoders import MODELS, Encoder, embed_all  # noqa: E402

CLS = ['bbbp', 'bace', 'clintox', 'tox21', 'sider', 'hiv', 'muv']
REG = ['esol', 'freesolv', 'lipo', 'qm7', 'qm8', 'qm9']
DS = os.path.join(REPO, 'benchmark', 'datasets')
OUT = os.path.join(REPO, 'benchmark', 'results_test')


def estimators(is_cls, n_jobs):
    if is_cls:
        return {'LogisticRegression': lambda: LogisticRegression(), 'XGBClassifier': lambda: XGBClassifier(n_jobs=n_jobs)}
    return {'Ridge': lambda: Ridge(), 'XGBRegressor': lambda: XGBRegressor(n_jobs=n_jobs)}


def score(is_cls, model, X, y, ytr):
    if is_cls:
        out = {'f1': float(f1_score(y, model.predict(X)))}
        out['roc_auc'] = float(roc_auc_score(y, model.predict_proba(X)[:, 1])) if len(np.unique(y)) == 2 else None
        return out
    p = model.predict(X)
    s = np.std(ytr)
    return {'r2': float(r2_score(y, p)), 'rmse': float(root_mean_squared_error(y, p) / s), 'mae': float(mean_absolute_error(y, p) / s)}


def run(model_key, task, device, n_jobs, batch_size, step=None):
    """step: DiT checkpoint step for the stability analysis (results go to results_test/dit_ckpt/<task>_random_step_<N>.json)."""
    out_dir, name = (model_key, f'{task}_random.json') if step is None else ('dit_ckpt', f'{task}_random_step_{step}.json')
    path = os.path.join(OUT, out_dir, name)
    if os.path.isfile(path):
        return
    is_cls = task in CLS
    tr, va, te = [pd.read_csv(os.path.join(DS, f'{task}_{s}_random.csv')) for s in ('train', 'val', 'test')]
    targets = [c for c in tr.columns if c != 'smiles']
    t0 = time.time()
    if step is not None:
        MODELS[model_key]['path'] = f'checkpoints/dit-mdlm/checkpoint_step_{step}.pt'
    enc = Encoder(model_key)
    X = {n: embed_all(enc, d.smiles.tolist(), device, batch_size=batch_size) for n, d in (('train', tr), ('val', va), ('test', te))}
    res = {'val': {}, 'test': {}, 'n_train': len(tr), 'n_val': len(va), 'n_test': len(te)}
    for est_name, make in estimators(is_cls, n_jobs).items():
        for sp in ('val', 'test'):
            res[sp][est_name] = {}
        for tg in targets:
            model = make_pipeline(StandardScaler(), make())
            model.fit(X['train'], tr[tg].values)
            for sp, d in (('val', va), ('test', te)):
                res[sp][est_name][tg] = score(is_cls, model, X[sp], d[tg].values, tr[tg].values)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fp:
        json.dump(res, fp, indent=1)
    print(f'{model_key:6s} {step or "":>7} {task:9s} train={len(tr):6d} val={len(va):5d} test={len(te):5d} targets={len(targets):2d} {time.time() - t0:7.1f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='mlm15,mlm50,mdlm,dit,gpt2')
    ap.add_argument('--tasks', default=','.join(CLS + REG))
    ap.add_argument('--dit-steps', default='', help='e.g. 200000,400000,600000,800000: also probe these DiT checkpoints (stability analysis)')
    ap.add_argument('--n-jobs', type=int, default=32)
    ap.add_argument('--batch-size', type=int, default=256)
    try:
        import torch
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    except ImportError:
        dev = 'cpu'
    ap.add_argument('--device', default=dev)
    a = ap.parse_args()
    for m in a.models.split(','):
        for t in a.tasks.split(','):
            run(m, t, a.device, a.n_jobs, a.batch_size)
    for st in [x for x in a.dit_steps.split(',') if x]:
        for t in a.tasks.split(','):
            run('dit', t, a.device, a.n_jobs, a.batch_size, step=int(st))


if __name__ == '__main__':
    main()
