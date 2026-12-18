"""Step 2: frozen-feature probes on the 22 TDC tasks (CPU; scikit-learn + xgboost, no torch needed).

    python tdc_admet/probe_tdc.py --features mlm15,mlm50,mdlm,dit,gpt2,rdkit,morgan --probes xgboost,linear --jobs 16

Protocol = the probes of the paper: StandardScaler + {XGBClassifier | XGBRegressor | LogisticRegression | Ridge} with library defaults
(XGBoost seed 42), fitted on the training part of the TDC split of the given seed (the validation part is not used), scored on the fixed
TDC test set with the task's TDC metric. Seeds 1-5 differ only in the train/validation scaffold split. RDKit descriptors: NaN imputed
with the training median. One JSON per (feature, probe, task, seed) in results/probe/, with the test predictions; existing files are
skipped.
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (METRIC, ROOT, SEEDS, TASK_NAMES, is_classification, load_embeddings, load_task, read_all_smiles,  # noqa: E402
                    save_json, score)

warnings.filterwarnings('ignore')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--features', default='mlm15,mlm50,mdlm,dit,gpt2,rdkit,morgan')
    ap.add_argument('--probes', default='xgboost,linear')
    ap.add_argument('--tasks', default='', help='comma-separated subset (default: all 22)')
    ap.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    ap.add_argument('--jobs', type=int, default=16, help='XGBoost threads')
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier, XGBRegressor

    tasks = args.tasks.split(',') if args.tasks else TASK_NAMES
    seeds = [int(s) for s in args.seeds.split(',')]
    index = {s: i for i, s in enumerate(read_all_smiles(args.root))}

    for feature in args.features.split(','):
        X_all = load_embeddings(args.root, feature)
        for task in tasks:
            cls = is_classification(task)
            for seed in seeds:
                train, val, test = load_task(args.root, task, seed)
                tr_i, va_i, te_i = (np.array([index[s] for s in d.smiles]) for d in (train, val, test))
                Xtr, Xva, Xte = X_all[tr_i], X_all[va_i], X_all[te_i]
                if feature == 'rdkit':
                    med = np.nanmedian(Xtr, axis=0)
                    med = np.where(np.isfinite(med), med, 0.0)
                    Xtr, Xva, Xte = (np.where(np.isnan(X), med, X).astype(np.float32) for X in (Xtr, Xva, Xte))
                for probe in args.probes.split(','):
                    path = os.path.join(args.root, 'results', 'probe', f'{feature}__{probe}', f'{task}_seed{seed}.json')
                    if os.path.exists(path):
                        continue
                    if probe == 'xgboost':
                        est = XGBClassifier(n_jobs=args.jobs, random_state=42) if cls else XGBRegressor(n_jobs=args.jobs, random_state=42)
                    else:
                        est = LogisticRegression() if cls else Ridge()
                    t0 = time.time()
                    pipe = make_pipeline(StandardScaler(), est).fit(Xtr, train.y.values)
                    if cls:
                        p_va, p_te = pipe.predict_proba(Xva)[:, 1], pipe.predict_proba(Xte)[:, 1]
                    else:
                        p_va, p_te = pipe.predict(Xva), pipe.predict(Xte)
                    res = {'method': feature, 'setting': probe, 'task': task, 'seed': seed, 'metric': METRIC[task],
                           'test': score(METRIC[task], test.y.values, p_te), 'val': score(METRIC[task], val.y.values, p_va),
                           'n_train': len(train), 'n_val': len(val), 'n_test': len(test), 'y_std_train': float(np.std(train.y.values)),
                           'seconds': time.time() - t0, 'test_pred': [float(v) for v in p_te]}
                    save_json(path, res)
                    print(f"{feature:7s} {probe:7s} {task:32s} seed {seed}  {METRIC[task]:9s} test {res['test']:.4f}", flush=True)


if __name__ == '__main__':
    main()
