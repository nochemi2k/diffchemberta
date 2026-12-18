"""Classical-feature baselines evaluated exactly like the frozen embeddings (see probe_test_only.py).

Features
  rdkit   : all 2D descriptors of rdkit.Chem.Descriptors.descList (~210); inf -> NaN, NaN -> training-set median, constant columns kept
  morgan  : ECFP4-style Morgan bit vector, radius 2, 2048 bits (no chirality, no counts)

Protocol (identical to the embedding probes)
  * the same random 80/10/10 splits benchmark/datasets/<name>_{train,val,test}_random.csv
  * StandardScaler + {XGBClassifier | XGBRegressor | LogisticRegression | Ridge}, library defaults, seed 42 for XGBoost
  * fit on the training split, score on the test split
  * classification: ROC-AUC; regression: R2, RMSE / std(y_train), MAE / std(y_train); multi-target datasets: mean over targets

Output (metrics/):  best_non_linear_roc_auc_rmse_classical.csv, best_linear_roc_auc_rmse_classical.csv (XGBoost / linear probe; rows 'rdkit' / 'morgan', columns = 13 tasks),
                   best_{non_linear,linear}_{r2,mae}_classical.csv (regression R2 and MAE / sigma on the test split)
                   finetune_comparable_classical_xgboost.csv (test-split ROC-AUC / R2, comparable to the fine-tuning tables)
                   classical_per_target.csv (every target)
Run:   python benchmark/run_classical_baselines.py [--datasets bbbp,bace,...] [--jobs 16]   (resumable: per-dataset cache in metrics/_classical_cache)
"""
import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:  # scikit-learn < 1.4
    def root_mean_squared_error(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'metrics')  # outputs: metrics/*_classical.csv
DS_DIR = os.environ.get('BENCH_DATASETS', os.path.join(HERE, 'datasets'))
CLS = ['bbbp', 'bace', 'clintox', 'tox21', 'sider', 'hiv', 'muv']
REG = ['esol', 'freesolv', 'lipo', 'qm7', 'qm8', 'qm9']
DESC_NAMES = [n for n, _ in Descriptors.descList]
_MORGAN = None


def _desc(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return [np.nan] * len(DESC_NAMES)
    out = []
    for _, fn in Descriptors.descList:
        try:
            out.append(float(fn(m)))
        except Exception:
            out.append(np.nan)
    return out


def _morgan(smi):
    global _MORGAN
    if _MORGAN is None:
        _MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return np.zeros(2048, dtype=np.uint8)
    return _MORGAN.GetFingerprintAsNumPy(m).astype(np.uint8)


def featurise(smiles, kind, pool):
    fn = _desc if kind == 'rdkit' else _morgan
    X = np.asarray(pool.map(fn, smiles, chunksize=256), dtype=np.float64 if kind == 'rdkit' else np.uint8)
    if kind == 'rdkit':
        X[~np.isfinite(X)] = np.nan
        X = np.clip(X, -1e15, 1e15)  # huge descriptor values (e.g. Ipc) overflow float32 in XGBoost
    return X


def impute(Xtr, *others):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    f = lambda X: np.where(np.isnan(X), med, X)
    return (f(Xtr),) + tuple(f(X) for X in others)


def run_dataset(name, kinds, pool, n_jobs):
    tr = pd.read_csv(os.path.join(DS_DIR, f'{name}_train_random.csv'))
    va = pd.read_csv(os.path.join(DS_DIR, f'{name}_val_random.csv'))
    te = pd.read_csv(os.path.join(DS_DIR, f'{name}_test_random.csv'))
    targets = [c for c in tr.columns if c != 'smiles']
    is_cls = name in CLS
    rows = []
    for kind in kinds:
        t0 = time.time()
        Xtr = featurise(tr.smiles.tolist(), kind, pool)
        Xva = featurise(va.smiles.tolist(), kind, pool)
        Xte = featurise(te.smiles.tolist(), kind, pool)
        if kind == 'rdkit':
            Xtr, Xva, Xte = impute(Xtr, Xva, Xte)
            Xtr, Xva, Xte = Xtr.astype(np.float32), Xva.astype(np.float32), Xte.astype(np.float32)
        for tgt in targets:
            ytr = tr[tgt].values
            models = {
                'xgboost': (XGBClassifier(n_jobs=n_jobs, random_state=42) if is_cls else XGBRegressor(n_jobs=n_jobs, random_state=42)),
                'linear': (LogisticRegression() if is_cls else Ridge()),
            }
            for mname, est in models.items():
                pipe = make_pipeline(StandardScaler(), est)
                pipe.fit(Xtr, ytr)
                yte = te[tgt].values
                if is_cls:
                    t_ = roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1]) if len(np.unique(yte)) == 2 else np.nan
                    t_rmse = t_mae = np.nan
                else:
                    pte = pipe.predict(Xte)
                    t_, t_rmse, t_mae = r2_score(yte, pte), root_mean_squared_error(yte, pte) / np.std(ytr), mean_absolute_error(yte, pte) / np.std(ytr)
                # every number is on the TEST split only: test_score = ROC-AUC (classification) / R2 (regression);
                # test_nrmse, test_nmae = RMSE and MAE divided by the std of the training targets (regression)
                rows.append(dict(dataset=name, target=tgt, features=kind, probe=mname, test_score=float(t_), test_nrmse=float(t_rmse), test_nmae=float(t_mae)))
        print(f'{name:9s} {kind:7s} n_train={len(tr):6d} n_test={len(te):5d} targets={len(targets):2d} dim={Xtr.shape[1]} {time.time() - t0:6.1f}s', flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(CLS + REG))
    ap.add_argument('--jobs', type=int, default=16)
    ap.add_argument('--features', default='rdkit,morgan')
    a = ap.parse_args()
    kinds = a.features.split(',')
    os.makedirs(DATA, exist_ok=True)
    cache = os.path.join(DATA, '_classical_cache')  # one file per (dataset, features): a crash or restart loses nothing
    os.makedirs(cache, exist_ok=True)
    rows = []
    with Pool(a.jobs) as pool:
        for d in a.datasets.split(','):
            for kind in kinds:
                f = os.path.join(cache, f'{d}_{kind}.csv')
                if os.path.isfile(f):
                    rows += pd.read_csv(f).to_dict('records')
                    print(f'{d:9s} {kind:7s} loaded from cache', flush=True)
                    continue
                part = run_dataset(d, [kind], pool, a.jobs)
                pd.DataFrame(part).to_csv(f, index=False)
                rows += part
    df = pd.DataFrame(rows)
    out = os.path.join(DATA, 'classical_per_target.csv')
    df.to_csv(out, index=False)
    tag = {'xgboost': 'non_linear', 'linear': 'linear'}
    agg = df.groupby(['features', 'probe', 'dataset'])[['test_score', 'test_nrmse', 'test_nmae']].mean().reset_index()
    agg['score'] = np.where(agg.dataset.isin(CLS), agg.test_score, agg.test_nrmse)  # ROC-AUC / nRMSE, like the embedding probes
    for probe, g in agg.groupby('probe'):
        cols = [c for c in CLS + REG if c in set(g.dataset)]
        wide = g.pivot(index='features', columns='dataset', values='score')[cols]
        wide.to_csv(os.path.join(DATA, f'best_{tag[probe]}_roc_auc_rmse_classical.csv'))
        regcols = [c for c in REG if c in set(g.dataset)]
        g.pivot(index='features', columns='dataset', values='test_score')[regcols].to_csv(os.path.join(DATA, f'best_{tag[probe]}_r2_classical.csv'))
        g.pivot(index='features', columns='dataset', values='test_nmae')[regcols].to_csv(os.path.join(DATA, f'best_{tag[probe]}_mae_classical.csv'))
        print(f'\n== {probe}\n', wide.round(3).to_string())
        if probe == 'xgboost':
            g.pivot(index='features', columns='dataset', values='test_score')[cols].to_csv(os.path.join(DATA, 'finetune_comparable_classical_xgboost.csv'))

if __name__ == '__main__':
    main()
