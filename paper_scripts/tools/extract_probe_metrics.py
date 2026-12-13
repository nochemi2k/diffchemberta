"""Aggregate the frozen-embedding probes (benchmark/results_test/<model>/<task>_random.json, written by benchmark/probe_test_only.py)
into the CSV files used by the table / figure / statistics scripts. ALL numbers are on the TEST split only.

Writes (../data):
    probe_test_metrics.csv                        long: model, probe, dataset, split, roc_auc, f1, r2, nrmse, nmae
    best_{non_linear,linear}_roc_auc_rmse.csv     rows = roberta-15, roberta-50, mdlm, dit, gpt2; columns = 13 tasks (ROC-AUC / RMSE over sigma_train)
    best_{non_linear,linear}_r2.csv, ..._mae.csv  the six regression tasks (R2; MAE over sigma_train)
Datasets with several targets: mean over the targets (targets whose test split has a single class have no ROC-AUC and are skipped).
The previous val+test versions of best_*_roc_auc_rmse.csv are copied once to ../data/legacy_valtest/.

Usage:  python paper_scripts/tools/extract_probe_metrics.py [--results benchmark/results_test]
"""
import argparse, json, os, shutil
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
CLS = ['bbbp', 'bace', 'clintox', 'tox21', 'sider', 'hiv', 'muv']
REG = ['esol', 'freesolv', 'lipo', 'qm7', 'qm8', 'qm9']
MODELS = {'mlm15': 'roberta-15', 'mlm50': 'roberta-50', 'mdlm': 'mdlm', 'dit': 'dit', 'gpt2': 'gpt2'}
PROBES = {'non_linear': {'cls': 'XGBClassifier', 'reg': 'XGBRegressor', 'label': 'xgboost'},
          'linear': {'cls': 'LogisticRegression', 'reg': 'Ridge', 'label': 'linear'}}


def mean_over_targets(d, key):
    v = [t[key] for t in d.values() if t.get(key) is not None]
    return float(np.mean(v)) if v else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='benchmark/results_test')
    a = ap.parse_args()
    rows, missing = [], []
    for model in MODELS:
        for task in CLS + REG:
            p = os.path.join(a.results, model, f'{task}_random.json')
            if not os.path.isfile(p):
                missing.append((model, task))
                continue
            res = json.load(open(p))
            for pk, cfg in PROBES.items():
                for split in ('val', 'test'):
                    d = res[split][cfg['cls' if task in CLS else 'reg']]
                    rows.append(dict(model=model, probe=cfg['label'], dataset=task, split=split,
                                     roc_auc=mean_over_targets(d, 'roc_auc'), f1=mean_over_targets(d, 'f1'),
                                     r2=mean_over_targets(d, 'r2'), nrmse=mean_over_targets(d, 'rmse'), nmae=mean_over_targets(d, 'mae')))
    if missing:
        print(f'WARNING: {len(missing)} (model, task) results missing, e.g. {missing[:4]}')
    long = pd.DataFrame(rows)
    long.to_csv(os.path.join(DATA, 'probe_test_metrics.csv'), index=False)
    legacy = os.path.join(DATA, 'legacy_valtest')
    os.makedirs(legacy, exist_ok=True)
    t = long[long.split == 'test']
    for pk, cfg in PROBES.items():
        g = t[t.probe == cfg['label']]
        old = os.path.join(DATA, f'best_{pk}_roc_auc_rmse.csv')
        if os.path.isfile(old) and not os.path.isfile(os.path.join(legacy, os.path.basename(old))):
            shutil.copy(old, legacy)
        main = g.assign(score=np.where(g.dataset.isin(CLS), g.roc_auc, g.nrmse)).pivot(index='model', columns='dataset', values='score')
        main = main.reindex(index=list(MODELS), columns=CLS + REG).rename(index=MODELS)
        main.to_csv(old)
        for m, name in [('r2', 'r2'), ('nmae', 'mae')]:
            g.pivot(index='model', columns='dataset', values=m).reindex(index=list(MODELS), columns=REG).to_csv(os.path.join(DATA, f'best_{pk}_{name}.csv'))
        print(f'\n== {cfg["label"]} (test split)\n', main.round(3).to_string())


if __name__ == '__main__':
    main()
