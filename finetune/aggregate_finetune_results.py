"""Aggregate the fine-tuning results (finetune/results_finetuned/<model>/<dataset>_random.json, TEST split) into metrics/.

Writes metrics/regression_{r2,rmse,mae}_test.csv (rows = models, columns = the six regression datasets; mean over the targets of a
dataset; RMSE and MAE are divided by the standard deviation of the training targets) and metrics/classification_{roc_auc,f1}_test.csv.
Targets without a defined ROC-AUC on the test split (single class, e.g. MUV-733 and MUV-859) are skipped.

Usage:  python finetune/aggregate_finetune_results.py
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'results_finetuned')
OUT = os.path.join(HERE, '..', 'metrics')
CLS = ['bbbp', 'bace', 'clintox', 'tox21', 'sider', 'hiv', 'muv']
REG = ['esol', 'freesolv', 'lipo', 'qm7', 'qm8', 'qm9']
MODELS = ['roberta-mlm-15', 'roberta-mlm-50', 'roberta-mdlm', 'dit-mdlm', 'gpt2']


def table(tasks, metric):
    rows = {}
    for m in MODELS:
        rows[m] = {}
        for t in tasks:
            d = json.load(open(os.path.join(SRC, m, f'{t}_random.json')))
            v = [x['test'][metric] for x in d.values() if x['test'].get(metric) is not None and not np.isnan(x['test'][metric])]
            rows[m][t] = float(np.mean(v))
    return pd.DataFrame(rows).T[tasks]


if __name__ == '__main__':
    for metric in ['r2', 'rmse', 'mae']:
        table(REG, metric).to_csv(os.path.join(OUT, f'regression_{metric}_test.csv'))
    for metric in ['roc_auc', 'f1']:
        table(CLS, metric).to_csv(os.path.join(OUT, f'classification_{metric}_test.csv'))
    print(table(REG, 'rmse').round(3))
