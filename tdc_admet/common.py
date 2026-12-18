"""TDC ADMET benchmark group: task table, splits and metrics shared by all scripts of this folder.

The 22 tasks, their metrics and the protocol follow the TDC ADMET group (Huang et al., NeurIPS Datasets & Benchmarks 2021):
  * the test set of every task is fixed (a scaffold split made by TDC);
  * the remaining molecules are split into train/validation by TDC's default scaffold split, 87.5 / 12.5 %, for the five official
    seeds 1-5 (group.get_train_valid_split(benchmark, split_type='default', seed=seed));
  * a result is mean +- s.d. of the test metric over the five seeds.
Metric names are TDC's: mae (lower is better), roc-auc, pr-auc (= average precision), spearman.

Target handling (identical for every model and feature set):
  * the four tasks scored with Spearman (strictly positive, heavy-tailed pharmacokinetic quantities) are trained on log(1 + y); the
    metric is rank based, so this changes only the training target;
  * regression targets are standardised with the training mean and s.d. inside the neural heads (not needed for XGBoost / Ridge).
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(ROOT, '..'))
SEEDS = [1, 2, 3, 4, 5]

# (name as in TDC, metric)
TASKS = [
    ('Caco2_Wang', 'mae'), ('HIA_Hou', 'roc-auc'), ('Pgp_Broccatelli', 'roc-auc'), ('Bioavailability_Ma', 'roc-auc'),
    ('Lipophilicity_AstraZeneca', 'mae'), ('Solubility_AqSolDB', 'mae'), ('BBB_Martins', 'roc-auc'), ('PPBR_AZ', 'mae'),
    ('VDss_Lombardo', 'spearman'), ('CYP2D6_Veith', 'pr-auc'), ('CYP3A4_Veith', 'pr-auc'), ('CYP2C9_Veith', 'pr-auc'),
    ('CYP2D6_Substrate_CarbonMangels', 'pr-auc'), ('CYP3A4_Substrate_CarbonMangels', 'roc-auc'),
    ('CYP2C9_Substrate_CarbonMangels', 'pr-auc'), ('Half_Life_Obach', 'spearman'), ('Clearance_Microsome_AZ', 'spearman'),
    ('Clearance_Hepatocyte_AZ', 'spearman'), ('hERG', 'roc-auc'), ('AMES', 'roc-auc'), ('DILI', 'roc-auc'), ('LD50_Zhu', 'mae'),
]
METRIC = dict(TASKS)
TASK_NAMES = [t for t, _ in TASKS]
LOG1P_TASKS = {t for t, m in TASKS if m == 'spearman'}
SHORT = {'Caco2_Wang': 'Caco2', 'HIA_Hou': 'HIA', 'Pgp_Broccatelli': 'Pgp', 'Bioavailability_Ma': 'Bioavail.',
         'Lipophilicity_AstraZeneca': 'Lipophil.', 'Solubility_AqSolDB': 'Solub.', 'BBB_Martins': 'BBB', 'PPBR_AZ': 'PPBR',
         'VDss_Lombardo': 'VDss', 'CYP2D6_Veith': 'CYP2D6', 'CYP3A4_Veith': 'CYP3A4', 'CYP2C9_Veith': 'CYP2C9',
         'CYP2D6_Substrate_CarbonMangels': 'CYP2D6 sub.', 'CYP3A4_Substrate_CarbonMangels': 'CYP3A4 sub.',
         'CYP2C9_Substrate_CarbonMangels': 'CYP2C9 sub.', 'Half_Life_Obach': 'Half-life', 'Clearance_Microsome_AZ': 'Cl. microsome',
         'Clearance_Hepatocyte_AZ': 'Cl. hepatocyte', 'hERG': 'hERG', 'AMES': 'AMES', 'DILI': 'DILI', 'LD50_Zhu': 'LD50'}


def is_classification(task):
    return METRIC[task] in ('roc-auc', 'pr-auc')


def higher_is_better(task):
    return METRIC[task] != 'mae'


def score(metric, y_true, y_pred):
    """Same functions as tdc.Evaluator: roc-auc = roc_auc_score, pr-auc = average_precision_score, spearman = spearmanr[0], mae."""
    from scipy import stats
    from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    try:
        if metric == 'roc-auc':
            return float(roc_auc_score(y_true.astype(int), y_pred))
        if metric == 'pr-auc':
            return float(average_precision_score(y_true.astype(int), y_pred))
        if metric == 'spearman':
            return float(stats.spearmanr(y_true, y_pred)[0])
        if metric == 'mae':
            return float(mean_absolute_error(y_true, y_pred))
    except ValueError:  # one class only
        return float('nan')
    raise ValueError(metric)


def transform_y(task, y):
    y = np.asarray(y, dtype=np.float64)
    return np.log1p(y) if task in LOG1P_TASKS else y


def task_dir(root, task):
    return os.path.join(root, 'data', task)


def load_task(root, task, seed):
    """Returns train, val, test DataFrames with columns smiles, y (y already transformed for the log1p tasks)."""
    d = task_dir(root, task)
    out = []
    for f in (f'seed{seed}_train.csv', f'seed{seed}_val.csv', 'test.csv'):
        df = pd.read_csv(os.path.join(d, f))
        df['y'] = transform_y(task, df['y'].values)
        out.append(df)
    return tuple(out)


def read_all_smiles(root):
    with open(os.path.join(root, 'data', 'all_smiles.txt')) as fp:
        return [line.rstrip('\n') for line in fp]


def load_embeddings(root, feature):
    """(N, D) array aligned with all_smiles.txt, written by embed_tdc.py."""
    return np.load(os.path.join(root, 'emb', feature + '.npy'))


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fp:
        json.dump(obj, fp)
    os.replace(tmp, path)
