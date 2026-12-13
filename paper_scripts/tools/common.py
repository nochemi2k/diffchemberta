"""Shared loaders for the manuscript tooling (tables, figures, statistics).

All inputs live in ../data and are copies of the files in the repository folder ../../metrics (same file names):
  best_non_linear_roc_auc_rmse.csv / best_linear_roc_auc_rmse.csv   frozen-embedding probing (XGBoost / linear), held-out ROC-AUC / sigma-normalised RMSE
  best_*_roc_auc_rmse_classical.csv      the same probes on RDKit descriptors and Morgan fingerprints (tools/run_classical_baselines.py)
  classification_roc_auc_test.csv, regression_r2_test.csv, epoch_summary.csv   fine-tuning, test split
  all_generative_metrics_vs_test.csv     MOSES metrics, 'mean \\pm s.d.'
"""
import os
import re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')

MODELS = ['mlm15', 'mlm50', 'mdlm', 'dit', 'gpt2']
LABEL = {'mlm15': 'RoBERTa-MLM-15', 'mlm50': 'RoBERTa-MLM-50', 'mdlm': 'RoBERTa-MDLM',
         'dit': 'DiT-MDLM', 'gpt2': 'GPT-2'}
SHORT = {'mlm15': 'MLM-15', 'mlm50': 'MLM-50', 'mdlm': 'RoBERTa-MDLM', 'dit': 'DiT-MDLM', 'gpt2': 'GPT-2'}
# categorical palette (blue, aqua, orange, violet, magenta); adjacent pairs pass the colour-blind / normal-vision checks
COLOR = {'mlm15': '#2a78d6', 'mlm50': '#1baf7a', 'mdlm': '#eb6834', 'dit': '#6250d6', 'gpt2': '#e87ba4'}

# classical reference features (computed by tools/run_classical_baselines.py with the same splits / probes)
REFS = ['rdkit', 'morgan']
REF_LABEL = {'rdkit': 'RDKit descriptors', 'morgan': 'Morgan FP (ECFP4)'}
REF_COLOR = {'rdkit': '#52514e', 'morgan': '#8f8e89'}
ALL = MODELS + REFS
NAME = {**LABEL, **REF_LABEL}

CLS = ['bbbp', 'bace', 'clintox', 'tox21', 'sider', 'hiv', 'muv']
REG = ['esol', 'freesolv', 'lipo', 'qm7', 'qm8', 'qm9']
TASK_LABEL = {'bbbp': 'BBBP', 'bace': 'BACE', 'clintox': 'ClinTox', 'tox21': 'Tox21', 'sider': 'SIDER',
              'hiv': 'HIV', 'muv': 'MUV', 'esol': 'ESOL', 'freesolv': 'FreeSolv', 'lipo': 'Lipo.',
              'qm7': 'QM7', 'qm8': 'QM8', 'qm9': 'QM9'}


PROBE_FILE = {'xgboost': 'best_non_linear_roc_auc_rmse', 'linear': 'best_linear_roc_auc_rmse'}


def _rename(df, mapping):
    df = df.rename(index=mapping)
    return df.loc[MODELS]


def load_probe(kind):
    """kind in {'xgboost','linear'} -> DataFrame indexed by MODELS, columns CLS+REG."""
    df = pd.read_csv(os.path.join(DATA, PROBE_FILE[kind] + '.csv'), index_col=0)
    return _rename(df, {'roberta-15': 'mlm15', 'roberta-50': 'mlm50', 'mdlm': 'mdlm', 'dit': 'dit', 'gpt2': 'gpt2'})[CLS + REG]


def load_classical(kind):
    """kind in {'xgboost','linear'} -> DataFrame indexed by REFS (held-out ROC-AUC / normalised RMSE, like load_probe)."""
    df = pd.read_csv(os.path.join(DATA, PROBE_FILE[kind] + '_classical.csv'), index_col=0)
    return df.loc[REFS][CLS + REG]


def load_probe_all(kind):
    """Learned embeddings followed by the two classical feature sets."""
    return pd.concat([load_probe(kind), load_classical(kind)])


def load_finetune_all():
    """Fine-tuned test scores (ROC-AUC, R2) plus XGBoost on classical features evaluated on the same test split."""
    c, r = load_finetune()
    ref = pd.read_csv(os.path.join(DATA, 'finetune_comparable_classical_xgboost.csv'), index_col=0).loc[REFS]
    return pd.concat([c, ref[CLS]]), pd.concat([r, ref[REG]])


def load_probe_reg(kind, metric):
    """Regression probe metric on the test split for the learned models (rows MODELS, columns REG).
    metric in {'r2', 'mae'} (R2; MAE/sigma_train) from extract_probe_metrics.py; GPT-2 is NaN until its raw JSONs are processed."""
    tag = {'xgboost': 'non_linear', 'linear': 'linear'}[kind]
    return pd.read_csv(os.path.join(DATA, f'best_{tag}_{metric}.csv'), index_col=0).reindex(MODELS)[REG]


def load_classical_r2(kind):
    """Test-split R2 of the classical features (rows REFS, columns REG)."""
    d = pd.read_csv(os.path.join(DATA, 'classical_per_target.csv'))
    d = d[(d.probe == kind) & d.dataset.isin(REG)].groupby(['features', 'dataset']).test_score.mean().unstack()
    return d.loc[REFS][REG]


def load_finetune_reg(metric):
    """Fine-tuned TEST regression metric ('r2', 'rmse' = RMSE/sigma_train, 'mae' = MAE/sigma_train), mean over the targets of a dataset.
    Read from the raw per-dataset JSON files (finetune/results_finetuned/<model>/<dataset>_random.json), which hold all targets of
    every model (data/finetune_summary_all_targets.csv lacks ten QM9 targets of GPT-2)."""
    import json
    m = {'roberta-mlm-15': 'mlm15', 'roberta-mlm-50': 'mlm50', 'roberta-mdlm': 'mdlm', 'dit-mdlm': 'dit', 'gpt2': 'gpt2'}
    root = os.path.join(HERE, '..', '..', 'finetune', 'results_finetuned')
    out = {}
    for name, short in m.items():
        out[short] = {t: float(np.mean([v['test'][metric] for v in json.load(open(os.path.join(root, name, f'{t}_random.json'))).values()])) for t in REG}
    return pd.DataFrame(out).T.loc[MODELS][REG]


def load_finetune():
    c = pd.read_csv(os.path.join(DATA, 'classification_roc_auc_test.csv'), index_col=0)
    r = pd.read_csv(os.path.join(DATA, 'regression_r2_test.csv'), index_col=0)
    m = {'roberta-mlm-15': 'mlm15', 'roberta-mlm-50': 'mlm50', 'roberta-mdlm': 'mdlm', 'dit-mdlm': 'dit', 'gpt2': 'gpt2'}
    return _rename(c, m)[CLS], _rename(r, m)[REG]


def load_epochs():
    df = pd.read_csv(os.path.join(DATA, 'epoch_summary.csv')).set_index('model')
    m = {'roberta-mlm-15': 'mlm15', 'roberta-mlm-50': 'mlm50', 'roberta-mdlm': 'mdlm', 'dit-mdlm': 'dit', 'gpt2': 'gpt2'}
    return _rename(df, m)


def load_generative():
    """-> (mean, std) DataFrames indexed by MODELS; columns are MOSES metric names."""
    raw = pd.read_csv(os.path.join(DATA, 'all_generative_metrics_vs_test.csv'), index_col=0)
    raw = raw.rename(index={'roberta_15': 'mlm15', 'roberta_50': 'mlm50', 'roberta_mdlm': 'mdlm', 'dit': 'dit', 'gpt2': 'gpt2'}).loc[MODELS]
    pat = re.compile(r'^\s*([-0-9.eE]+)\s*\\pm\s*([-0-9.eE]+)\s*$')
    mean = pd.DataFrame(index=raw.index, columns=raw.columns, dtype=float)
    std = pd.DataFrame(index=raw.index, columns=raw.columns, dtype=float)
    for i in raw.index:
        for c in raw.columns:
            m = pat.match(str(raw.loc[i, c]))
            assert m, (i, c, raw.loc[i, c])
            mean.loc[i, c], std.loc[i, c] = float(m.group(1)), float(m.group(2))
    return mean, std


def ranks_matrix(df_cls, df_reg, reg_higher_is_better=False):  # works for any set of rows
    """Per-task ranks (1 = best) over MODELS; df_cls higher is better."""
    rc = df_cls.rank(axis=0, ascending=False, method='average')
    rr = df_reg.rank(axis=0, ascending=not reg_higher_is_better, method='average')
    return pd.concat([rc, rr], axis=1)
