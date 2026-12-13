"""Collects the held-out XGBoost metric of the DiT-MDLM checkpoints (200k..1M steps) into data/dit_checkpoint_stability.csv.

Reads benchmark/results_test/dit_ckpt/<task>_random_step_<N>.json (steps 200k-800k; benchmark/probe_test_only.py --dit-steps ...)
and benchmark/results_test/dit/<task>_random.json (step 1,000,000). TEST split only. Targets of multi-task datasets
are averaged, exactly as for the final probing tables. Classification: ROC-AUC, regression: RMSE / std(train).
"""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import CLS, REG, DATA, HERE

SRC = os.path.join(HERE, '..', '..', 'benchmark', 'results_test')
STEPS = [200000, 400000, 600000, 800000, 1000000]
rows = []
for t in CLS + REG:
    key, model = ('roc_auc', 'XGBClassifier') if t in CLS else ('rmse', 'XGBRegressor')
    vals = []
    for s in STEPS:
        f = os.path.join(SRC, 'dit', f'{t}_random.json') if s == 1000000 else os.path.join(SRC, 'dit_ckpt', f'{t}_random_step_{s}.json')
        d = json.load(open(f))
        v = [x[key] for x in d['test'][model].values() if x.get(key) is not None]
        vals.append(sum(v) / len(v))
    rows.append([t] + vals)
df = pd.DataFrame(rows, columns=['task'] + [f'step_{s}' for s in STEPS]).set_index('task')
df['sd'] = df[[f'step_{s}' for s in STEPS]].std(axis=1, ddof=1)
df['range'] = df[[f'step_{s}' for s in STEPS]].max(axis=1) - df[[f'step_{s}' for s in STEPS]].min(axis=1)
df.to_csv(os.path.join(DATA, 'dit_checkpoint_stability.csv'))
print(df.round(4))
