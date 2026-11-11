"""Recompute the distribution / controllability metrics of eval_cfg.py or eval_guidance.py from the saved samples.json (no GPU, no regeneration).

    python conditional/recompute_metrics.py --results results/cfg_dit --data-dir conditional/work

Use it after a change of the metric code (e.g. whitespace-containing SMILES are invalid since they are truncated by RDKit). It rewrites
cells.csv and summary.csv next to samples.json (cells_old.csv / summary_old.csv keep the previous files).
Infilling does not save its samples: rerun eval_infill.py instead.
"""
import argparse
import itertools
import json
import os
import shutil

import numpy as np
import pandas as pd

from common import load_json, read_lines
from diffchemberta.cond_metrics import canonical_set, controllability, distribution_metrics, summarize_cfg, summarize_guidance
from diffchemberta.properties import target_grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--novelty-ref', type=int, default=4000000)
    ap.add_argument('--n-jobs', type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    samples = load_json(os.path.join(a.results, 'samples.json'))
    old = pd.read_csv(os.path.join(a.results, 'cells.csv'))
    names = load_json(os.path.join(a.data_dir, 'scaler.json'))['names']
    train_can = canonical_set(read_lines(os.path.join(a.data_dir, 'smiles.txt'), a.novelty_ref), a.n_jobs) if a.novelty_ref > 0 else None
    for f in ['cells.csv', 'summary.csv']:
        shutil.copy(os.path.join(a.results, f), os.path.join(a.results, f.replace('.csv', '_old.csv')))
    rows = []
    for _, r in old.iterrows():
        if 'quantile' in r:                                      # eval_guidance.py: key '<quantile>|<scale>'
            key = f"{r['quantile']}|{r['scale']}"
            prop = r['property']
            row = {k: r[k] for k in ['property', 'quantile', 'target', 'scale', 'sigma']}
            smi = samples[key]
            row.update(distribution_metrics(smi, train_can))
            row.update(controllability(smi, [prop], [r['target']]))
        else:                                                    # eval_cfg.py: key '<condition>|<scale>|<cell>'
            key = f"{r['condition']}|{r['scale']}|{int(r['cell'])}"
            smi = samples[key]
            tgt = [r.get(f'{n}_target', np.nan) for n in names]
            row = {'condition': r['condition'], 'scale': r['scale'], 'cell': int(r['cell'])}
            row.update(distribution_metrics(smi, train_can))
            row.update(controllability(smi, names, tgt))
        rows.append(row)
    new = pd.DataFrame(rows)
    new.to_csv(os.path.join(a.results, 'cells.csv'), index=False)
    summ = summarize_guidance(new, new['property'].iloc[0]) if 'quantile' in new else summarize_cfg(new)
    summ.to_csv(os.path.join(a.results, 'summary.csv'), index=False)
    print('validity before/after (mean over cells):', round(old.validity.mean(), 4), '->', round(new.validity.mean(), 4))
    print(summ.round(3).to_string())


if __name__ == '__main__':
    main()
