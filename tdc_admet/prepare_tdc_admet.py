"""Step 0 (needs internet + PyTDC): writes the 22 TDC ADMET tasks with the official splits to tdc_admet/data.

    pip install PyTDC            # if it is not installed yet
    python tdc_admet/prepare_tdc_admet.py

Layout written (smiles, y, id):
    data/<task>/test.csv                       fixed test set (identical for every seed)
    data/<task>/seed{1..5}_{train,val}.csv     group.get_train_valid_split(benchmark=<task>, split_type='default', seed=seed)
    data/all_smiles.txt                        unique SMILES of all files (embeddings are computed once for this list)
    data/tasks.json                            sizes, metric (ours and TDC's), PyTDC version, overlap checks
The raw TDC download goes to tdc_admet/raw (about 100 MB).
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import METRIC, ROOT, SEEDS, TASK_NAMES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--raw', default=None, help='TDC download folder (default <root>/raw)')
    args = ap.parse_args()

    import tdc
    from tdc.benchmark_group import admet_group
    try:
        from tdc.metadata import bm_metric_names
        tdc_metric = {k.lower(): v for k, v in bm_metric_names['admet_group'].items()} if isinstance(bm_metric_names['admet_group'], dict) else {}
    except Exception:  # metadata layout differs between versions: the check below is then skipped
        tdc_metric = {}

    group = admet_group(path=args.raw or os.path.join(args.root, 'raw'))
    info, all_smiles = {}, set()
    for name in TASK_NAMES:
        bench = group.get(name)
        test = bench['test'].rename(columns={'Drug': 'smiles', 'Y': 'y', 'Drug_ID': 'id'})[['id', 'smiles', 'y']]
        out_dir = os.path.join(args.root, 'data', name)
        os.makedirs(out_dir, exist_ok=True)
        test.to_csv(os.path.join(out_dir, 'test.csv'), index=False)
        sizes = {'test': len(test)}
        all_smiles.update(test.smiles)
        for seed in SEEDS:
            train, val = group.get_train_valid_split(benchmark=bench['name'], split_type='default', seed=seed)
            for part, df in (('train', train), ('val', val)):
                df = df.rename(columns={'Drug': 'smiles', 'Y': 'y', 'Drug_ID': 'id'})[['id', 'smiles', 'y']]
                df.to_csv(os.path.join(out_dir, f'seed{seed}_{part}.csv'), index=False)
                all_smiles.update(df.smiles)
                sizes[f'seed{seed}_{part}'] = len(df)
        tv = set(bench['train_val']['Drug'])
        t = tdc_metric.get(bench['name'].lower())
        info[name] = {'metric': METRIC[name], 'tdc_metric': t, 'n_train_val': len(tv), 'sizes': sizes,
                      'test_smiles_also_in_train_val': len(set(test.smiles) & tv)}
        if t is not None and t != METRIC[name]:
            print(f'WARNING: metric of {name} is {t!r} in TDC but {METRIC[name]!r} in common.py - fix common.TASKS')
        print(f"{name:34s} {METRIC[name]:9s} train_val {len(tv):6d}  test {len(test):5d}")

    with open(os.path.join(args.root, 'data', 'all_smiles.txt'), 'w') as fp:
        fp.write('\n'.join(sorted(all_smiles)) + '\n')
    with open(os.path.join(args.root, 'data', 'tasks.json'), 'w') as fp:
        json.dump({'pytdc_version': getattr(tdc, '__version__', 'unknown'), 'seeds': SEEDS, 'tasks': info}, fp, indent=2)
    print(f'{len(all_smiles)} unique SMILES; wrote {args.root}/data')


if __name__ == '__main__':
    main()
