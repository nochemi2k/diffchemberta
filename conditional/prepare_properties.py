"""Step 0. Compute RDKit properties for a subset of the pre-training SMILES (they are the conditions of the fine-tuning).

    python conditional/prepare_properties.py --train data/train.txt --n 4000000 --props logp qed --out-dir conditional/work

Writes   <out>/smiles.txt            valid molecules of the subset (train.txt is already shuffled, the first n lines are used)
         <out>/props.npy             (N, K) raw property values
         <out>/scaler.json           z-score statistics (the DiT conditions are standardised)
         <out>/bins.json             quantile bins of the GPT-2 baseline (n_bins per property)
         <out>/holdout_smiles.txt    molecules of --test (data/test.txt) used for novelty / reference statistics
"""
import argparse
import os

import numpy as np

from common import read_lines
from diffchemberta.gpt2_cond import BinSpec
from diffchemberta.properties import PropertyScaler, compute_properties


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--test', default=None)
    ap.add_argument('--n', type=int, default=4_000_000)
    ap.add_argument('--n-test', type=int, default=20000)
    ap.add_argument('--props', nargs='+', default=['logp', 'qed'])
    ap.add_argument('--n-bins', type=int, default=40)
    ap.add_argument('--n-jobs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    smiles = read_lines(a.train, a.n)
    print(f'{len(smiles)} SMILES read; computing {a.props} with {a.n_jobs} processes', flush=True)
    props = compute_properties(smiles, a.props, n_jobs=a.n_jobs)
    ok = np.isfinite(props).all(axis=1)
    smiles = [s for s, o in zip(smiles, ok) if o]
    props = props[ok]
    print(f'{len(smiles)} valid molecules')
    with open(os.path.join(a.out_dir, 'smiles.txt'), 'w') as fp:
        fp.write('\n'.join(smiles) + '\n')
    np.save(os.path.join(a.out_dir, 'props.npy'), props.astype(np.float32))
    scaler = PropertyScaler.fit(a.props, props)
    scaler.save(os.path.join(a.out_dir, 'scaler.json'))
    import json
    with open(os.path.join(a.out_dir, 'bins.json'), 'w') as fp:
        json.dump(BinSpec.fit(a.props, props, a.n_bins).to_dict(), fp)
    for k, n in enumerate(a.props):
        q = np.quantile(props[:, k], [0.01, 0.1, 0.5, 0.9, 0.99])
        print(f'{n}: mean {props[:, k].mean():.3f} std {props[:, k].std():.3f} quantiles(1,10,50,90,99%) {np.round(q, 3).tolist()}')
    if a.test:
        test = read_lines(a.test, a.n_test)
        with open(os.path.join(a.out_dir, 'holdout_smiles.txt'), 'w') as fp:
            fp.write('\n'.join(test) + '\n')
        print(f'{len(test)} held-out SMILES written')


if __name__ == '__main__':
    main()
