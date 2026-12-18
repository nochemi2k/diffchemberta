"""Decoding sweep, step 2 of 2: MOSES metrics for every setting produced by generate_sweep.py (MOSES / molsets environment).

Same protocol as notebooks/generation_benchmarking.ipynb: moses.get_all_metrics(gen, test=test_100k_subset, ...), default MOSES
scaffold-test set and MOSES train set for novelty. The statistics of the test subset are computed once and reused for every setting.
FCD depends on the number of molecules, so keep --n-samples of the sweep equal to the 50k of the main benchmark when the sweep's
centre point should reproduce the main table.

Example:
    python decoding_sweep/eval_sweep.py --run decoding_sweep/runs/mdlm --test test_100k_subset.txt --n-jobs 16
Writes <run>/metrics/<tag>.json (resumable) and <run>/sweep_results.csv (timing + MOSES metrics, one row per setting).
"""
import argparse
import glob
import json
import os
import pickle
import csv
import warnings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='decoding_sweep/runs/mdlm')
    ap.add_argument('--test', default='test_100k_subset.txt')
    ap.add_argument('--n-jobs', type=int, default=16)
    ap.add_argument('--device', default='cpu', help="device for FCD (the main benchmark used the default 'cpu')")
    ap.add_argument('--min-valid', type=int, default=1000, help='below this number of valid molecules only validity is reported')
    args = ap.parse_args()

    import moses
    from moses.metrics.metrics import compute_intermediate_statistics, fraction_valid, remove_invalid

    os.makedirs(os.path.join(args.run, 'metrics'), exist_ok=True)
    with open(args.test) as fp:
        test = [line.strip() for line in fp if line.strip()]

    ptest_path = os.path.join(args.run, 'ptest_stats.pkl')
    if os.path.exists(ptest_path):
        with open(ptest_path, 'rb') as fp:
            ptest = pickle.load(fp)
    else:
        print(f'computing statistics of the test subset ({len(test)} molecules) ...', flush=True)
        ptest = compute_intermediate_statistics(test, n_jobs=args.n_jobs, device=args.device)
        with open(ptest_path, 'wb') as fp:
            pickle.dump(ptest, fp)

    for path in sorted(glob.glob(os.path.join(args.run, 'samples', '*.json'))):
        name = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(args.run, 'metrics', name + '.json')
        if os.path.exists(out_path):
            continue
        with open(path) as fp:
            gen = json.load(fp)
        n_valid = len(remove_invalid(gen, canonize=False))
        if n_valid < args.min_valid:
            metrics = {'valid': fraction_valid(gen, n_jobs=args.n_jobs)}
            print(f'{name}: only {n_valid} valid molecules, MOSES metrics skipped')
        else:
            k = [x for x in (1000, 10000, 50000) if x <= len(gen)]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)  # "Can't compute unique@k" when fewer valid than k, as in the main run
                metrics = moses.get_all_metrics(gen=gen, test=test, ptest=ptest, k=k, n_jobs=args.n_jobs, device=args.device)
        metrics = {key: float(v) for key, v in metrics.items()}
        with open(out_path, 'w') as fp:
            json.dump(metrics, fp, indent=2)
        print(name, {key: round(v, 4) for key, v in metrics.items()}, flush=True)

    timing = {}
    with open(os.path.join(args.run, 'timing.jsonl')) as fp:
        for line in fp:
            if line.strip():
                rec = json.loads(line)
                timing[rec['tag']] = rec  # last record of a tag wins
    rows = []
    for tag, rec in timing.items():
        mpath = os.path.join(args.run, 'metrics', tag + '.json')
        if os.path.exists(mpath):
            with open(mpath) as fp:
                rec = dict(rec, **json.load(fp))
        rows.append(rec)
    rows.sort(key=lambda r: (r['steps'], r['temperature'], r['top_k']))
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    out = os.path.join(args.run, 'sweep_results.csv')
    with open(out, 'w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=['tag'] + [c for c in cols if c != 'tag'], restval='')
        w.writeheader()
        w.writerows(rows)
    print('wrote', out, f'({len(rows)} settings)')


if __name__ == '__main__':
    main()
