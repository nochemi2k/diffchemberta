"""Step 2 of 3 (MOSES / molsets environment, Python 3.9 compatible): MOSES metrics + valid-unique yield for every setting of generate_compare.py.

Same protocol as decoding_sweep/eval_sweep.py and notebooks/generation_benchmarking.ipynb: moses.get_all_metrics(gen, test=test_100k_subset, ...)
with the default MOSES scaffold-test set and MOSES train set (novelty). Writes <runs>/<model>/metrics/<tag>.json (resumable) and <runs>/compare_results.csv
(one row per setting: timing, MOSES metrics, n_valid, n_unique_valid, yield_unique_valid = unique valid molecules per generated molecule,
sec_per_1k_valid_unique = sampling seconds needed per 1,000 unique valid molecules).

    python generation_compare/eval_compare.py --runs generation_compare/runs --test test_100k_subset.txt --n-jobs 16
"""
import argparse
import csv
import glob
import json
import os
import pickle
import warnings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default='generation_compare/runs')
    ap.add_argument('--test', default='test_100k_subset.txt')
    ap.add_argument('--n-jobs', type=int, default=16)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--min-valid', type=int, default=1000)
    args = ap.parse_args()

    import moses
    from moses.metrics.metrics import compute_intermediate_statistics, fraction_valid, remove_invalid

    with open(args.test) as fp:
        test = [line.strip() for line in fp if line.strip()]
    ptest_path = os.path.join(args.runs, 'ptest_stats.pkl')
    if os.path.exists(ptest_path):
        with open(ptest_path, 'rb') as fp:
            ptest = pickle.load(fp)
    else:
        print('computing statistics of the test subset (%d molecules) ...' % len(test), flush=True)
        ptest = compute_intermediate_statistics(test, n_jobs=args.n_jobs, device=args.device)
        with open(ptest_path, 'wb') as fp:
            pickle.dump(ptest, fp)

    rows = []
    for run in sorted(d for d in glob.glob(os.path.join(args.runs, '*')) if os.path.isdir(d)):
        os.makedirs(os.path.join(run, 'metrics'), exist_ok=True)
        timing = {}
        tpath = os.path.join(run, 'timing.jsonl')
        if os.path.exists(tpath):
            with open(tpath) as fp:
                for line in fp:
                    if line.strip():
                        rec = json.loads(line)
                        timing[rec['tag']] = rec
        for path in sorted(glob.glob(os.path.join(run, 'samples', '*.json'))):
            name = os.path.splitext(os.path.basename(path))[0]
            out_path = os.path.join(run, 'metrics', name + '.json')
            with open(path) as fp:
                gen = json.load(fp)
            if os.path.exists(out_path):
                with open(out_path) as fp:
                    metrics = json.load(fp)
            else:
                valid = remove_invalid(gen, canonize=True)
                metrics = {'n_valid': float(len(valid)), 'n_unique_valid': float(len(set(valid)))}
                if len(valid) < args.min_valid:
                    metrics['valid'] = fraction_valid(gen, n_jobs=args.n_jobs)
                    print('%s: only %d valid molecules, MOSES metrics skipped' % (name, len(valid)))
                else:
                    k = [x for x in (1000, 10000, 50000) if x <= len(gen)]
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', UserWarning)
                        m = moses.get_all_metrics(gen=gen, test=test, ptest=ptest, k=k, n_jobs=args.n_jobs, device=args.device)
                    metrics.update({key: float(v) for key, v in m.items()})
                with open(out_path, 'w') as fp:
                    json.dump(metrics, fp, indent=2)
                print(name, {key: round(v, 4) for key, v in metrics.items()}, flush=True)
            rec = dict(timing.get(name, {'tag': name}), run=os.path.basename(run))
            rec.update(metrics)
            n = float(rec.get('n', len(gen)))
            rec['yield_unique_valid'] = metrics['n_unique_valid'] / n
            if rec.get('sec_per_1k_mean') and metrics['n_unique_valid'] > 0:
                rec['sec_per_1k_valid_unique'] = float(rec['sec_per_1k_mean']) * n / metrics['n_unique_valid']
            rows.append(rec)

    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    out = os.path.join(args.runs, 'compare_results.csv')
    with open(out, 'w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=cols, restval='')
        w.writeheader()
        w.writerows(rows)
    print('wrote', out, '(%d settings)' % len(rows))


if __name__ == '__main__':
    main()
