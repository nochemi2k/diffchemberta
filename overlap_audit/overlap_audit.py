"""Overlap audit: how many generated / reference / downstream molecules already occur in the pre-training corpus?

Python >= 3.8, RDKit. The corpus is streamed once (multiprocessing); every corpus line is canonicalised with RDKit (the corpus file is
de-duplicated as raw strings only, so identical molecules may be written differently) and looked up in the set of query molecules.
Two keys are used: canonical isomeric SMILES (stereo-sensitive) and canonical SMILES without stereochemistry.

Query sets (all canonicalised the same way):
  --generated NAME=file.json   list of generated SMILES (e.g. mdlm=roberta_mdlm_200k_samples_best_params.json); validity, unique valid and
                               novelty against the FULL corpus are reported
  --reference NAME=file.txt    one SMILES per line (MOSES train / test / scaffold test, test_100k_subset.txt, ...)
  --moleculenet DIR            benchmark/datasets/*_{train,val,test}_random.csv (column `smiles`): overlap of every dataset split with the corpus

    python overlap_audit/overlap_audit.py --corpus data/train.txt --jobs 32 --out overlap_audit/out \
        --generated mdlm=roberta_mdlm_200k_samples_best_params.json dit=dit_200k_samples_best_params.json \
                    mlm50=roberta_50_200k_samples_best_params.json mlm15=roberta_15_200k_samples_best_params.json gpt2=gpt2_200k_samples_best_params.json \
        --reference moses_train="train (1).txt" test_100k=test_100k_subset.txt --moleculenet benchmark/datasets

Writes overlap_summary.csv (one row per query set) and matches/<set>.txt (the canonical SMILES found in the corpus, to exclude them in a sensitivity analysis).
"""
import argparse
import csv
import glob
import json
import multiprocessing as mp
import os
import time

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

ISO, FLAT = None, None


def keys(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None, None
    return Chem.MolToSmiles(m, isomericSmiles=True), Chem.MolToSmiles(m, isomericSmiles=False)


def init(iso, flat):
    global ISO, FLAT
    ISO, FLAT = iso, flat


def scan(lines):
    found_iso, found_flat = set(), set()
    for line in lines:
        s = line.strip().split(' ')[0].split('\t')[0]
        if not s:
            continue
        a, b = keys(s)
        if a is None:
            continue
        if a in ISO:
            found_iso.add(a)
        if b in FLAT:
            found_flat.add(b)
    return found_iso, found_flat


def chunks(path, size):
    buf = []
    with open(path) as fp:
        for line in fp:
            buf.append(line)
            if len(buf) >= size:
                yield buf
                buf = []
    if buf:
        yield buf


def load_query(args):
    sets = {}
    for item in args.generated or []:
        name, path = item.split('=', 1)
        with open(path) as fp:
            sets['gen:' + name] = ('generated', json.load(fp))
    for item in args.reference or []:
        name, path = item.split('=', 1)
        with open(path) as fp:
            sets['ref:' + name] = ('reference', [l.strip().split(' ')[0] for l in fp if l.strip()])
    if args.moleculenet:
        for path in sorted(glob.glob(os.path.join(args.moleculenet, '*_random.csv'))):
            name = os.path.basename(path)[:-len('_random.csv')]
            with open(path) as fp:
                sets['mn:' + name] = ('moleculenet', [row['smiles'] for row in csv.DictReader(fp)])
    return sets


def main():
    global ISO, FLAT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--corpus', required=True, help='pre-training corpus (data/train.txt); several files: repeat the option', action='append')
    ap.add_argument('--generated', nargs='*')
    ap.add_argument('--reference', nargs='*')
    ap.add_argument('--moleculenet')
    ap.add_argument('--jobs', type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument('--chunk', type=int, default=20000)
    ap.add_argument('--out', default='overlap_audit/out')
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, 'matches'), exist_ok=True)

    sets = load_query(args)
    canon = {}
    ISO, FLAT = set(), set()
    for name, (kind, smiles) in sets.items():
        ks = [keys(s) for s in smiles]
        canon[name] = ks
        for a, b in ks:
            if a is not None:
                ISO.add(a)
                FLAT.add(b)
    print('query molecules (unique canonical): %d isomeric, %d flat' % (len(ISO), len(FLAT)), flush=True)

    found_iso, found_flat = set(), set()
    t0, n_done = time.time(), 0
    with mp.Pool(args.jobs, initializer=init, initargs=(ISO, FLAT)) as pool:
        for path in args.corpus:
            for fi, ff in pool.imap_unordered(scan, chunks(path, args.chunk), chunksize=1):
                found_iso |= fi
                found_flat |= ff
                n_done += args.chunk
                if (n_done // args.chunk) % 500 == 0:
                    print('  %d corpus lines, %.0f s, %d / %d query molecules found' % (n_done, time.time() - t0, len(found_iso), len(ISO)), flush=True)

    rows = []
    for name, (kind, smiles) in sets.items():
        ks = canon[name]
        valid = [(a, b) for a, b in ks if a is not None]
        uniq = set(a for a, _ in valid)
        uniq_flat = set(b for _, b in valid)
        in_iso = [a for a, _ in valid if a in found_iso]
        row = {'set': name, 'kind': kind, 'n': len(smiles), 'n_valid': len(valid), 'n_unique_valid': len(uniq),
               'frac_valid_in_corpus': len(in_iso) / max(1, len(valid)),
               'frac_unique_in_corpus': len(uniq & found_iso) / max(1, len(uniq)),
               'frac_unique_in_corpus_no_stereo': len(uniq_flat & found_flat) / max(1, len(uniq_flat)),
               'novelty_vs_corpus_unique': 1 - len(uniq & found_iso) / max(1, len(uniq))}
        rows.append(row)
        with open(os.path.join(args.out, 'matches', name.replace(':', '_') + '.txt'), 'w') as fp:
            fp.write('\n'.join(sorted(uniq & found_iso)) + '\n')
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    with open(os.path.join(args.out, 'overlap_summary.csv'), 'w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('wrote', os.path.join(args.out, 'overlap_summary.csv'))


if __name__ == '__main__':
    main()
