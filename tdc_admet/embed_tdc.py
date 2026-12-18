"""Step 1: frozen features for every SMILES of the 22 tasks, computed once and cached in tdc_admet/emb/<feature>.npy.

    python tdc_admet/embed_tdc.py --models mlm15,mlm50,mdlm,dit,gpt2 --device cuda:0     # torch + transformers + sentencepiece
    python tdc_admet/embed_tdc.py --classical --jobs 16                                   # rdkit: descriptors + ECFP4 (CPU)

Learned models: mean-pooled last-layer states (DiT at t = 0), fp32. Classical references exactly as in the paper: all RDKit 2D descriptors
(inf -> NaN, |x| clipped at 1e15; NaN are imputed with the training median inside probe_tdc.py) and a 2048-bit Morgan fingerprint, radius 2.
Files that already exist are skipped.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, read_all_smiles  # noqa: E402

_MORGAN = None


def _desc(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return [np.nan] * len(Descriptors.descList)
    out = []
    for _, fn in Descriptors.descList:
        try:
            out.append(float(fn(m)))
        except Exception:
            out.append(np.nan)
    return out


def _morgan(smi):
    global _MORGAN
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    from rdkit.Chem import rdFingerprintGenerator
    if _MORGAN is None:
        _MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    m = Chem.MolFromSmiles(smi)
    return np.zeros(2048, dtype=np.uint8) if m is None else _MORGAN.GetFingerprintAsNumPy(m).astype(np.uint8)


def classical(smiles, out_dir, jobs):
    from multiprocessing import Pool
    with Pool(jobs) as pool:
        for kind, fn in (('rdkit', _desc), ('morgan', _morgan)):
            path = os.path.join(out_dir, kind + '.npy')
            if os.path.exists(path):
                print(kind, 'exists, skipped')
                continue
            t0 = time.time()
            X = np.asarray(pool.map(fn, smiles, chunksize=256), dtype=np.float64 if kind == 'rdkit' else np.uint8)
            if kind == 'rdkit':
                X[~np.isfinite(X)] = np.nan
                X = np.clip(X, -1e15, 1e15)
            np.save(path, X)
            print(f'{kind}: {X.shape} in {time.time() - t0:.0f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--models', default='', help='comma-separated subset of mlm15,mlm50,mdlm,dit,gpt2')
    ap.add_argument('--classical', action='store_true')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--jobs', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0, help='debug: only the first N SMILES')
    args = ap.parse_args()

    smiles = read_all_smiles(args.root)
    if args.limit:
        smiles = smiles[:args.limit]
    out_dir = os.path.join(args.root, 'emb')
    os.makedirs(out_dir, exist_ok=True)

    if args.models:
        import torch
        from encoders import Encoder, embed_all
        for key in args.models.split(','):
            path = os.path.join(out_dir, key + '.npy')
            if os.path.exists(path):
                print(key, 'exists, skipped')
                continue
            t0 = time.time()
            enc = Encoder(key)
            X = embed_all(enc, smiles, args.device, args.batch_size)
            np.save(path, X)
            print(f'{key}: {X.shape} in {time.time() - t0:.0f}s', flush=True)
            del enc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if args.classical:
        classical(smiles, out_dir, args.jobs)


if __name__ == '__main__':
    main()
