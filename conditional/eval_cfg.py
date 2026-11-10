"""Step 2. Property-conditional generation: controllability and the guidance-scale trade-off.

    # DiT-MDLM with classifier-free guidance
    python conditional/eval_cfg.py --model-kind dit  --checkpoint checkpoints/dit-mdlm-cond/checkpoint_step_30000.pt --model-config model_config.json \
        --tokenizer checkpoints/chembl_sp_bpe.model --data-dir conditional/work --out-dir results/cfg_dit --steps 50 --temperature 0.8 --top-k 50
    # GPT-2 baseline (prefix tokens + classifier-free guidance on the logits)
    python conditional/eval_cfg.py --model-kind gpt2 --checkpoint checkpoints/gpt2-cond/checkpoint-30000 --tokenizer-eos checkpoints/chembl_sp_bpe_with_eos.model \
        --data-dir conditional/work --out-dir results/cfg_gpt2 --temperature 0.8 --top-k 50

Use for --steps / --temperature / --top-k the decoding settings that were selected for each model in the generation benchmark.
For every condition (a property or a pair of properties), every target on the quantile grid of the training distribution and every guidance
scale w it draws --n-per-cell molecules and reports validity, uniqueness, novelty, internal diversity, and the achieved properties (mean,
std, MAE to the target, computed with RDKit). summary.csv aggregates per (condition, scale): mean MAE, Pearson / Spearman correlation between
requested and achieved mean values, and the distribution metrics.
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from common import length_hist, load_json, pick_device, read_lines, seed_everything
from diffchemberta.cond_dit import build_conditional_dit
from diffchemberta.cond_metrics import canonical, controllability, distribution_metrics
from diffchemberta.cond_train import SPTokenizer
from diffchemberta.gpt2_cond import BinSpec, CondVocab, sample_gpt2
from diffchemberta.properties import PropertyScaler, target_grid
from diffchemberta.sampling import decode_batch, dit_logits_fn, sample_diffusion, sample_lengths, unconditional_template


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else float('nan')


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-kind', choices=['dit', 'gpt2'], required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--model-config', default=None)
    ap.add_argument('--tokenizer', default=None)
    ap.add_argument('--tokenizer-eos', default=None)
    ap.add_argument('--data-dir', required=True, help='output of prepare_properties.py (props.npy, scaler.json, smiles.txt)')
    ap.add_argument('--cond-dir', default=None, help='folder with scaler.json (dit) or cond_config.json (gpt2); default: parent folder of the checkpoint')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--conditions', nargs='+', default=['logp', 'qed', 'logp,qed'])
    ap.add_argument('--quantiles', type=float, nargs='+', default=[0.1, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument('--joint-quantiles', type=float, nargs='+', default=[0.1, 0.5, 0.9])
    ap.add_argument('--scales', type=float, nargs='+', default=[0.0, 1.0, 2.0, 3.0, 5.0])
    ap.add_argument('--n-per-cell', type=int, default=1000)
    ap.add_argument('--batch-size', type=int, default=500)
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--top-k', type=int, default=50)
    ap.add_argument('--length-hist', default='train_lens_hist.json')
    ap.add_argument('--max-length', type=int, default=256)
    ap.add_argument('--novelty-ref', type=int, default=300000, help='number of training molecules used as novelty reference (0 = skip)')
    ap.add_argument('--device', default=None)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    seed_everything(a.seed)
    device = pick_device(a.device)
    os.makedirs(a.out_dir, exist_ok=True)
    cond_dir = a.cond_dir or os.path.dirname(a.checkpoint.rstrip('/'))

    props_raw = np.load(os.path.join(a.data_dir, 'props.npy')).astype(np.float64)
    ref = load_json(os.path.join(a.data_dir, 'scaler.json'))
    names = ref['names']
    K = len(names)
    print('properties:', names)
    train_can = None
    if a.novelty_ref > 0:
        print('canonicalising novelty reference...', flush=True)
        train_can = {canonical(s) for s in read_lines(os.path.join(a.data_dir, 'smiles.txt'), a.novelty_ref)}
    hist = length_hist(a.length_hist)
    use_cuda = device.startswith('cuda')

    if a.model_kind == 'dit':
        scaler = PropertyScaler.load(os.path.join(cond_dir, 'scaler.json'))
        cfg = load_json(a.model_config)['dit']
        model = build_conditional_dit(cfg, n_props=K, checkpoint_path=a.checkpoint).to(device).eval()
        tok = SPTokenizer(a.tokenizer)
    else:
        from transformers import GPT2LMHeadModel
        cc = load_json(os.path.join(cond_dir, 'cond_config.json'))
        bins = BinSpec.from_dict(cc['bins'])
        tok = SPTokenizer(a.tokenizer_eos)
        cv = CondVocab(cc['base_vocab'], K, cc['n_bins'])
        model = GPT2LMHeadModel.from_pretrained(a.checkpoint).to(device).eval()
        assert cc['props'] == names

    def mk_gen(seed):
        return torch.Generator(device=device).manual_seed(int(seed))

    def generate(target_vec, keep_vec, w, n, gen, lrng):
        """target_vec: raw property values (K,), keep_vec: bool (K,) which properties are conditioned."""
        out = []
        for start in range(0, n, a.batch_size):
            B = min(a.batch_size, n - start)
            if a.model_kind == 'dit':
                lens = sample_lengths(hist, B, a.max_length, lrng)
                ids, am = unconditional_template(lens, tok.mask_id, tok.pad_id, device)
                z = torch.as_tensor(scaler.transform(np.where(keep_vec, target_vec, scaler.mean)), dtype=torch.float32, device=device)[None].repeat(B, 1)
                keep = torch.as_tensor(keep_vec, device=device)[None].repeat(B, 1)
                res = sample_diffusion(dit_logits_fn(model, z, keep, 'cuda' if use_cuda else None), ids, am, tok.mask_id, tok.pad_id,
                                       steps=a.steps, temperature=a.temperature, top_k=a.top_k,
                                       null_logits_fn=dit_logits_fn(model, None, None, 'cuda' if use_cuda else None), cfg_scale=w, generator=gen)
                out += decode_batch(tok, res, am)
            else:
                bi = bins.to_bins(target_vec[None])
                keep = np.tile(keep_vec[None], (B, 1))
                bos = torch.full((B, 1), tok.bos_id, device=device)
                pr = torch.cat([bos, torch.as_tensor(cv.prompt(np.tile(bi, (B, 1)), keep), device=device)], 1)
                nu = torch.cat([bos, torch.as_tensor(cv.prompt(np.tile(bi, (B, 1)), np.zeros_like(keep)), device=device)], 1)
                toks = sample_gpt2(model, pr, cc['base_vocab'], tok.eos_id, tok.pad_id, tok.bos_id, max_new=a.max_length, temperature=a.temperature,
                                   top_k=a.top_k, null_prompt=nu, cfg_scale=w, generator=gen)
                out += [tok.decode(t) for t in toks]
        return out

    quant_grid = target_grid(props_raw, a.quantiles)                  # (Q, K)
    joint_grid = target_grid(props_raw, a.joint_quantiles)            # (Qj, K)
    rows, sample_dump = [], {}
    t0 = time.time()
    # unconditional reference (all properties dropped)
    smi = generate(np.zeros(K), np.zeros(K, dtype=bool), 0.0, a.n_per_cell, mk_gen(a.seed), np.random.default_rng(a.seed))
    row = {'condition': 'none', 'scale': 0.0, 'cell': 0, **distribution_metrics(smi, train_can), **controllability(smi, names, [np.nan] * K)}
    rows.append(row)
    sample_dump['none|0.0|0'] = smi
    for cond in a.conditions:
        cnames = cond.split(',')
        idx = [names.index(n) for n in cnames]
        grid = quant_grid[:, idx] if len(idx) == 1 else joint_grid[:, idx]
        cells = list(itertools.product(*[grid[:, j] for j in range(len(idx))]))
        for w in a.scales:
            for ci, cell in enumerate(cells):
                tv = np.zeros(K)
                keep = np.zeros(K, dtype=bool)
                tgt = [np.nan] * K
                for j, k in enumerate(idx):
                    tv[k], keep[k], tgt[k] = cell[j], True, cell[j]
                smi = generate(tv, keep, w, a.n_per_cell, mk_gen(a.seed + 1000 * ci), np.random.default_rng(a.seed + 1000 * ci))
                row = {'condition': cond, 'scale': w, 'cell': ci, **distribution_metrics(smi, train_can), **controllability(smi, names, tgt)}
                rows.append(row)
                sample_dump[f'{cond}|{w}|{ci}'] = smi
                print(f'{cond:8s} w={w:<4} cell {ci:2d} target {np.round(cell, 2).tolist()} valid {row["validity"]:.3f} '
                      + ' '.join(f'{n} {row[n + "_mean"]:.2f}' for n in names) + f'  [{time.time() - t0:.0f}s]', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out_dir, 'cells.csv'), index=False)
    with open(os.path.join(a.out_dir, 'samples.json'), 'w') as fp:
        json.dump(sample_dump, fp)

    summ = []
    for (cond, w), g in df[df.condition != 'none'].groupby(['condition', 'scale']):
        s = {'condition': cond, 'scale': w, 'validity': g.validity.mean(), 'uniqueness': g.uniqueness.mean(), 'intdiv1': g.intdiv1.mean()}
        if 'novelty' in g:
            s['novelty'] = g.novelty.mean()
        for n in cond.split(','):
            s[f'{n}_mae'] = g[f'{n}_mae'].mean()
            s[f'{n}_pearson'] = pearson(g[f'{n}_target'].values, g[f'{n}_mean'].values)
            s[f'{n}_spearman'] = spearman(g[f'{n}_target'].values, g[f'{n}_mean'].values)
        summ.append(s)
    pd.DataFrame(summ).to_csv(os.path.join(a.out_dir, 'summary.csv'), index=False)
    print(pd.DataFrame(summ).round(3).to_string())


if __name__ == '__main__':
    main()
