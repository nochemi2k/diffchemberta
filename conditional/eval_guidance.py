"""Step 4b. Predictor-guided generation: the generator (pre-trained DiT-MDLM, NOT fine-tuned) is steered by a property predictor trained
on the same pre-trained backbone with few labels (finetune_predictor.py).

    python conditional/eval_guidance.py --checkpoint checkpoints/dit-mdlm/checkpoint_step_1000000.pt --predictor checkpoints/predictor-qed-2000/predictor.pt \
        --model-config model_config.json --tokenizer checkpoints/chembl_sp_bpe.model --data-dir conditional/work --out-dir results/guidance_qed_2000 \
        --quantiles 0.1 0.5 0.9 --scales 0 5 10 20 40 --sigma 0.5 --steps 50 --temperature 0.8 --top-k 50

At every reverse step the logits of the masked positions get the term  w * grad_e log N(y*; mu(z_t, t), sigma^2) . (E[v] - e_current)
(first-order Taylor guidance in the predictor's embedding space). The achieved property is computed with RDKit on the valid samples, so
it is an exact, predictor-independent measurement when the property is computable (qed, logp, mw). w = 0 is unguided generation.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from common import length_hist, load_json, pick_device, read_lines, seed_everything
from diffchemberta.cond_dit import NoisyPredictor, build_conditional_dit
from diffchemberta.cond_metrics import canonical, controllability, distribution_metrics
from diffchemberta.cond_train import SPTokenizer
from diffchemberta.properties import PropertyScaler
from diffchemberta.sampling import TaylorGuidance, decode_batch, dit_logits_fn, sample_diffusion, sample_lengths, unconditional_template


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True, help='pre-trained (unconditional) DiT-MDLM')
    ap.add_argument('--predictor', required=True)
    ap.add_argument('--model-config', required=True)
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--quantiles', type=float, nargs='+', default=[0.1, 0.5, 0.9])
    ap.add_argument('--scales', type=float, nargs='+', default=[0, 5, 10, 20, 40])
    ap.add_argument('--sigma', type=float, default=0.5)
    ap.add_argument('--n-per-cell', type=int, default=1000)
    ap.add_argument('--batch-size', type=int, default=250)
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--top-k', type=int, default=50)
    ap.add_argument('--length-hist', default='train_lens_hist.json')
    ap.add_argument('--max-length', type=int, default=256)
    ap.add_argument('--novelty-ref', type=int, default=300000)
    ap.add_argument('--device', default=None)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    seed_everything(a.seed)
    device = pick_device(a.device)
    os.makedirs(a.out_dir, exist_ok=True)
    tok = SPTokenizer(a.tokenizer)
    cfg = load_json(a.model_config)['dit']
    gen_model = build_conditional_dit(cfg, n_props=1, checkpoint_path=a.checkpoint).to(device).eval()
    ck = torch.load(a.predictor, map_location='cpu')
    pred = NoisyPredictor(build_conditional_dit(cfg, n_props=1)).to(device)
    pred.load_state_dict(ck['model_state_dict'])
    pred.eval()
    prop = ck['property']
    sc = ck['scaler']
    mean, std = sc['mean'][0], sc['std'][0]
    raw = np.load(os.path.join(a.data_dir, 'props.npy')).astype(np.float64)
    names = load_json(os.path.join(a.data_dir, 'scaler.json'))['names']
    col = raw[:, names.index(prop)]
    targets = np.quantile(col[np.isfinite(col)], a.quantiles)
    train_can = {canonical(s) for s in read_lines(os.path.join(a.data_dir, 'smiles.txt'), a.novelty_ref)} if a.novelty_ref > 0 else None
    hist = length_hist(a.length_hist)
    ac = 'cuda' if device.startswith('cuda') else None
    print(f'predictor val: {ck["val"]}\nproperty {prop}, targets {np.round(targets, 3).tolist()}', flush=True)

    rows, dump, t0 = [], {}, time.time()
    for ti, tv in enumerate(targets):
        for w in a.scales:
            guid = TaylorGuidance(pred, pred.backbone.x_embedder, (tv - mean) / std, a.sigma)
            gen = torch.Generator(device=device).manual_seed(a.seed + 1000 * ti)
            lrng = np.random.default_rng(a.seed + 1000 * ti)
            smi = []
            for start in range(0, a.n_per_cell, a.batch_size):
                B = min(a.batch_size, a.n_per_cell - start)
                ids, am = unconditional_template(sample_lengths(hist, B, a.max_length, lrng), tok.mask_id, tok.pad_id, device)
                res = sample_diffusion(dit_logits_fn(gen_model, autocast_device=ac), ids, am, tok.mask_id, tok.pad_id, steps=a.steps,
                                       temperature=a.temperature, top_k=a.top_k, guidance=guid, guidance_scale=w, generator=gen)
                smi += decode_batch(tok, res, am)
            row = {'property': prop, 'quantile': a.quantiles[ti], 'target': float(tv), 'scale': w, 'sigma': a.sigma,
                   **distribution_metrics(smi, train_can), **controllability(smi, [prop], [tv])}
            rows.append(row)
            dump[f'{a.quantiles[ti]}|{w}'] = smi
            print(f'target {tv:.3f} (q={a.quantiles[ti]}) w={w:<5} valid {row["validity"]:.3f} {prop} mean {row[prop + "_mean"]:.3f} '
                  f'MAE {row[prop + "_mae"]:.3f} uniq {row["uniqueness"]:.3f} [{time.time() - t0:.0f}s]', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out_dir, 'cells.csv'), index=False)
    with open(os.path.join(a.out_dir, 'samples.json'), 'w') as fp:
        json.dump(dump, fp)
    summ = df.groupby('scale')[['validity', 'uniqueness', 'intdiv1', f'{prop}_mae']].mean().reset_index()
    # correlation between requested and achieved mean across targets, per scale
    cors = []
    for w, g in df.groupby('scale'):
        x, y = g['target'].values, g[f'{prop}_mean'].values
        cors.append(float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(y) > 0 else float('nan'))
    summ['pearson'] = cors
    summ.to_csv(os.path.join(a.out_dir, 'summary.csv'), index=False)
    print(summ.round(3).to_string())


if __name__ == '__main__':
    main()
