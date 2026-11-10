"""Step 4a. Train a noise-aware property predictor p(y | z_t, t) on the same pre-trained DiT-MDLM backbone with few labels.

    python conditional/finetune_predictor.py --checkpoint checkpoints/dit-mdlm/checkpoint_step_1000000.pt --model-config model_config.json \
        --tokenizer checkpoints/chembl_sp_bpe.model --data-dir conditional/work --property qed --n-labelled 2000 --out-dir checkpoints/predictor-qed-2000

The predictor is trained on partially masked sequences (the corruption of pre-training, t ~ U(0,1)), because guidance evaluates it on the
partially unmasked sequences of the reverse process. Labels are the RDKit values of the property (exact ground truth for the evaluation
of the guided samples); --n-labelled molecules are taken from the END of the subset written by prepare_properties.py and
--n-val molecules before them are held out. Use --labels-csv (columns smiles,y) for real labels instead.
"""
import argparse
import json
import os
import time
from functools import partial

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import load_json, pick_device, read_lines, seed_everything
from diffchemberta.cond_dit import NoisyPredictor, build_conditional_dit
from diffchemberta.cond_train import SPTokenizer, SmilesPropertyDataset, collate_pad, corrupt
from diffchemberta.properties import PropertyScaler


def r2(pred, y):
    return float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


@torch.no_grad()
def evaluate(model, ds, tok, device, t_fixed, bs=256):
    model.eval()
    P, Y = [], []
    g = torch.Generator(device=device).manual_seed(0)
    for i in range(0, len(ds), bs):
        b = collate_pad([ds[j] for j in range(i, min(i + bs, len(ds)))], tok.pad_id)
        ids, am = b['ids'].to(device), b['am'].to(device)
        if t_fixed > 0:
            alpha = 1 - t_fixed
            cor = (torch.rand(ids.shape, device=device, generator=g) < t_fixed) & am.bool()
            z = torch.where(cor, torch.full_like(ids, tok.mask_id), ids)
        else:
            z = ids
        t = torch.full((ids.shape[0],), float(t_fixed), device=device)
        P.append(model(input_ids=z, t=t, attention_mask=am).float().cpu())
        Y.append(b['target'])
    model.train()
    return r2(torch.cat(P).numpy(), torch.cat(Y).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--model-config', required=True)
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--property', default='qed')
    ap.add_argument('--labels-csv', default=None)
    ap.add_argument('--n-labelled', type=int, default=2000)
    ap.add_argument('--n-val', type=int, default=2000)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--head-lr', type=float, default=1e-3)
    ap.add_argument('--max-length', type=int, default=256)
    ap.add_argument('--device', default=None)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    seed_everything(a.seed)
    device = pick_device(a.device)
    os.makedirs(a.out_dir, exist_ok=True)
    tok = SPTokenizer(a.tokenizer)
    scaler = PropertyScaler.load(os.path.join(a.data_dir, 'scaler.json'))
    k = scaler.names.index(a.property)
    if a.labels_csv:
        df = pd.read_csv(a.labels_csv)
        smiles, y = df['smiles'].tolist(), df['y'].values.astype(np.float64)
        mu, sd = y.mean(), y.std() + 1e-8
        yz = ((y - mu) / sd).astype(np.float32)
        scal = {'names': [a.property], 'mean': [mu], 'std': [sd]}
        n_val = min(a.n_val, len(smiles) // 5)
        tr_s, tr_y, va_s, va_y = smiles[n_val:], yz[n_val:], smiles[:n_val], yz[:n_val]
    else:
        smiles = read_lines(os.path.join(a.data_dir, 'smiles.txt'))
        props = np.load(os.path.join(a.data_dir, 'props.npy'))
        yz = scaler.transform(props)[:, k].astype(np.float32)
        scal = {'names': [a.property], 'mean': [float(scaler.mean[k])], 'std': [float(scaler.std[k])]}
        tr_s, tr_y = smiles[-a.n_labelled:], yz[-a.n_labelled:]
        va_s, va_y = smiles[-(a.n_labelled + a.n_val):-a.n_labelled], yz[-(a.n_labelled + a.n_val):-a.n_labelled]
    print(f'{len(tr_s)} labelled, {len(va_s)} validation molecules', flush=True)
    tr = SmilesPropertyDataset(tr_s, tok, None, a.max_length, targets=tr_y)
    va = SmilesPropertyDataset(va_s, tok, None, a.max_length, targets=va_y)
    dl = DataLoader(tr, batch_size=min(a.batch_size, len(tr)), shuffle=True, drop_last=len(tr) > a.batch_size, collate_fn=partial(collate_pad, pad_id=tok.pad_id))

    cfg = load_json(a.model_config)['dit']
    backbone = build_conditional_dit(cfg, n_props=1, checkpoint_path=a.checkpoint)
    model = NoisyPredictor(backbone).to(device)
    opt = torch.optim.AdamW([{'params': backbone.parameters(), 'lr': a.lr}, {'params': model.head.parameters(), 'lr': a.head_lr}], weight_decay=1e-3)
    model.train()
    step, t0 = 0, time.time()
    while step < a.steps:
        for b in dl:
            ids, am, y = b['ids'].to(device), b['am'].to(device), b['target'].to(device)
            z, t, _ = corrupt(ids, am, tok.mask_id)
            loss = torch.nn.functional.mse_loss(model(input_ids=z, t=t, attention_mask=am).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 250 == 0 or step == a.steps:
                print(f'step {step} loss {loss.item():.3f} val R2 clean {evaluate(model, va, tok, device, 0.0):.3f} '
                      f'noisy(t=0.5) {evaluate(model, va, tok, device, 0.5):.3f} [{time.time() - t0:.0f}s]', flush=True)
            if step >= a.steps:
                break
    res = {'r2_t0.0': evaluate(model, va, tok, device, 0.0), 'r2_t0.3': evaluate(model, va, tok, device, 0.3), 'r2_t0.6': evaluate(model, va, tok, device, 0.6),
           'n_labelled': len(tr_s), 'property': a.property}
    torch.save({'model_state_dict': model.state_dict(), 'dit': cfg, 'scaler': scal, 'property': a.property, 'val': res}, os.path.join(a.out_dir, 'predictor.pt'))
    with open(os.path.join(a.out_dir, 'val.json'), 'w') as fp:
        json.dump(res, fp, indent=2)
    print(res)


if __name__ == '__main__':
    main()
