"""Step 1a. Fine-tune the pre-trained DiT-MDLM into a property-conditional model with condition dropout (classifier-free guidance).

    python conditional/finetune_dit_cfg.py --checkpoint checkpoints/dit-mdlm/checkpoint_step_1000000.pt --model-config model_config.json \
        --tokenizer checkpoints/chembl_sp_bpe.model --data-dir conditional/work --out-dir checkpoints/dit-mdlm-cond \
        --steps 30000 --batch-size 256

The MDLM objective and noise schedule are those of pre-training; only a property embedding (added to the timestep embedding, i.e. into
adaLN-Zero) is new. All weights are updated (backbone with --lr, conditioning modules with --cond-lr). With probability --p-drop-all
all properties are replaced by the null embedding, otherwise each property is dropped with probability --p-drop-each.
"""
import argparse
import json
import os
import time
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import load_json, pick_device, read_lines, seed_everything
from diffchemberta.cond_dit import build_conditional_dit
from diffchemberta.cond_train import SPTokenizer, SmilesPropertyDataset, collate_pad, corrupt, mdlm_loss, sample_keep
from diffchemberta.properties import PropertyScaler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--model-config', required=True)
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--steps', type=int, default=30000)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--cond-lr', type=float, default=1e-3)
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--p-drop-all', type=float, default=0.1)
    ap.add_argument('--p-drop-each', type=float, default=0.1)
    ap.add_argument('--max-length', type=int, default=256)
    ap.add_argument('--save-every', type=int, default=5000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default=None)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    seed_everything(a.seed)
    device = pick_device(a.device)
    os.makedirs(a.out_dir, exist_ok=True)

    scaler = PropertyScaler.load(os.path.join(a.data_dir, 'scaler.json'))
    props = np.load(os.path.join(a.data_dir, 'props.npy'))
    smiles = read_lines(os.path.join(a.data_dir, 'smiles.txt'))
    assert len(smiles) == len(props), 'smiles.txt and props.npy are not aligned; rerun prepare_properties.py'
    z = scaler.transform(props).astype(np.float32)
    tok = SPTokenizer(a.tokenizer)
    ds = SmilesPropertyDataset(smiles, tok, z, a.max_length)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=a.workers, drop_last=True, collate_fn=partial(collate_pad, pad_id=tok.pad_id),
                    persistent_workers=a.workers > 0)

    cfg = load_json(a.model_config)['dit']
    model = build_conditional_dit(cfg, n_props=len(scaler.names), checkpoint_path=a.checkpoint).to(device)
    cond_params = list(model.cond.parameters())
    cond_ids = {id(p) for p in cond_params}
    base_params = [p for p in model.parameters() if id(p) not in cond_ids]
    opt = torch.optim.AdamW([{'params': base_params, 'lr': a.lr}, {'params': cond_params, 'lr': a.cond_lr}], weight_decay=a.weight_decay)
    base_lrs = [a.lr, a.cond_lr]
    with open(os.path.join(a.out_dir, 'config.json'), 'w') as fp:
        json.dump({'dit': cfg, 'props': scaler.names, 'args': vars(a)}, fp, indent=2)
    scaler.save(os.path.join(a.out_dir, 'scaler.json'))

    model.train()
    step, t0, run = 0, time.time(), 0.0
    use_bf16 = device.startswith('cuda')
    while step < a.steps:
        for b in dl:
            ids, am, c = b['ids'].to(device), b['am'].to(device), b['props'].to(device)
            zt, t, cor = corrupt(ids, am, tok.mask_id)
            keep = sample_keep(ids.shape[0], c.shape[1], device, a.p_drop_all, a.p_drop_each)
            lr_scale = min(1.0, (step + 1) / a.warmup)
            for g, base in zip(opt.param_groups, base_lrs):
                g['lr'] = base * lr_scale
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(input_ids=zt, t=t, attention_mask=am, cond=c, keep=keep)
            loss = mdlm_loss(logits, ids, cor, t, tok.mask_id)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
            if step % 100 == 0:
                print(f'step {step} loss {run:.3f} {(time.time() - t0) / step:.2f}s/step', flush=True)
            if step % a.save_every == 0 or step == a.steps:
                torch.save({'model_state_dict': model.state_dict(), 'step': step, 'props': scaler.names},
                           os.path.join(a.out_dir, f'checkpoint_step_{step}.pt'))
            if step >= a.steps:
                break
    print('done')


if __name__ == '__main__':
    main()
