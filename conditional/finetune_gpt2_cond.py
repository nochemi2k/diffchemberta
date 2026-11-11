"""Step 1b. GPT-2 baseline with the same conditions: property bins as prefix tokens, condition dropout, classifier-free guidance at sampling.

    python conditional/finetune_gpt2_cond.py --checkpoint checkpoints/gpt2/checkpoint-1000000 --tokenizer-eos checkpoints/chembl_sp_bpe_with_eos.model \
        --data-dir conditional/work --out-dir checkpoints/gpt2-cond --steps 30000 --batch-size 256

Sequence: [BOS] <c_1> ... <c_K> SMILES [EOS]; K x (n_bins + 1) new tokens are appended to the vocabulary (bins from prepare_properties.py).
"""
import argparse
import json
import os
import time
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel

from common import pick_device, read_lines, seed_everything
from diffchemberta.cond_train import SPTokenizer, SmilesPropertyDataset, collate_pad
from diffchemberta.gpt2_cond import BinSpec, CondVocab, build_training_batch
from diffchemberta.properties import PropertyScaler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--tokenizer-eos', required=True)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--steps', type=int, default=30000)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-4)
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

    tok = SPTokenizer(a.tokenizer_eos)
    if tok.bos_id < 0 or tok.eos_id < 0:
        raise SystemExit('the GPT-2 tokenizer must define BOS and EOS ids')
    with open(os.path.join(a.data_dir, 'bins.json')) as fp:
        bins = BinSpec.from_dict(json.load(fp))
    props = np.load(os.path.join(a.data_dir, 'props.npy')).astype(np.float64)
    smiles = read_lines(os.path.join(a.data_dir, 'smiles.txt'))
    assert len(smiles) == len(props)
    bin_ids = bins.to_bins(props)
    K = len(bins.names)

    model = GPT2LMHeadModel.from_pretrained(a.checkpoint)
    base_vocab = tok.vocab_size
    if model.get_input_embeddings().weight.shape[0] < base_vocab:
        raise SystemExit('model vocabulary is smaller than the tokenizer: wrong tokenizer for this GPT-2 checkpoint?')
    cv = CondVocab(base_vocab, K, bins.n_bins)
    model.resize_token_embeddings(cv.size)
    model.to(device).train()
    with open(os.path.join(a.out_dir, 'cond_config.json'), 'w') as fp:
        json.dump({'bins': bins.to_dict(), 'base_vocab': base_vocab, 'n_bins': bins.n_bins, 'props': bins.names, 'args': vars(a)}, fp, indent=2)

    # [BOS] + K condition tokens + SMILES + [EOS] must fit into the position table of the model
    n_pos = model.config.n_positions
    max_len = min(a.max_length, n_pos - K - 2)
    if max_len < a.max_length:
        print(f'n_positions = {n_pos}: SMILES are truncated to {max_len} tokens (instead of {a.max_length})', flush=True)
    ds = SmilesPropertyDataset(smiles, tok, bin_ids.astype(np.float32), max_len)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=a.workers, drop_last=True,
                    collate_fn=partial(collate_pad, pad_id=tok.pad_id), persistent_workers=a.workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    rng = np.random.default_rng(a.seed)
    use_bf16 = device.startswith('cuda')
    step, t0, run = 0, time.time(), 0.0
    while step < a.steps:
        for b in dl:
            B = b['ids'].shape[0]
            toks = [b['ids'][i, :int(b['am'][i].sum())].tolist() for i in range(B)]
            bi = b['props'].numpy().astype(np.int64)
            drop_all = rng.random((B, 1)) < a.p_drop_all
            keep = ~(drop_all | (rng.random((B, K)) < a.p_drop_each))
            prompt = cv.prompt(bi, keep)
            ids, am, lab = build_training_batch(toks, prompt, tok.bos_id, tok.eos_id, tok.pad_id, max_len)
            ids, am, lab = ids.to(device), am.to(device), lab.to(device)
            for g in opt.param_groups:
                g['lr'] = a.lr * min(1.0, (step + 1) / a.warmup)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(input_ids=ids, attention_mask=am, labels=lab).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
            if step % 100 == 0:
                print(f'step {step} loss {run:.3f} {(time.time() - t0) / step:.2f}s/step', flush=True)
            if step % a.save_every == 0 or step == a.steps:
                model.save_pretrained(os.path.join(a.out_dir, f'checkpoint-{step}'))
            if step >= a.steps:
                break
    print('done')


if __name__ == '__main__':
    main()
