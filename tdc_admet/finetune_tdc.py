"""Step 3 (GPU): end-to-end fine-tuning of one pre-trained encoder on the 22 TDC tasks x 5 seeds.

    python tdc_admet/finetune_tdc.py --model mdlm --device cuda:0
    (one process per model; the five models can run on different GPUs at the same time)

Protocol = the fine-tuning of the paper (Methods, "Fine-tuning"): mean pooling of the last-layer states + two-layer MLP head (512, ReLU,
dropout 0.1); AdamW, lr 1e-5 (encoder) / 3e-4 (head), weight decay 1e-3, batch 256, gradient-norm clipping 1.0, up to 50 epochs, early
stopping (patience 5) on the validation score; BCE for classification, MSE on standardised targets for regression; sequences truncated
to 256 tokens; fp32 (--amp = bf16 autocast, off by default); DiT at t = 0. The validation score is the task's own metric (roc-auc,
pr-auc, spearman, or MAE); the checkpoint of the best validation epoch is scored once on the fixed TDC test set.
Seed s (1-5) = TDC's train/validation split of that seed + that seed for head initialisation and batch order.
One JSON per (model, task, seed) in results/finetune/<model>/ (with test predictions); existing files are skipped, so the run can be
interrupted and restarted.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (METRIC, ROOT, SEEDS, TASK_NAMES, higher_is_better, is_classification, load_task, save_json,  # noqa: E402
                    score)
from encoders import Encoder, mean_pool  # noqa: E402


class Head(nn.Module):
    def __init__(self, d_in, d_hidden=512, dropout=0.1):
        super().__init__()
        self.fc1, self.fc2, self.drop = nn.Linear(d_in, d_hidden), nn.Linear(d_hidden, 1), nn.Dropout(dropout)

    def forward(self, pooled):
        return self.fc2(self.drop(F.relu(self.fc1(pooled)))).squeeze(-1)


class FineTune(nn.Module):
    def __init__(self, enc, d_hidden=512, dropout=0.1):
        super().__init__()
        self.enc, self.head = enc, Head(enc.hidden_size, d_hidden, dropout)

    def forward(self, x, m):
        return self.head(mean_pool(self.enc(x, m), m))


def predict(model, enc, ids, batch_size, device, amp):
    """Raw outputs (logits / standardised values) in the order of `ids`."""
    model.eval()
    order = np.argsort([len(t) for t in ids], kind='stable')
    out = np.zeros(len(ids), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            x, m = enc.collate([ids[i] for i in idx], device)
            with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
                out[idx] = model(x, m).float().cpu().numpy()
    return out


def run(enc, init_state, task, seed, args):
    device = args.device
    metric, cls = METRIC[task], is_classification(task)
    train, val, test = load_task(args.root, task, seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    enc.load_state_dict(init_state)
    model = FineTune(enc).to(device)
    opt = torch.optim.AdamW([{'params': model.enc.parameters(), 'lr': args.encoder_lr},
                             {'params': model.head.parameters(), 'lr': args.head_lr}], weight_decay=args.weight_decay)

    ids = {k: enc.tokenize(d.smiles.tolist()) for k, d in (('train', train), ('val', val), ('test', test))}
    y_tr = train.y.values.astype(np.float32)
    mu, sd = (0.0, 1.0) if cls else (float(y_tr.mean()), float(y_tr.std()) or 1.0)
    y_std = (y_tr - mu) / sd

    def to_pred(raw):
        return 1.0 / (1.0 + np.exp(-raw)) if cls else raw * sd + mu

    best, best_epoch, best_state, bad, hist = None, -1, None, 0, {'train_loss': [], 'val': []}
    better = (lambda a, b: a > b) if higher_is_better(task) else (lambda a, b: a < b)
    for epoch in range(args.max_epochs):
        model.train()
        perm = rng.permutation(len(y_tr))
        losses = []
        for s in range(0, len(perm), args.batch_size):
            idx = perm[s:s + args.batch_size]
            opt.zero_grad(set_to_none=True)
            total = 0.0
            mb = args.micro_batch or len(idx)
            for c in range(0, len(idx), mb):  # gradient accumulation: same effective batch, less memory
                sub = idx[c:c + mb]
                x, m = enc.collate([ids['train'][i] for i in sub], device)
                y = torch.tensor(y_std[sub], dtype=torch.float32, device=device)
                with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=args.amp):
                    out = model(x, m)
                out = out.float()
                loss = F.binary_cross_entropy_with_logits(out, y) if cls else F.mse_loss(out, y)
                (loss * len(sub) / len(idx)).backward()
                total += loss.item() * len(sub) / len(idx)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(total)
        v = score(metric, val.y.values, to_pred(predict(model, enc, ids['val'], args.micro_batch or args.batch_size, device, args.amp)))
        hist['train_loss'].append(float(np.mean(losses)))
        hist['val'].append(v)
        if np.isfinite(v) and (best is None or better(v, best)):
            best, best_epoch, bad = v, epoch, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    if best_state is None:  # validation score undefined in every epoch (single-class validation set): keep the last weights
        best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    p_te = to_pred(predict(model, enc, ids['test'], args.micro_batch or args.batch_size, device, args.amp))
    p_va = to_pred(predict(model, enc, ids['val'], args.micro_batch or args.batch_size, device, args.amp))
    enc.zero_grad(set_to_none=True)
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {'method': args.model, 'setting': 'finetune', 'task': task, 'seed': seed, 'metric': metric,
            'test': score(metric, test.y.values, p_te), 'val': score(metric, val.y.values, p_va),
            'best_epoch': best_epoch, 'n_epochs_run': len(hist['val']), 'stopped_early': len(hist['val']) < args.max_epochs,
            'n_train': len(train), 'n_val': len(val), 'n_test': len(test), 'y_std_train': float(y_tr.std()),
            'history': hist, 'test_pred': [float(v) for v in p_te]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--model', required=True, choices=['mlm15', 'mlm50', 'mdlm', 'dit', 'gpt2'])
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--tasks', default='', help='comma-separated subset (default: all 22)')
    ap.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    ap.add_argument('--encoder-lr', type=float, default=1e-5)
    ap.add_argument('--head-lr', type=float, default=3e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-3)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--micro-batch', type=int, default=0, help='split each batch into chunks of this size (gradient accumulation); 0 = no split')
    ap.add_argument('--max-epochs', type=int, default=50)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--amp', action='store_true')
    args = ap.parse_args()

    enc = Encoder(args.model).to(args.device)
    init_state = {k: v.detach().cpu().clone() for k, v in enc.state_dict().items()}
    tasks = args.tasks.split(',') if args.tasks else TASK_NAMES
    for task in tasks:
        for seed in [int(s) for s in args.seeds.split(',')]:
            path = os.path.join(args.root, 'results', 'finetune', args.model, f'{task}_seed{seed}.json')
            if os.path.exists(path):
                continue
            t0 = time.time()
            res = run(enc, init_state, task, seed, args)
            res['seconds'] = time.time() - t0
            save_json(path, res)
            print(f"{args.model:6s} {task:32s} seed {seed}  {METRIC[task]:9s} test {res['test']:.4f} val {res['val']:.4f} "
                  f"epoch {res['best_epoch']}/{res['n_epochs_run']}  {res['seconds']:.0f}s", flush=True)


if __name__ == '__main__':
    main()
