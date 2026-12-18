"""Matched decoding comparison of all five models (reviewer point: same budget, extended temperature range, GPT-2 with KV cache).

Step 1 of 3 (GPU; torch + transformers + sentencepiece). Step 2: eval_compare.py (MOSES environment). Step 3: analyze_compare.py.

For every model and every setting (temperature [x steps for the masked models]) the SAME number of molecules is sampled and timed:
  mlm15, mlm50  RoBERTa MLM (HF directory), sampled with the same reverse-unmasking sampler as the MDLM models (no extra training)
  mdlm          RoBERTa-MDLM state dict;   dit  DiT-MDLM state dict (time-conditioned);   gpt2  GPT-2 (Hugging Face `generate`)
Masked models: [MASK]/[PAD] logits excluded, softmax(logits / T), top-k disabled by default (the sweep showed that k >= 25 changes nothing),
uniform grid t = 1 -> 0, lengths from the training-length histogram, bf16 autocast on CUDA, batch seed = seed0 + batch index.
GPT-2: ancestral sampling with temperature (top-k disabled), prompt = [BOS] (id 2 in chembl_sp_bpe_with_eos.model, as in training: the training
script adds [BOS] ... [EOS] to every sequence); --gpt2-start unk reproduces the prompt of the Optuna / 200k-sample notebooks (token id 1 = [UNK]);
KV caching is switched on explicitly (the saved GPT-2 config has use_cache = false, which would make `generate` quadratically slower).
Timing = wall clock of the batch between torch.cuda.synchronize() calls (model calls + sampling; SMILES decoding excluded); one warm-up batch is discarded.

Example (repository root):
    python generation_compare/generate_compare.py --out generation_compare/runs --n-samples 20000 \
        --temps 0.1,0.2,0.3,0.5,0.7,0.8,0.9,1.0,1.1,1.2,1.4 --steps 128
    python generation_compare/generate_compare.py --models mlm50,mdlm,dit --temps 0.8,1.0 --steps 16,32,64   # runtime / quality trade-off
Resumable: settings whose samples exist are skipped.
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from diffchemberta.evaluate import SentencePieceTokenizer  # noqa: E402

CKPT = {'mlm15': 'checkpoints/roberta-mlm-15/checkpoint-1000000', 'mlm50': 'checkpoints/roberta-mlm-50/checkpoint-1000000',
        'mdlm': 'checkpoints/roberta-mdlm/checkpoint_step_1000000.pt', 'dit': 'checkpoints/dit-mdlm/checkpoint_step_1000000.pt',
        'gpt2': 'checkpoints/gpt2/checkpoint-1000000'}
MASKED = ['mlm15', 'mlm50', 'mdlm', 'dit']


def tag(model, temperature, steps):
    return f'{model}_T{temperature:g}' + (f'_steps{steps}' if model in MASKED else '')


def load_model(key, device, root=ROOT):
    path = os.path.join(root, CKPT[key])
    with open(os.path.join(root, 'model_config.json')) as fp:
        cfg = json.load(fp)
    if key in ('mlm15', 'mlm50'):
        from transformers import RobertaForMaskedLM
        model = RobertaForMaskedLM.from_pretrained(path)
    elif key == 'mdlm':
        from transformers import RobertaConfig, RobertaForMaskedLM
        model = RobertaForMaskedLM(RobertaConfig(**cfg['roberta']))
        state = torch.load(path, map_location='cpu')
        model.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in state.get('model_state_dict', state).items()})
    elif key == 'dit':
        from diffchemberta.dit import DiT
        model = DiT(**cfg['dit'])
        state = torch.load(path, map_location='cpu')
        model.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in state.get('model_state_dict', state).items()})
    elif key == 'gpt2':
        from transformers import GPT2LMHeadModel
        model = GPT2LMHeadModel.from_pretrained(path)
    else:
        raise ValueError(key)
    return model.to(device).eval()


def logits_of(model, key, ids, am, t):
    if key == 'dit':
        out = model(input_ids=ids, attention_mask=am, t=torch.full((ids.shape[0],), float(t), dtype=torch.float32, device=ids.device))
        return out if isinstance(out, torch.Tensor) else out.logits
    return model(input_ids=ids, attention_mask=am, return_dict=True).logits


@torch.inference_mode()
def sample_masked(model, key, tok, hist, device, batch_size, steps, temperature, seed, max_length=258):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mask_id, pad_id = tok.mask_id, tok.pad_id
    p = np.asarray(hist) / sum(hist)
    lens = np.clip(np.random.choice(np.arange(len(hist)), size=batch_size, p=p), 1, max_length)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    L = int(lens.max())
    ids = torch.full((batch_size, L), pad_id, dtype=torch.long, device=device)
    am = torch.zeros((batch_size, L), dtype=torch.long, device=device)
    for i, l in enumerate(lens):
        ids[i, :l] = mask_id
        am[i, :l] = 1
    active = am.bool()
    grid = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)

    def probs(x, t):
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            lg = logits_of(model, key, x, am, t)
        lg = lg.float().clone()
        lg[..., mask_id] = -float('inf')
        lg[..., pad_id] = -float('inf')
        return torch.softmax(lg / temperature, dim=-1)

    calls = 0
    for s_i in range(steps):
        t, s = grid[s_i], grid[s_i + 1]
        masked = (ids == mask_id) & active
        if not masked.any():
            break
        pr = probs(ids, float(t))
        calls += 1
        sampled = torch.multinomial(pr.reshape(-1, pr.shape[-1]), 1).reshape(batch_size, L)
        p_un = 1.0 if t <= 1e-12 else float((t - s) / t)
        ids = torch.where(masked & (torch.rand(ids.shape, device=device) < p_un), sampled, ids)
    rem = ids.eq(mask_id)
    if rem.any():
        pr = probs(ids, 0.0)
        calls += 1
        ids = torch.where(rem, torch.multinomial(pr.reshape(-1, pr.shape[-1]), 1).reshape(batch_size, L), ids)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    ids = ids.cpu().numpy()
    return [tok.decode(ids[i, :l].tolist()) for i, l in enumerate(lens)], calls, sec


@torch.inference_mode()
def sample_gpt2(model, tok, device, batch_size, temperature, seed, start, use_cache=True, max_length=256):
    torch.manual_seed(seed)
    start_id = tok.sp.piece_to_id('[BOS]') if start == 'bos' else 1
    prompt = torch.full((batch_size, 1), start_id, dtype=torch.long, device=device)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.generate(inputs=prompt, do_sample=True, temperature=temperature, top_k=0, max_length=max_length, use_cache=use_cache,
                         pad_token_id=tok.pad_id, eos_token_id=tok.sp.piece_to_id('[EOS]'))
    if device.type == 'cuda':
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    eos = tok.sp.piece_to_id('[EOS]')
    smiles = []
    for row in out[:, 1:].cpu().tolist():
        if eos in row:
            row = row[:row.index(eos)]
        smiles.append(tok.decode([x for x in row if x != tok.pad_id]))
    return smiles, int(out.shape[1] - 1), sec


def fraction_valid(smiles):
    try:
        from rdkit import Chem, RDLogger
    except ImportError:
        return float('nan')
    RDLogger.DisableLog('rdApp.*')
    return float(np.mean([Chem.MolFromSmiles(s) is not None for s in smiles])) if smiles else float('nan')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', default='mlm15,mlm50,mdlm,dit,gpt2')
    ap.add_argument('--temps', default='0.1,0.2,0.3,0.5,0.7,0.8,0.9,1.0,1.1,1.2,1.4')
    ap.add_argument('--steps', default='128', help='masked models only (comma-separated)')
    ap.add_argument('--n-samples', type=int, default=20000, help='molecules per setting (the same for every model)')
    ap.add_argument('--batch-size', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='generation_compare/runs')
    ap.add_argument('--len-hist', default='notebooks/train_lens_hist.json')
    ap.add_argument('--gpt2-start', choices=['bos', 'unk'], default='bos')
    ap.add_argument('--no-gpt2-cache', action='store_true', help='disable KV caching of GPT-2 (the saved config has use_cache=false)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    device = torch.device(args.device)
    hist = json.load(open(os.path.join(ROOT, args.len_hist)))
    temps = [float(x) for x in args.temps.split(',')]
    steps_list = [int(x) for x in args.steps.split(',')]
    for key in args.models.split(','):
        run = os.path.join(args.out, key + ('' if key != 'gpt2' or args.gpt2_start == 'bos' else '_unkstart'))
        os.makedirs(os.path.join(run, 'samples'), exist_ok=True)
        todo = [(T, s) for T, s in itertools.product(temps, steps_list if key in MASKED else [None])
                if not os.path.exists(os.path.join(run, 'samples', tag(key, T, s) + '.json'))]
        if not todo:
            continue
        tok = SentencePieceTokenizer(os.path.join(ROOT, 'checkpoints', 'chembl_sp_bpe_with_eos.model' if key == 'gpt2' else 'chembl_sp_bpe.model'))
        model = load_model(key, device)

        def one(T, s, seed):
            if key == 'gpt2':
                return sample_gpt2(model, tok, device, args.batch_size, T, seed, args.gpt2_start, not args.no_gpt2_cache)
            return sample_masked(model, key, tok, hist, device, args.batch_size, s, T, seed)

        one(todo[0][0], todo[0][1], 10 ** 6)  # warm-up (discarded)
        for T, s in todo:
            smiles, secs, calls = [], [], []
            for b in range(int(np.ceil(args.n_samples / args.batch_size))):
                sm, c, sec = one(T, s, args.seed + b)
                smiles += sm
                secs.append(sec)
                calls.append(c)
            smiles = smiles[:args.n_samples]
            name = tag(key, T, s)
            with open(os.path.join(run, 'samples', name + '.json'), 'w') as fp:
                json.dump(smiles, fp)
            rec = {'model': key, 'tag': name, 'temperature': T, 'steps': s, 'n': len(smiles), 'batch_size': args.batch_size,
                   'sec_per_1k_mean': 1000 * float(np.sum(secs)) / (len(secs) * args.batch_size), 'model_calls_mean': float(np.mean(calls)),
                   'valid_rdkit': fraction_valid(smiles), 'gpt2_start': args.gpt2_start if key == 'gpt2' else None,
                   'gpt2_kv_cache': (not args.no_gpt2_cache) if key == 'gpt2' else None,
                   'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu', 'torch': torch.__version__}
            with open(os.path.join(run, 'timing.jsonl'), 'a') as fp:
                fp.write(json.dumps(rec) + '\n')
            print(f"{name:28s} n={len(smiles)} valid={rec['valid_rdkit']:.3f} {rec['sec_per_1k_mean']:.2f} s/1k", flush=True)
        del model


if __name__ == '__main__':
    main()
