"""Decoding sweep for RoBERTa-MDLM: samples SMILES for a set of (steps, temperature, top_k) settings and times every setting.

Step 1 of 2 (GPU, the environment used for generation.ipynb: torch + transformers + sentencepiece + rdkit).
Step 2 is eval_sweep.py (MOSES environment).

The sampler is the one of notebooks/generation.ipynb (MDLMGenerator.generate) without changes: lengths are drawn from the
pre-training length histogram, all positions start as [MASK], on the grid t = 1 -> 0 every masked position is unmasked with
probability (t - s) / t, the clean-token distribution is softmax(logits / T) restricted to top-k with [MASK]/[PAD] excluded,
bf16 autocast, batch seed = seed0 + batch_id (so every setting sees the same sequence lengths).

Default design = one factor at a time around the Optuna optimum of RoBERTa-MDLM (steps 112, T 0.5, top_k 460,
checkpoints/roberta_mdlm_best_params.json); --mode grid runs the full Cartesian product instead.

Timing: wall-clock time of every batch between torch.cuda.synchronize() calls (model calls + sampling, without SMILES
decoding, which is timed separately). One warm-up batch is run before the sweep and discarded. Run on an otherwise idle GPU.

Example (from the repository root):
    python decoding_sweep/generate_sweep.py --out decoding_sweep/runs/mdlm --n-samples 30000
Re-running skips settings whose samples already exist (resume after interruption).
"""
import argparse
import itertools
import json
import os
import platform
import sys
import time
import typing

import numpy as np
import torch
from transformers import RobertaConfig, RobertaForMaskedLM

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from diffchemberta.evaluate import SentencePieceTokenizer  # noqa: E402

BASE = {'steps': 112, 'temperature': 0.5, 'top_k': 460}
AXES = {
    'steps': [1, 2, 4, 8, 16, 32, 64, 112, 128, 256],
    'temperature': [0.1, 0.3, 0.5, 0.7, 0.8, 1.0, 1.2, 1.5],
    'top_k': [1, 5, 10, 25, 50, 100, 200, 300, 460, 512],  # vocabulary = 512 tokens -> top_k 512 = no filtering
}


def tag(cfg):
    return f"steps{cfg['steps']}_T{cfg['temperature']:g}_k{cfg['top_k']}"


def build_configs(mode, base, axes):
    if mode == 'grid':
        return [dict(zip(axes, v)) for v in itertools.product(*axes.values())]
    seen, out = set(), []
    for axis, values in axes.items():
        for v in sorted(set(values) | {base[axis]}):  # the centre point is always part of every axis
            cfg = dict(base, **{axis: v})
            if tag(cfg) not in seen:
                seen.add(tag(cfg))
                out.append(cfg)
    return out


def load_roberta_mdlm(checkpoint_path, roberta_config, device, compile_model):
    model = RobertaForMaskedLM(RobertaConfig(**roberta_config))
    state = torch.load(checkpoint_path, map_location='cpu')
    state = state.get('model_state_dict', state)
    # the checkpoint was saved from a torch.compile wrapper -> keys start with '_orig_mod.'
    state = {k.removeprefix('_orig_mod.'): v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device).eval()
    if compile_model:
        model = torch.compile(model)
    return model


def top_k_filter(logits, top_k):
    if top_k is None or top_k <= 0 or top_k >= logits.shape[-1]:
        return logits
    threshold = torch.topk(logits, k=top_k, dim=-1).values[..., -1, None]
    return torch.where(logits < threshold, torch.full_like(logits, -float('inf')), logits)


@torch.inference_mode()
def generate(model, tokenizer, len_hist, device, batch_size, num_steps, temperature, top_k, seed, max_length=258):
    """Copy of MDLMGenerator.generate (model_type='roberta'); returns (smiles, n_model_calls, seconds_without_decoding)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    mask_id, pad_id = tokenizer.mask_id, tokenizer.pad_id

    p = np.asarray(len_hist) / sum(len_hist)
    lens = np.clip(np.random.choice(np.arange(len(len_hist)), size=batch_size, p=p), 1, max_length)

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
    grid = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32)

    def probs_from(input_ids):
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(input_ids=input_ids, attention_mask=am, return_dict=True).logits
        logits = logits.clone()
        logits[..., mask_id] = -float('inf')
        logits[..., pad_id] = -float('inf')
        return torch.softmax(top_k_filter(logits / temperature, top_k), dim=-1)

    calls = 0
    for step in range(num_steps):
        t, s = grid[step], grid[step + 1]
        masked = (ids == mask_id) & active
        if not masked.any():
            break
        probs = probs_from(ids)
        calls += 1
        sampled = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(batch_size, L)
        p_unmask = 1.0 if t <= 1e-12 else (t - s) / t
        ids = torch.where(masked & (torch.rand(ids.shape, device=device) < p_unmask), sampled, ids)

    remaining = ids.eq(mask_id)
    if remaining.any():  # safety fallback, as in the notebook
        probs = probs_from(ids)
        calls += 1
        sampled = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(batch_size, L)
        ids = torch.where(remaining, sampled, ids)

    if device.type == 'cuda':
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0

    ids = ids.cpu().numpy()
    smiles = [tokenizer.decode(ids[i, :l].tolist()) for i, l in enumerate(lens)]
    return smiles, calls, seconds


def fraction_valid(smiles):
    """Quick RDKit validity for the log (MOSES validity is computed again in eval_sweep.py); NaN without RDKit."""
    try:
        from rdkit import Chem, RDLogger
    except ImportError:
        return float('nan')
    RDLogger.DisableLog('rdApp.*')
    return float(np.mean([Chem.MolFromSmiles(s) is not None for s in smiles])) if smiles else float('nan')


def parse_list(s, cast):
    return [cast(x) for x in s.split(',')] if s else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', default='checkpoints/roberta-mdlm/checkpoint_step_1000000.pt')
    ap.add_argument('--model-config', default='model_config.json')
    ap.add_argument('--tokenizer', default='checkpoints/chembl_sp_bpe.model')
    ap.add_argument('--len-hist', default='train_lens_hist.json', help='pre-training length histogram (notebooks/train_lens_hist.json)')
    ap.add_argument('--out', default='decoding_sweep/runs/mdlm')
    ap.add_argument('--n-samples', type=int, default=30000, help='molecules per setting')
    ap.add_argument('--batch-size', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=42, help='batch b uses seed + b (as in generation.ipynb)')
    ap.add_argument('--mode', choices=['ofat', 'grid'], default='ofat')
    ap.add_argument('--steps', help='comma-separated override of the steps axis')
    ap.add_argument('--temperatures', help='comma-separated override of the temperature axis')
    ap.add_argument('--top-ks', help='comma-separated override of the top-k axis')
    ap.add_argument('--base', default=None, help='JSON with the centre point (default: steps 112, T 0.5, top_k 460)')
    ap.add_argument('--compile', action='store_true', help='torch.compile the model (faster, but recompilation can add noise to timings)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    base = dict(BASE)
    if args.base:
        with open(args.base) as fp:
            base.update({k: v for k, v in json.load(fp).items() if k in base})
    axes = dict(AXES)
    for key, raw, cast in [('steps', args.steps, int), ('temperature', args.temperatures, float), ('top_k', args.top_ks, int)]:
        if raw:
            axes[key] = parse_list(raw, cast)
    configs = build_configs(args.mode, base, axes)

    device = torch.device(args.device)
    os.makedirs(os.path.join(args.out, 'samples'), exist_ok=True)
    with open(args.model_config) as fp:
        model_config = json.load(fp)
    with open(args.len_hist) as fp:
        len_hist = json.load(fp)
    tokenizer = SentencePieceTokenizer(args.tokenizer)
    model = load_roberta_mdlm(args.checkpoint, model_config['roberta'], device, args.compile)

    env = {
        'checkpoint': args.checkpoint, 'base': base, 'axes': axes, 'mode': args.mode, 'n_samples': args.n_samples,
        'batch_size': args.batch_size, 'seed': args.seed, 'compile': args.compile, 'device': str(device),
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
        'torch': torch.__version__, 'precision': 'bf16 autocast' if device.type == 'cuda' else 'fp32',
    }
    with open(os.path.join(args.out, 'sweep_config.json'), 'w') as fp:
        json.dump(env, fp, indent=2)
    print(json.dumps(env, indent=2))
    print(f'{len(configs)} settings')

    # warm-up (CUDA context, cuBLAS handles, allocator; compilation with --compile); discarded
    generate(model, tokenizer, len_hist, device, args.batch_size, 8, base['temperature'], base['top_k'], seed=0)

    n_batches = -(-args.n_samples // args.batch_size)
    timing_path = os.path.join(args.out, 'timing.jsonl')
    for i, cfg in enumerate(configs):
        name = tag(cfg)
        sample_path = os.path.join(args.out, 'samples', name + '.json')
        if os.path.exists(sample_path):
            print(f'[{i + 1}/{len(configs)}] {name}: exists, skipped')
            continue
        smiles, batch_sec, raw_sec, calls = [], [], [], []
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        t_total = time.perf_counter()
        for b in range(n_batches):
            bs = min(args.batch_size, args.n_samples - b * args.batch_size)
            out, c, sec = generate(model, tokenizer, len_hist, device, bs, cfg['steps'], cfg['temperature'], cfg['top_k'],
                                   seed=args.seed + b)
            smiles.extend(out)
            batch_sec.append(sec / bs * 1000.0)  # seconds per 1000 molecules
            raw_sec.append(sec)
            calls.append(c)
        total = time.perf_counter() - t_total
        rec = dict(cfg, tag=name, n=len(smiles), valid_rdkit=fraction_valid(smiles),
                   sec_per_1k_mean=float(np.mean(batch_sec)), sec_per_1k_sd=float(np.std(batch_sec, ddof=1)) if len(batch_sec) > 1 else 0.0,
                   gen_seconds=float(sum(raw_sec)), wall_seconds_incl_decoding=total, model_calls_mean=float(np.mean(calls)),
                   peak_mem_gb=torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else float('nan'))
        with open(sample_path, 'w') as fp:
            json.dump(smiles, fp)
        with open(timing_path, 'a') as fp:
            fp.write(json.dumps(rec) + '\n')
        print(f"[{i + 1}/{len(configs)}] {name}: valid {rec['valid_rdkit']:.4f}, "
              f"{rec['sec_per_1k_mean']:.2f} +- {rec['sec_per_1k_sd']:.2f} s / 1k mol, {rec['model_calls_mean']:.1f} calls", flush=True)


if __name__ == '__main__':
    main()
