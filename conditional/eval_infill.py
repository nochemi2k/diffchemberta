"""Step 3. Scaffold-constrained generation (infilling): fix the Murcko scaffold of a real molecule, let the model write the rest.

    python conditional/eval_infill.py --model-config model_config.json --tokenizer checkpoints/chembl_sp_bpe.model \
        --tokenizer-eos checkpoints/chembl_sp_bpe_with_eos.model --source conditional/work/holdout_smiles.txt --out-dir results/infill \
        --models dit-mdlm=dit:checkpoints/dit-mdlm/checkpoint_step_1000000.pt \
                 roberta-mdlm=roberta-mdlm:checkpoints/roberta-mdlm/checkpoint_step_1000000.pt \
                 roberta-mlm-50=roberta-hf:checkpoints/roberta-mlm-50/checkpoint-1000000 \
                 gpt2=gpt2:checkpoints/gpt2/checkpoint-1000000 \
        --decoding dit-mdlm=50,0.8,50 roberta-mdlm=50,0.8,50 roberta-mlm-50=50,0.8,50 gpt2=0,0.8,50

No model is trained or fine-tuned for this task. The scaffold tokens are placed in a [MASK] template (prefix, suffix or at a random
position) whose total length equals the token length of the source molecule; the masked models fill the remaining positions with
bidirectional context. GPT-2 can only continue a prefix, so it is evaluated in the prefix layout (free and length-matched, see below). Per scaffold, --n-per-scaffold molecules are sampled and scored with RDKit:
    validity   fraction of parsable outputs          retained  fraction of ALL outputs that contain the scaffold as a substructure
    decorated  retained AND heavy atoms were added (the bare scaffold does not count)  <- the meaningful success rate
    strict     ... whose Murcko scaffold equals the fixed scaffold (only side chains were generated)
GPT-2 is run twice: 'prefix_free' (it may stop at once; reported to show that this is degenerate) and 'prefix_len' (it may not stop before the
total length of the source molecule, matching the template length of the masked models).
Fragments that are not at the start are tokenised with tok.encode_fragment (no SentencePiece dummy-prefix marker, i.e. no space in the SMILES).
Results are macro-averaged over scaffolds (summary.csv); per-scaffold results are in per_scaffold.csv.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from common import length_hist, load_json, load_model, pick_device, read_lines, seed_everything
from diffchemberta.cond_metrics import infill_metrics, scaffold_of
from diffchemberta.gpt2_cond import sample_gpt2
from diffchemberta.sampling import decode_batch, dit_logits_fn, infill_template, roberta_logits_fn, sample_diffusion
from rdkit import Chem


def select_scaffolds(smiles, n, min_heavy, max_heavy):
    seen, out = set(), []
    for s in smiles:
        scaf = scaffold_of(s)
        if scaf is None or scaf in seen:
            continue
        m, sm = Chem.MolFromSmiles(scaf), Chem.MolFromSmiles(s)
        if m is None or sm is None:
            continue
        if not (min_heavy <= m.GetNumHeavyAtoms() <= max_heavy) or sm.GetNumHeavyAtoms() < m.GetNumHeavyAtoms() + 2:
            continue
        seen.add(scaf)
        out.append((scaf, s))
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--decoding', nargs='*', default=[], help='name=steps,temperature,top_k per model (default: --steps/--temperature/--top-k)')
    ap.add_argument('--model-config', required=True)
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--tokenizer-eos', default=None)
    ap.add_argument('--source', required=True, help='file with SMILES of real molecules (e.g. held-out pre-training molecules)')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--n-scaffolds', type=int, default=300)
    ap.add_argument('--n-per-scaffold', type=int, default=20)
    ap.add_argument('--min-heavy', type=int, default=10)
    ap.add_argument('--max-heavy', type=int, default=25)
    ap.add_argument('--layouts', nargs='+', default=['prefix', 'suffix', 'middle'])
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--top-k', type=int, default=50)
    ap.add_argument('--max-length', type=int, default=256)
    ap.add_argument('--device', default=None)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    seed_everything(a.seed)
    device = pick_device(a.device)
    os.makedirs(a.out_dir, exist_ok=True)
    cfg = load_json(a.model_config)
    dec = {}
    for d in a.decoding:
        n, v = d.split('=')
        st, te, tk = v.split(',')
        dec[n] = (int(st), float(te), int(tk))

    items = select_scaffolds(read_lines(a.source), a.n_scaffolds, a.min_heavy, a.max_heavy)
    print(f'{len(items)} scaffolds selected', flush=True)
    rows = []
    for spec in a.models:
        lm = load_model(spec, cfg, a.tokenizer, a.tokenizer_eos, device)
        steps, temp, topk = dec.get(lm.name, (a.steps, a.temperature, a.top_k))
        tok = lm.tokenizer
        layouts = ['prefix_free', 'prefix_len'] if lm.kind == 'gpt2' else a.layouts
        print(f'== {lm.name} ({lm.kind}) steps={steps} T={temp} top_k={topk} layouts={layouts}', flush=True)
        t0 = time.time()
        for layout in layouts:
            for si, (scaf, src) in enumerate(items):
                gen = torch.Generator(device=device).manual_seed(a.seed + si)
                fixed = tok.encode(scaf) if layout.startswith('prefix') else tok.encode_fragment(scaf)
                total = min(len(tok.encode(src)), a.max_length)   # RoBERTa / DiT position tables are finite
                if lm.kind == 'gpt2':
                    pr = torch.as_tensor([[tok.bos_id] + fixed] * a.n_per_scaffold, device=device)
                    # prefix_free: stops whenever it wants; prefix_len: may not stop before the total length of the source molecule (like the templates)
                    mn = max(total - len(fixed), 0) if layout == 'prefix_len' else 0
                    gens = sample_gpt2(lm.model, pr, tok.vocab_size, tok.eos_id, tok.pad_id, tok.bos_id, max_new=a.max_length - len(fixed),
                                       min_new=mn, temperature=temp, top_k=topk, generator=gen)
                    outs = [tok.decode(fixed + g) for g in gens]
                else:
                    rng = np.random.default_rng(a.seed + si)
                    ids, am, fx = infill_template([fixed] * a.n_per_scaffold, [max(total, len(fixed) + 2)] * a.n_per_scaffold, layout,
                                                  tok.mask_id, tok.pad_id, rng, device)
                    fn = dit_logits_fn(lm.model, autocast_device='cuda' if device.startswith('cuda') else None) if lm.kind == 'dit' \
                        else roberta_logits_fn(lm.model, 'cuda' if device.startswith('cuda') else None)
                    res = sample_diffusion(fn, ids, am, tok.mask_id, tok.pad_id, steps=steps, temperature=temp, top_k=topk, generator=gen)
                    assert (res[fx] == ids[fx]).all()
                    outs = decode_batch(tok, res, am)
                m = infill_metrics(outs, scaf, src)
                rows.append({'model': lm.name, 'layout': layout, 'scaffold': scaf, 'source': src, 'n_fixed_tokens': len(fixed), 'n_tokens': total, **m})
            print(f'   {layout}: done [{time.time() - t0:.0f}s]', flush=True)
        del lm
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out_dir, 'per_scaffold.csv'), index=False)
    summ = df.groupby(['model', 'layout'])[['validity', 'retained', 'decorated', 'strict', 'strict_decorated', 'unique_decorated', 'same_as_source', 'sim_to_source']].mean().reset_index()
    summ['n_scaffolds'] = len(items)
    summ.to_csv(os.path.join(a.out_dir, 'summary.csv'), index=False)
    print(summ.round(3).to_string())


if __name__ == '__main__':
    main()
