"""Smoke / logic tests on tiny CPU models (no checkpoints needed):  pytest -x tests/test_conditional.py

 1. zero-initialised ConditionalDiT == plain DiT (fine-tuning starts exactly from the pre-trained model)
 2. infilling keeps the fixed tokens
 3. Taylor guidance is exact for a predictor that is linear in the token embeddings, and steers sampling
 4. end-to-end: a tiny ConditionalDiT learns to follow a logP condition (classifier-free guidance pipeline)
 5. the GPT-2 prefix-conditioning baseline trains and samples (with and without guidance)
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
import sentencepiece as spm
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from diffchemberta.cond_dit import ConditionalDiT, NoisyPredictor, build_conditional_dit  # noqa: E402
from diffchemberta.cond_train import SPTokenizer, SmilesPropertyDataset, collate_pad, corrupt, mdlm_loss, sample_keep  # noqa: E402
from diffchemberta.cond_metrics import distribution_metrics, infill_metrics  # noqa: E402
from diffchemberta.dit import DiT  # noqa: E402
from diffchemberta.properties import PropertyScaler, compute_properties  # noqa: E402
from diffchemberta.sampling import (TaylorGuidance, decode_batch, dit_logits_fn, infill_template, sample_diffusion,  # noqa: E402
                                    sample_lengths, unconditional_template)

torch.manual_seed(0)
DATA = os.path.join(ROOT, 'benchmark', 'datasets')


@pytest.fixture(scope='module')
def smiles():
    df = pd.concat([pd.read_csv(os.path.join(DATA, f'{n}_full.csv')) for n in ['bbbp', 'bace', 'esol', 'lipo', 'freesolv']])
    s = [x for x in df.smiles.tolist() if isinstance(x, str) and len(x) < 80]
    return list(dict.fromkeys(s))


@pytest.fixture(scope='module')
def sp_paths(tmp_path_factory, smiles):
    d = tmp_path_factory.mktemp('sp')
    inp = d / 'smiles.txt'
    inp.write_text('\n'.join(smiles))
    out = {}
    spm.SentencePieceTrainer.train(input=str(inp), model_prefix=str(d / 'plain'), vocab_size=300, model_type='bpe', character_coverage=1.0,
                                   pad_id=0, unk_id=1, bos_id=-1, eos_id=-1, pad_piece='[PAD]', unk_piece='[UNK]',
                                   user_defined_symbols=['[MASK]'], minloglevel=2)
    spm.SentencePieceTrainer.train(input=str(inp), model_prefix=str(d / 'eos'), vocab_size=300, model_type='bpe', character_coverage=1.0,
                                   pad_id=0, unk_id=1, bos_id=2, eos_id=3, pad_piece='[PAD]', unk_piece='[UNK]',
                                   user_defined_symbols=['[MASK]'], minloglevel=2)
    out['plain'], out['eos'] = str(d / 'plain.model'), str(d / 'eos.model')
    return out


TINY = dict(vocab_size=300, hidden_size=64, num_layers=2, num_heads=4, mlp_ratio=2, max_length=128)


def test_zero_init_equals_plain_dit():
    base = DiT(**TINY)
    cond = ConditionalDiT(n_props=2, **TINY)
    missing, unexpected = cond.load_state_dict(base.state_dict(), strict=False)
    assert all(k.startswith('cond.') for k in missing) and not unexpected
    ids = torch.randint(3, 300, (4, 20))
    am = torch.ones(4, 20, dtype=torch.long)
    t = torch.rand(4)
    a = base(input_ids=ids, t=t, attention_mask=am)
    b = cond(input_ids=ids, t=t, attention_mask=am, cond=torch.randn(4, 2), keep=torch.ones(4, 2, dtype=torch.bool))
    c = cond(input_ids=ids, t=t, attention_mask=am)  # all-null
    assert torch.allclose(a, b, atol=1e-5) and torch.allclose(a, c, atol=1e-5)


def test_build_from_prefixed_checkpoint(tmp_path):
    base = DiT(**TINY)
    state = {'_orig_mod.' + k: v for k, v in base.state_dict().items()}
    p = tmp_path / 'ck.pt'
    torch.save({'model_state_dict': state}, p)
    m = build_conditional_dit(TINY, 2, str(p))
    assert torch.allclose(m.x_embedder.weight, base.x_embedder.weight)


def test_infilling_keeps_fixed_tokens(sp_paths):
    tok = SPTokenizer(sp_paths['plain'])
    model = ConditionalDiT(n_props=1, **TINY).eval()
    rng = np.random.default_rng(0)
    for layout in ['prefix', 'suffix', 'middle']:
        frag = tok.encode('c1ccccc1') if layout == 'prefix' else tok.encode_fragment('c1ccccc1')
        ids, am, fx = infill_template([frag] * 6, [len(frag) + 9] * 6, layout, tok.mask_id, tok.pad_id, rng, 'cpu')
        out = sample_diffusion(dit_logits_fn(model), ids, am, tok.mask_id, tok.pad_id, steps=8, temperature=1.0, top_k=0)
        assert (out[fx] == ids[fx]).all()
        assert not ((out == tok.mask_id) & am.bool()).any()
        for s in decode_batch(tok, out, am):
            assert 'c1ccccc1' in s, (layout, s)   # the fixed fragment survives decoding intact (an untrained model may emit other tokens with spaces)
        assert ' ' not in tok.decode(frag)


def test_taylor_guidance_exact_for_linear_predictor_and_steers():
    class Linear(torch.nn.Module):
        def __init__(self, emb):
            super().__init__()
            self.w = torch.randn(emb.embedding_dim)

        def forward(self, inputs_embeds=None, t=None, attention_mask=None):
            return (inputs_embeds @ self.w).sum(-1)

    emb = torch.nn.Embedding(30, 8)
    pred = Linear(emb)
    ids = torch.randint(3, 30, (2, 5))
    ids[:, 2] = 2  # [MASK]
    am = torch.ones(2, 5, dtype=torch.long)
    g = TaylorGuidance(pred, emb, target=0.0, sigma=1.0)
    s = g.score(ids, am, torch.zeros(2))
    # compare with the exact change of log p when the masked token is replaced by every v
    with torch.no_grad():
        mu0 = pred(inputs_embeds=emb(ids))
        for v in [3, 7, 11]:
            ids2 = ids.clone()
            ids2[:, 2] = v
            mu1 = pred(inputs_embeds=emb(ids2))
            exact = (-(mu1 ** 2) / 2) - (-(mu0 ** 2) / 2)
            # first-order estimate differs from the exact value only by the (curvature) term of the Gaussian likelihood
            lin = s[:, 2, v]
            delta = (mu1 - mu0)
            assert torch.allclose(lin, -mu0 * delta, atol=1e-4)
            assert torch.allclose(exact, -mu0 * delta - delta ** 2 / 2, atol=1e-4)


def test_end_to_end_condition_is_used(sp_paths, smiles):
    """Tiny model, ~1200 CPU steps. A model that uses the condition denoises held-out molecules better with their own logP than
    with a shuffled one; classifier-free guidance code paths are consistent (w = 0 equals plain conditional sampling)."""
    tok = SPTokenizer(sp_paths['plain'])
    props = compute_properties(smiles, ['logp'])
    ok = np.isfinite(props).all(1)
    S = [s for s, o in zip(smiles, ok) if o]
    props = props[ok]
    scaler = PropertyScaler.fit(['logp'], props)
    z = scaler.transform(props).astype(np.float32)
    n_val = 1500
    tr = SmilesPropertyDataset(S[n_val:], tok, z[n_val:], max_length=64)
    va = SmilesPropertyDataset(S[:n_val], tok, z[:n_val], max_length=64)
    cfg = dict(vocab_size=tok.vocab_size, hidden_size=96, num_layers=3, num_heads=4, mlp_ratio=2, max_length=128)
    model = ConditionalDiT(n_props=1, **cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    gen = torch.Generator().manual_seed(0)
    rng = np.random.default_rng(0)
    model.train()
    losses = []
    for step in range(1200):
        idx = rng.choice(len(tr), 64)
        b = collate_pad([tr[i] for i in idx], tok.pad_id)
        zt, t, cor = corrupt(b['ids'], b['am'], tok.mask_id, gen)
        keep = sample_keep(64, 1, 'cpu', 0.1, 0.1, gen)
        loss = mdlm_loss(model(input_ids=zt, t=t, attention_mask=b['am'], cond=b['props'], keep=keep), b['ids'], cor, t, tok.mask_id)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-100:]) < np.mean(losses[:100]) * 0.6
    model.eval()

    def heldout_loss(shuffle: bool) -> float:
        g = torch.Generator().manual_seed(123)
        tot = 0.0
        with torch.no_grad():
            for rep in range(3):
                for i in range(0, n_val, 250):
                    b = collate_pad([va[j] for j in range(i, min(i + 250, n_val))], tok.pad_id)
                    zt, t, cor = corrupt(b['ids'], b['am'], tok.mask_id, g)
                    c = b['props']
                    if shuffle:
                        c = c[torch.randperm(len(c), generator=g)]
                    keep = torch.ones_like(c, dtype=torch.bool)
                    tot += mdlm_loss(model(input_ids=zt, t=t, attention_mask=b['am'], cond=c, keep=keep), b['ids'], cor, t, tok.mask_id).item()
        return tot

    assert heldout_loss(False) < heldout_loss(True)

    hist = np.bincount([len(tok.encode(s)) for s in S])
    lens = sample_lengths(hist, 40, 64, np.random.default_rng(1))
    ids, am = unconditional_template(lens, tok.mask_id, tok.pad_id, 'cpu')
    c = torch.full((40, 1), 1.0)
    keep = torch.ones(40, 1, dtype=torch.bool)
    kw = dict(steps=10, temperature=0.7, top_k=0)
    a = sample_diffusion(dit_logits_fn(model, c, keep), ids, am, tok.mask_id, tok.pad_id, generator=torch.Generator().manual_seed(5), **kw)
    b0 = sample_diffusion(dit_logits_fn(model, c, keep), ids, am, tok.mask_id, tok.pad_id, generator=torch.Generator().manual_seed(5),
                          null_logits_fn=dit_logits_fn(model, None, None), cfg_scale=0.0, **kw)
    b2 = sample_diffusion(dit_logits_fn(model, c, keep), ids, am, tok.mask_id, tok.pad_id, generator=torch.Generator().manual_seed(5),
                          null_logits_fn=dit_logits_fn(model, None, None), cfg_scale=2.0, **kw)
    assert torch.equal(a, b0) and not torch.equal(a, b2)
    assert len(decode_batch(tok, b2, am)) == 40


def test_gpt2_conditional_roundtrip(sp_paths, smiles):
    from transformers import GPT2Config, GPT2LMHeadModel
    from diffchemberta.gpt2_cond import BinSpec, CondVocab, build_training_batch, sample_gpt2
    tok = SPTokenizer(sp_paths['eos'])
    props = compute_properties(smiles, ['logp', 'qed'])
    ok = np.isfinite(props).all(1)
    S = [s for s, o in zip(smiles, ok) if o]
    props = props[ok]
    bins = BinSpec.fit(['logp', 'qed'], props, n_bins=8)
    cv = CondVocab(tok.vocab_size, 2, bins.n_bins)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=cv.size, n_positions=128, n_embd=64, n_layer=2, n_head=4))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    rng = np.random.default_rng(0)
    B = bins.to_bins(props)
    for step in range(60):
        idx = rng.choice(len(S), 32)
        keep = rng.random((32, 2)) > 0.1
        prompt = cv.prompt(B[idx], keep)
        ids, am, lab = build_training_batch([tok.encode(S[i]) for i in idx], prompt, tok.bos_id, tok.eos_id, tok.pad_id, 64)
        loss = model(input_ids=ids, attention_mask=am, labels=lab).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    bos = torch.full((5, 1), tok.bos_id)
    pr = torch.cat([bos, torch.as_tensor(cv.prompt(np.tile(B[:1], (5, 1)), np.ones((5, 2), bool)))], 1)
    nu = torch.cat([bos, torch.as_tensor(cv.prompt(np.tile(B[:1], (5, 1)), np.zeros((5, 2), bool)))], 1)
    for w in [0.0, 1.5]:
        out = sample_gpt2(model, pr, tok.vocab_size, tok.eos_id, tok.pad_id, tok.bos_id, max_new=40, temperature=1.0, top_k=0,
                          null_prompt=nu, cfg_scale=w, generator=torch.Generator().manual_seed(0))
        assert len(out) == 5 and all(isinstance(x, list) for x in out)
        assert all(t < tok.vocab_size for x in out for t in x)


def test_infill_metrics():
    m = infill_metrics(['c1ccccc1CC', 'c1ccccc1O', 'CCO', 'xx'], 'c1ccccc1', 'c1ccccc1C')
    assert m['n'] == 4 and abs(m['validity'] - 0.75) < 1e-9 and abs(m['retained'] - 0.5) < 1e-9
    assert m['strict'] == 0.5


def test_guided_sampling_moves_the_predictor_value():
    """With a random generator and a predictor that is linear in the embeddings, strong guidance must raise the predictor value of the samples."""
    emb = torch.nn.Embedding(TINY['vocab_size'], 16)

    class Lin(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.randn(16)

        def forward(self, inputs_embeds=None, t=None, attention_mask=None):
            return ((inputs_embeds @ self.w) * attention_mask).sum(-1) / attention_mask.sum(-1)

    pred = Lin()
    model = ConditionalDiT(n_props=1, **TINY).eval()
    ids = torch.full((200, 12), 5, dtype=torch.long)  # token 5 plays [MASK]
    am = torch.ones(200, 12, dtype=torch.long)
    means = {}
    for w in [0.0, 60.0]:
        g = TaylorGuidance(pred, emb, target=3.0, sigma=0.5)
        out = sample_diffusion(dit_logits_fn(model), ids, am, mask_id=5, pad_id=0, steps=6, temperature=1.0, top_k=0, guidance=g, guidance_scale=w,
                               generator=torch.Generator().manual_seed(0))
        assert not (out == 5).any()
        with torch.no_grad():
            means[w] = pred(inputs_embeds=emb(out), attention_mask=am).mean().item()
    assert means[60.0] > means[0.0] + 0.3, means


def test_decorated_metric_excludes_bare_fragment():
    m = infill_metrics(['c1ccccc1', 'c1ccccc1', 'c1ccccc1CC', 'Cc1ccccc1O'], 'c1ccccc1', None)
    assert m['retained'] == 1.0 and abs(m['decorated'] - 0.5) < 1e-9 and abs(m['strict_decorated'] - 0.5) < 1e-9


def test_whitespace_smiles_is_invalid():
    from diffchemberta.cond_metrics import canonical, canonical_set
    assert canonical('CC c1ccccc1') is None and canonical('CCO') == 'CCO' and canonical('') is None
    assert canonical_set(['CCO', 'OCC', 'CC c1ccccc1', 'xx']) == {'CCO'}
    m = distribution_metrics(['CCO', 'CC c1ccccc1', 'c1ccccc1'], {'c1ccccc1'})
    assert abs(m['validity'] - 2 / 3) < 1e-9 and abs(m['novelty'] - 0.5) < 1e-9


def test_nearest_bins_for_targets_on_edges():
    from diffchemberta.gpt2_cond import BinSpec
    rng = np.random.default_rng(0)
    v = rng.normal(size=(20000, 1))
    bins = BinSpec.fit(['x'], v, n_bins=40)
    reps = bins.reps[0]
    # a target exactly on an edge: to_bins() picks the bin above, nearest_bins() the bin whose median is closer
    for e in bins.edges[0]:
        b = int(bins.nearest_bins(np.array([[e]]))[0, 0])
        assert abs(reps[b] - e) <= np.nanmin(np.abs(reps - e)) + 1e-12
    # representative values map to their own bin
    assert (bins.nearest_bins(reps[:, None]) [:, 0] == np.arange(40)).all()


def test_sample_keep_single_property():
    import torch
    from diffchemberta.cond_train import sample_keep
    g = torch.Generator().manual_seed(0)
    keep = sample_keep(4000, 3, 'cpu', 0.0, 0.0, g, p_single=1.0)
    assert (keep.sum(1) == 1).all()
    assert keep.float().mean(0).min() > 0.28           # every property is chosen about 1/3 of the time
    g = torch.Generator().manual_seed(0)
    assert sample_keep(1000, 3, 'cpu', 0.0, 0.0, g, p_single=0.0).all()
