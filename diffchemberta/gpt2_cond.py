"""Property-conditional GPT-2 baseline: property bins as prefix tokens, with optional classifier-free guidance.

Sequence layout (training and sampling):   [BOS] <c_1> ... <c_K> smiles tokens [EOS]
Each <c_k> is a token for the quantile bin of property k, or a learned "null" token (condition dropout / unspecified).
The loss is computed on the SMILES tokens and [EOS] only. At sampling time, classifier-free guidance mixes the logits of the
conditional and the all-null prompt:  l = (1 + w) * l_cond - w * l_null   (same form as for the diffusion model).
This is the standard way to condition an autoregressive model; its resolution is limited by the number of bins.
"""
import typing

import numpy as np
import torch


class BinSpec:
    def __init__(self, names: typing.Sequence[str], edges: typing.Sequence[typing.Sequence[float]], reps: typing.Sequence[typing.Sequence[float]]):
        self.names = list(names)
        self.edges = [np.asarray(e, dtype=np.float64) for e in edges]   # K arrays of n_bins - 1 inner edges
        self.reps = [np.asarray(r, dtype=np.float64) for r in reps]     # K arrays of n_bins representative values (bin medians)
        self.n_bins = len(self.reps[0])

    @classmethod
    def fit(cls, names, values: np.ndarray, n_bins: int = 40) -> 'BinSpec':
        ok = np.isfinite(values).all(axis=1)
        v = values[ok]
        qs = np.linspace(0, 1, n_bins + 1)
        edges, reps = [], []
        for k in range(v.shape[1]):
            e = np.quantile(v[:, k], qs[1:-1])
            b = np.searchsorted(e, v[:, k], side='right')
            edges.append(e)
            reps.append([np.median(v[b == j, k]) if (b == j).any() else np.nan for j in range(n_bins)])
        return cls(names, edges, reps)

    def to_bins(self, values: np.ndarray) -> np.ndarray:
        out = np.zeros(values.shape, dtype=np.int64)
        for k in range(values.shape[1]):
            out[:, k] = np.searchsorted(self.edges[k], values[:, k], side='right')
        return out

    def nearest_bins(self, targets: np.ndarray) -> np.ndarray:
        """Bin whose representative (median) is closest to each requested target; used at generation time.
        to_bins() is right for data, but a target lying on a bin edge (quantile targets on a quantile grid, float32 vs float64)
        falls arbitrarily into the bin above or below it, so the prompt would ask for a value up to one bin width away."""
        out = np.zeros(targets.shape, dtype=np.int64)
        for k in range(targets.shape[1]):
            reps = np.where(np.isfinite(self.reps[k]), self.reps[k], np.inf)
            out[:, k] = np.abs(reps[None, :] - targets[:, k:k + 1]).argmin(axis=1)
        return out

    def to_dict(self):
        return {'names': self.names, 'edges': [e.tolist() for e in self.edges], 'reps': [r.tolist() for r in self.reps]}

    @classmethod
    def from_dict(cls, d):
        return cls(d['names'], d['edges'], d['reps'])


class CondVocab:
    """Token ids of the condition tokens appended after the base vocabulary."""

    def __init__(self, base_vocab: int, n_props: int, n_bins: int):
        self.base, self.K, self.n_bins = base_vocab, n_props, n_bins

    @property
    def size(self) -> int:
        return self.base + self.K * (self.n_bins + 1)

    def token(self, k: int, b: int) -> int:
        return self.base + k * (self.n_bins + 1) + int(b)

    def null(self, k: int) -> int:
        return self.base + k * (self.n_bins + 1) + self.n_bins

    def prompt(self, bins: np.ndarray, keep: np.ndarray) -> np.ndarray:
        """bins, keep: (B,K) -> (B,K) token ids (null token where keep is False)."""
        out = np.zeros(bins.shape, dtype=np.int64)
        for k in range(self.K):
            out[:, k] = np.where(keep[:, k], self.base + k * (self.n_bins + 1) + bins[:, k], self.null(k))
        return out


def build_training_batch(
    token_lists: typing.Sequence[typing.Sequence[int]],
    prompt_ids: np.ndarray,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    max_len: int,
):
    """-> input_ids, attention_mask, labels (all (B, P + 2 + max_len)); labels are -100 on BOS, condition tokens and padding."""
    B, K = prompt_ids.shape
    P = K + 1
    T = P + max_len + 1
    ids = np.full((B, T), pad_id, dtype=np.int64)
    am = np.zeros((B, T), dtype=np.int64)
    lab = np.full((B, T), -100, dtype=np.int64)
    for i, toks in enumerate(token_lists):
        toks = list(toks)[:max_len]
        seq = [bos_id] + prompt_ids[i].tolist() + toks + [eos_id]
        ids[i, :len(seq)] = seq
        am[i, :len(seq)] = 1
        lab[i, P:len(seq)] = seq[P:]
    return torch.as_tensor(ids), torch.as_tensor(am), torch.as_tensor(lab)


@torch.no_grad()
def sample_gpt2(
    model,
    prompt: torch.Tensor,
    base_vocab: int,
    eos_id: int,
    pad_id: int,
    bos_id: int,
    max_new: int = 256,
    min_new: int = 0,
    temperature: float = 0.8,
    top_k: typing.Optional[int] = 50,
    null_prompt: typing.Optional[torch.Tensor] = None,
    cfg_scale: float = 0.0,
    generator: typing.Optional[torch.Generator] = None,
) -> typing.List[typing.List[int]]:
    """prompt: (B, P) ids ([BOS] + condition tokens). Returns the generated SMILES token ids of every sample (without EOS)."""
    from diffchemberta.sampling import top_k_filter
    if cfg_scale != 0.0 and null_prompt is None:
        raise ValueError('cfg_scale != 0 needs null_prompt')
    B = prompt.shape[0]
    device = prompt.device
    use_cfg = cfg_scale != 0.0
    n_pos = getattr(getattr(model, 'config', None), 'n_positions', None)
    if n_pos is not None:                       # the position table of GPT-2 is finite: [prompt] + generated tokens (+ EOS) must fit
        max_new = max(1, min(max_new, n_pos - prompt.shape[1] - 1))

    out_c = model(input_ids=prompt, use_cache=True)
    past_c = out_c.past_key_values
    logits_c = out_c.logits[:, -1].float()
    if use_cfg:
        out_u = model(input_ids=null_prompt, use_cache=True)
        past_u = out_u.past_key_values
        logits_u = out_u.logits[:, -1].float()

    generated = [[] for _ in range(B)]
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    for step in range(max_new):
        logits = (1.0 + cfg_scale) * logits_c - cfg_scale * logits_u if use_cfg else logits_c
        logits = logits.clone()
        logits[:, base_vocab:] = -float('inf')           # never emit condition tokens
        logits[:, pad_id] = -float('inf')
        logits[:, bos_id] = -float('inf')
        if step < min_new:
            logits[:, eos_id] = -float('inf')             # forbid stopping before min_new tokens (length-matched generation)
        probs = torch.softmax(top_k_filter(logits / temperature, top_k), dim=-1)
        nxt = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        nxt = torch.where(finished, torch.full_like(nxt, pad_id), nxt)
        for i in range(B):
            if not finished[i]:
                tok = int(nxt[i])
                if tok == eos_id:
                    finished[i] = True
                else:
                    generated[i].append(tok)
        if finished.all():
            break
        out_c = model(input_ids=nxt[:, None], past_key_values=past_c, use_cache=True)
        past_c, logits_c = out_c.past_key_values, out_c.logits[:, -1].float()
        if use_cfg:
            out_u = model(input_ids=nxt[:, None], past_key_values=past_u, use_cache=True)
            past_u, logits_u = out_u.past_key_values, out_u.logits[:, -1].float()
    return generated
