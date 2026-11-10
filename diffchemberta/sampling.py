"""Masked-diffusion sampling with templates (unconditional, infilling), classifier-free guidance and predictor guidance.

The reverse process is the one used for the generation benchmark (generation.ipynb): all positions that are [MASK] at time t are
unmasked independently with probability (t - s) / t on a uniform grid t = 1 -> 0, the clean-token distribution is
softmax(logits / temperature) restricted to the top-k tokens with [MASK] and [PAD] excluded (SUBS parameterisation).

Templates make infilling free: tokens that are not [MASK] in the template are never changed, so a fixed fragment can be placed
anywhere in the sequence and the model fills the rest with bidirectional context.

Guidance (both optional, both act on the logits of the masked positions before sampling):
    classifier-free : l = (1 + w) * l_cond - w * l_null
    predictor       : l = l + w_p * s,  s[b, l, v] = grad_e log p(y*|z_t, t) . (E[v] - e_current[b, l])
                      (first-order Taylor estimate of the change of the predictor log-likelihood when the token at position l
                      becomes v; exact for predictors that are linear in the token embeddings)
"""
import typing

import numpy as np
import torch


def top_k_filter(logits: torch.Tensor, top_k: typing.Optional[int]) -> torch.Tensor:
    if top_k is None or top_k <= 0 or top_k >= logits.shape[-1]:
        return logits
    values, _ = torch.topk(logits, k=top_k, dim=-1)
    threshold = values[..., -1, None]
    return torch.where(logits < threshold, torch.full_like(logits, -float('inf')), logits)


# ----------------------------------------------------------------------------------------------------------- adapters
def dit_logits_fn(model, cond: typing.Optional[torch.Tensor] = None, keep: typing.Optional[torch.Tensor] = None, autocast_device: str = None):
    """Callable (ids, attention_mask, t) -> logits for DiT / ConditionalDiT. cond=None uses the null embeddings."""
    def fn(ids, am, t):
        kw = {}
        if cond is not None or hasattr(model, 'n_props'):
            kw = {'cond': cond, 'keep': keep}
        if autocast_device == 'cuda':
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(input_ids=ids, t=t, attention_mask=am, **kw)
        else:
            out = model(input_ids=ids, t=t, attention_mask=am, **kw)
        return out.float()
    return fn


def roberta_logits_fn(model, autocast_device: str = None):
    """Callable for RobertaForMaskedLM (MLM or MDLM checkpoints; these models are not conditioned on t)."""
    def fn(ids, am, t):
        if autocast_device == 'cuda':
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(input_ids=ids, attention_mask=am, return_dict=True).logits
        else:
            out = model(input_ids=ids, attention_mask=am, return_dict=True).logits
        return out.float()
    return fn


# --------------------------------------------------------------------------------------------------------- guidance
class TaylorGuidance:
    """Predictor guidance towards a target value of a property.

    predictor : NoisyPredictor (or any module with forward(inputs_embeds=, t=, attention_mask=) -> (B,) standardised value)
    embedding : nn.Embedding that maps token ids to the predictor's input embeddings (backbone.x_embedder)
    target    : standardised target value y*
    sigma     : std of the Gaussian likelihood p(y|z) = N(mu(z), sigma^2) in standardised units; smaller = stronger guidance
    """

    def __init__(self, predictor, embedding, target: float, sigma: float = 0.5):
        self.predictor = predictor.eval()
        self.embedding = embedding
        self.target = float(target)
        self.sigma = float(sigma)

    def score(self, ids: torch.Tensor, am: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            e = self.embedding(ids).detach().float().requires_grad_(True)
            mu = self.predictor(inputs_embeds=e, t=t, attention_mask=am).float()
            logp = -((mu - self.target) ** 2) / (2 * self.sigma ** 2)
            (grad,) = torch.autograd.grad(logp.sum(), e)
        table = self.embedding.weight.detach().float()                     # (V, D)
        score = grad @ table.T - (grad * e.detach()).sum(-1, keepdim=True)  # (B, L, V)
        return score


# ----------------------------------------------------------------------------------------------------------- sampler
@torch.no_grad()
def sample_diffusion(
    logits_fn: typing.Callable,
    template: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_id: int,
    pad_id: int,
    steps: int = 50,
    temperature: float = 0.8,
    top_k: typing.Optional[int] = 50,
    null_logits_fn: typing.Optional[typing.Callable] = None,
    cfg_scale: float = 0.0,
    guidance: typing.Optional[TaylorGuidance] = None,
    guidance_scale: float = 0.0,
    generator: typing.Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Returns the final token ids (B, L). Positions of the template that are not [MASK] are returned unchanged."""
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    if cfg_scale != 0.0 and null_logits_fn is None:
        raise ValueError('cfg_scale != 0 needs null_logits_fn')
    device = template.device
    B = template.shape[0]
    ids = template.clone()
    active = attention_mask.bool()
    grid = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)

    def step_logits(cur_ids, t_val):
        t = torch.full((B,), float(t_val), dtype=torch.float32, device=device)
        logits = logits_fn(cur_ids, attention_mask, t)
        if cfg_scale != 0.0:
            logits = (1.0 + cfg_scale) * logits - cfg_scale * null_logits_fn(cur_ids, attention_mask, t)
        if guidance is not None and guidance_scale != 0.0:
            logits = logits + guidance_scale * guidance.score(cur_ids, attention_mask, t)
        logits = logits.clone()
        logits[..., mask_id] = -float('inf')
        logits[..., pad_id] = -float('inf')
        logits = top_k_filter(logits / temperature, top_k)
        return torch.softmax(logits, dim=-1)

    def draw(probs):
        flat = probs.reshape(-1, probs.shape[-1])
        return torch.multinomial(flat, 1, generator=generator).reshape(B, -1)

    for i in range(steps):
        t, s = float(grid[i]), float(grid[i + 1])
        masked = (ids == mask_id) & active
        if not masked.any():
            break
        sampled = draw(step_logits(ids, t))
        p_unmask = 1.0 if t <= 1e-12 else (t - s) / t
        rnd = torch.rand(ids.shape, device=device, generator=generator)
        ids = torch.where(masked & (rnd < p_unmask), sampled, ids)

    masked = (ids == mask_id) & active
    if masked.any():
        sampled = draw(step_logits(ids, 0.0))
        ids = torch.where(masked, sampled, ids)
    return ids


# ---------------------------------------------------------------------------------------------------------- templates
def sample_lengths(hist: typing.Sequence[float], n: int, max_len: int, rng: np.random.Generator, min_len: int = 1) -> np.ndarray:
    p = np.asarray(hist, dtype=np.float64)
    p = p / p.sum()
    lens = rng.choice(np.arange(len(p)), size=n, p=p)
    return np.clip(lens, min_len, max_len)


def unconditional_template(lengths: np.ndarray, mask_id: int, pad_id: int, device) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    L = int(lengths.max())
    ids = torch.full((len(lengths), L), pad_id, dtype=torch.long)
    am = torch.zeros((len(lengths), L), dtype=torch.long)
    for i, l in enumerate(lengths):
        ids[i, :l] = mask_id
        am[i, :l] = 1
    return ids.to(device), am.to(device)


def infill_template(
    fixed: typing.Sequence[typing.Sequence[int]],
    lengths: typing.Sequence[int],
    layout: str,
    mask_id: int,
    pad_id: int,
    rng: np.random.Generator,
    device,
) -> typing.Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fixed[i]: token ids that must appear contiguously in sample i; lengths[i]: total number of tokens (>= len(fixed[i]));
    layout: 'prefix' (fragment first), 'suffix' (fragment last) or 'middle' (random offset).
    Returns ids, attention_mask and a boolean mask of the fixed positions."""
    B = len(fixed)
    L = int(max(lengths))
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    am = torch.zeros((B, L), dtype=torch.long)
    fx = torch.zeros((B, L), dtype=torch.bool)
    for i, (f, n) in enumerate(zip(fixed, lengths)):
        n = max(int(n), len(f))
        ids[i, :n] = mask_id
        am[i, :n] = 1
        if layout == 'prefix':
            start = 0
        elif layout == 'suffix':
            start = n - len(f)
        elif layout == 'middle':
            start = int(rng.integers(0, n - len(f) + 1))
        else:
            raise ValueError(f'unknown layout {layout!r}')
        ids[i, start:start + len(f)] = torch.as_tensor(list(f), dtype=torch.long)
        fx[i, start:start + len(f)] = True
    return ids.to(device), am.to(device), fx.to(device)


def decode_batch(tokenizer, ids: torch.Tensor, am: torch.Tensor) -> typing.List[str]:
    ids = ids.cpu().numpy()
    lens = am.sum(dim=1).cpu().numpy()
    return [tokenizer.decode(ids[i, :int(l)].tolist()) for i, l in enumerate(lens)]
