"""Property-conditional DiT and a noise-aware property predictor built on the same pre-trained backbone.

ConditionalDiT
    The pre-trained DiT-MDLM receives the noise level t through adaLN-Zero (c = TimestepEmbedder(t)).
    Here the conditioning vector becomes  c = TimestepEmbedder(t) + sum_k PropertyEmbed_k(y_k),  where every property k has
    a sinusoidal-feature MLP and a learned "null" embedding that replaces it when the property is dropped
    (classifier-free guidance training) or not specified. The last layer of every MLP is zero-initialised, so the
    network is exactly the pre-trained DiT at the start of fine-tuning.

NoisyPredictor
    Regression head on the same backbone that predicts a (standardised) property from a *partially masked* sequence z_t and t.
    It is differentiable with respect to the token embeddings (`inputs_embeds`), which is what classifier guidance needs.
"""
import math
import typing

import torch
import torch.nn as nn

from diffchemberta.dit import DiT


def _value_features(v: torch.Tensor, dim: int = 64, lo: float = 0.25, hi: float = 16.0) -> torch.Tensor:
    """Sinusoidal features of a standardised scalar, v: (B,) -> (B, dim); geometric frequencies lo..hi rad per z-unit."""
    half = dim // 2
    freqs = torch.exp(torch.linspace(math.log(lo), math.log(hi), half, device=v.device, dtype=torch.float32))
    args = v.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class PropertyConditioner(nn.Module):
    def __init__(self, n_props: int, hidden_size: int, feat_dim: int = 64):
        super().__init__()
        self.n_props = n_props
        self.feat_dim = feat_dim
        self.mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(feat_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
            for _ in range(n_props)
        ])
        # zero init: loading a pre-trained unconditional DiT gives exactly the same network for any (or no) condition
        self.null = nn.Parameter(torch.zeros(n_props, hidden_size))
        for mlp in self.mlps:
            nn.init.constant_(mlp[-1].weight, 0.0)
            nn.init.constant_(mlp[-1].bias, 0.0)

    def forward(self, values: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """values: (B,K) standardised properties; keep: (B,K) bool, False -> the null embedding of that property."""
        values = torch.nan_to_num(values.float())  # dropped properties may carry NaN placeholders
        out = 0.0
        for k in range(self.n_props):
            emb = self.mlps[k](_value_features(values[:, k], self.feat_dim).to(self.null.dtype))
            out = out + torch.where(keep[:, k:k + 1], emb, self.null[k][None].expand_as(emb))
        return out


class ConditionalDiT(DiT):
    def __init__(self, n_props: int, **dit_kwargs):
        super().__init__(**dit_kwargs)
        hidden = self.x_embedder.embedding_dim
        self.n_props = n_props
        self.cond = PropertyConditioner(n_props, hidden)

    def conditioning(self, t, cond=None, keep=None) -> torch.Tensor:
        c = self.t_embedder(t)
        B = c.shape[0]
        if cond is None:
            cond = torch.zeros(B, self.n_props, device=c.device)
            keep = torch.zeros(B, self.n_props, dtype=torch.bool, device=c.device)
        elif keep is None:
            keep = torch.ones_like(cond, dtype=torch.bool)
        return c + self.cond(cond, keep).to(c.dtype)

    def hidden_states(self, input_ids=None, t=None, attention_mask=None, cond=None, keep=None, inputs_embeds=None):
        """Output of the last transformer block, (B, L, D). Exactly one of input_ids / inputs_embeds is given."""
        if attention_mask is not None and attention_mask.dim() == 2:
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        if inputs_embeds is None:
            inputs_embeds = self.x_embedder(input_ids)
        if t is None:
            t = torch.zeros(inputs_embeds.shape[0], dtype=torch.float32, device=inputs_embeds.device)
        x = self.pos_embed(inputs_embeds)
        c = self.conditioning(t, cond, keep)
        for block in self.blocks:
            x = block(x, c, mask=attention_mask)
        return x, c

    def forward(self, input_ids=None, t=None, attention_mask=None, cond=None, keep=None, inputs_embeds=None, **kwargs):
        x, c = self.hidden_states(input_ids, t, attention_mask, cond, keep, inputs_embeds)
        return self.final_layer(x, c)


class NoisyPredictor(nn.Module):
    """p(y | z_t, t): mean-pooled backbone features -> MLP -> standardised scalar. Backbone = ConditionalDiT without conditioning."""

    def __init__(self, backbone: ConditionalDiT, head_hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        d = backbone.x_embedder.embedding_dim
        self.head = nn.Sequential(nn.Linear(d, head_hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(head_hidden, 1))

    def forward(self, input_ids=None, t=None, attention_mask=None, inputs_embeds=None) -> torch.Tensor:
        h, _ = self.backbone.hidden_states(input_ids, t, attention_mask, None, None, inputs_embeds)
        if attention_mask is None:
            pooled = h.mean(dim=1)
        else:
            m = attention_mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(pooled).squeeze(-1)


def strip_compile_prefix(state_dict: dict) -> dict:
    out = {}
    for k, v in state_dict.items():
        for prefix in ('_orig_mod.', 'module.'):
            if k.startswith(prefix):
                k = k[len(prefix):]
        out[k] = v
    return out


def build_conditional_dit(
    dit_config: dict,
    n_props: int,
    checkpoint_path: typing.Optional[str] = None,
    map_location='cpu',
) -> ConditionalDiT:
    """Builds the ConditionalDiT and loads a pre-trained *unconditional* DiT-MDLM checkpoint (cond.* weights stay at init)
    or a previously fine-tuned conditional checkpoint (all weights present)."""
    model = ConditionalDiT(n_props=n_props, **dit_config)
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location=map_location)
        state = strip_compile_prefix(ckpt.get('model_state_dict', ckpt))
        missing, unexpected = model.load_state_dict(state, strict=False)
        bad_missing = [k for k in missing if not k.startswith('cond.')]
        if bad_missing or unexpected:
            raise RuntimeError(f'checkpoint mismatch: missing={bad_missing[:5]} unexpected={list(unexpected)[:5]}')
    return model
