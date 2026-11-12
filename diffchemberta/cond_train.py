"""Training utilities shared by the conditional DiT, the GPT-2 baseline and the noise-aware predictor.

The MDLM objective is the one of train/train_dit.py (log-linear schedule, substitution parameterisation, loss on masked tokens
weighted by alpha'_t / (1 - alpha_t)); it is re-implemented here without the in-place update of `t` that
`LogLinearSchedule.grad` performs, and with dynamic padding so that fine-tuning on short SMILES is fast.
"""
import typing

import numpy as np
import sentencepiece as spm
import torch
from torch.utils.data import Dataset

from diffchemberta.diff_schedule import LogLinearSchedule


class SPTokenizer:
    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)
        self.pad_id = self.sp.piece_to_id('[PAD]')
        self.unk_id = self.sp.piece_to_id('[UNK]')
        self.mask_id = self.sp.piece_to_id('[MASK]')
        self.bos_id = self.sp.bos_id()
        self.eos_id = self.sp.eos_id()
        self.vocab_size = self.sp.get_piece_size()

    def encode(self, text: str) -> typing.List[int]:
        return self.sp.encode_as_ids(text)

    def decode(self, ids: typing.Sequence[int]) -> str:
        return self.sp.decode_ids(list(ids))

    def encode_fragment(self, text: str) -> typing.List[int]:
        """Tokens of a SMILES fragment that is NOT at the start of a sequence: SentencePiece prepends a dummy-prefix marker
        to the first piece, which would decode to a space inside the SMILES (and RDKit stops parsing at the space)."""
        pieces = self.sp.encode_as_pieces(text)
        first = pieces[0]
        if first.startswith('\u2581'):
            rest = first[1:]
            repl = []
            if rest:
                if self.sp.piece_to_id(rest) != self.unk_id:
                    repl = [rest]
                else:
                    repl = list(rest)               # single characters are always in the vocabulary (character_coverage = 1.0)
            pieces = repl + pieces[1:]
        return [self.sp.piece_to_id(p) for p in pieces]


class SmilesPropertyDataset(Dataset):
    """SMILES with (optional) standardised property vectors; tokens are truncated to max_length."""

    def __init__(self, smiles: typing.Sequence[str], tokenizer: SPTokenizer, props: typing.Optional[np.ndarray] = None,
                 max_length: int = 256, targets: typing.Optional[np.ndarray] = None):
        self.smiles = list(smiles)
        self.tok = tokenizer
        self.props = props
        self.targets = targets
        self.max_length = max_length

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, i):
        ids = self.tok.encode(self.smiles[i])[:self.max_length]
        item = {'ids': ids}
        if self.props is not None:
            item['props'] = self.props[i]
        if self.targets is not None:
            item['target'] = self.targets[i]
        return item


def collate_pad(batch, pad_id: int):
    L = max(len(b['ids']) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    am = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, :len(b['ids'])] = torch.as_tensor(b['ids'], dtype=torch.long)
        am[i, :len(b['ids'])] = 1
    out = {'ids': ids, 'am': am}
    if 'props' in batch[0]:
        out['props'] = torch.as_tensor(np.stack([b['props'] for b in batch]), dtype=torch.float32)
    if 'target' in batch[0]:
        out['target'] = torch.as_tensor(np.asarray([b['target'] for b in batch]), dtype=torch.float32)
    return out


_SCHEDULE = LogLinearSchedule()


def corrupt(ids: torch.Tensor, am: torch.Tensor, mask_id: int, generator: typing.Optional[torch.Generator] = None):
    """Forward process: t ~ U(0,1), every active token is masked with probability 1 - alpha_t = t (1 - eps)."""
    B, L = ids.shape
    t = torch.rand(B, device=ids.device, generator=generator)
    alpha = _SCHEDULE(t.clone())
    is_cor = (torch.rand(B, L, device=ids.device, generator=generator) < (1 - alpha)[:, None]) & am.bool()
    z = torch.where(is_cor, torch.full_like(ids, mask_id), ids)
    return z, t, is_cor


def mdlm_loss(logits: torch.Tensor, original: torch.Tensor, is_cor: torch.Tensor, t: torch.Tensor, mask_id: int) -> torch.Tensor:
    logits = logits.float().clone()
    logits[..., mask_id] = -1e9
    logp = torch.log_softmax(logits, dim=-1)
    tok_logp = torch.gather(logp, -1, original.unsqueeze(-1)).squeeze(-1)
    alpha = _SCHEDULE(t.clone())
    grad = _SCHEDULE.grad(t.clone())
    w = grad / (1.0 - alpha + 1e-7)
    return ((tok_logp * is_cor.float()).sum(-1) * w).mean()


def sample_keep(B: int, K: int, device, p_drop_all: float = 0.1, p_drop_each: float = 0.1,
                generator: typing.Optional[torch.Generator] = None, p_single: float = 0.0) -> torch.Tensor:
    """Condition dropout for classifier-free guidance training: with probability p_drop_all every property is dropped,
    otherwise each property is dropped independently with probability p_drop_each (so subsets of properties are learnt).
    p_single > 0: with that probability exactly ONE randomly chosen property is kept (the others are dropped), which gives
    the single-property conditions (used at sampling time) many more training examples."""
    drop_all = torch.rand(B, 1, device=device, generator=generator) < p_drop_all
    drop_each = torch.rand(B, K, device=device, generator=generator) < p_drop_each
    keep = ~(drop_all | drop_each)
    if p_single > 0.0 and K > 1:
        single = torch.rand(B, 1, device=device, generator=generator) < p_single
        which = torch.randint(0, K, (B,), device=device, generator=generator)
        only = torch.nn.functional.one_hot(which, K).bool()
        keep = torch.where(single, only, keep)
    return keep
