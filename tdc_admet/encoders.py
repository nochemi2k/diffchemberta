"""The five pre-trained encoders behind one interface (same pooling as the paper: mean over non-padding tokens of the last layer).

    mlm15, mlm50 : RoBERTa MLM (HF directory)               final hidden state
    mdlm         : RoBERTa-MDLM (.pt, model_state_dict)       final hidden state
    dit          : DiT-MDLM (.pt, model_state_dict)           output of the last block at t = 0
    gpt2         : GPT-2 (HF directory, tokenizer with EOS)   final hidden state after ln_f
Checkpoints are those of the main experiments (checkpoints/..., step 1,000,000). Batches are padded to the longest sequence of the
batch (not to 256); the attention mask makes this equivalent to padding to 256.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

from common import REPO

sys.path.insert(0, REPO)
from diffchemberta.evaluate import SentencePieceTokenizer  # noqa: E402

MODELS = {
    'mlm15': dict(kind='roberta', path='checkpoints/roberta-mlm-15/checkpoint-1000000', tok='checkpoints/chembl_sp_bpe.model'),
    'mlm50': dict(kind='roberta', path='checkpoints/roberta-mlm-50/checkpoint-1000000', tok='checkpoints/chembl_sp_bpe.model'),
    'mdlm': dict(kind='roberta-mdlm', path='checkpoints/roberta-mdlm/checkpoint_step_1000000.pt', tok='checkpoints/chembl_sp_bpe.model'),
    'dit': dict(kind='dit', path='checkpoints/dit-mdlm/checkpoint_step_1000000.pt', tok='checkpoints/chembl_sp_bpe.model'),
    'gpt2': dict(kind='gpt2', path='checkpoints/gpt2/checkpoint-1000000', tok='checkpoints/chembl_sp_bpe_with_eos.model'),
}


def _load_state(path):
    ckpt = torch.load(path, map_location='cpu')
    state = ckpt.get('model_state_dict', ckpt)
    return {k.removeprefix('_orig_mod.'): v for k, v in state.items()}  # checkpoints were saved from torch.compile wrappers


class Encoder(nn.Module):
    def __init__(self, key, repo=REPO, max_length=256):
        super().__init__()
        cfg = MODELS[key]
        self.key, self.kind, self.max_length = key, cfg['kind'], max_length
        path = os.path.join(repo, cfg['path'])
        with open(os.path.join(repo, 'model_config.json')) as fp:
            mc = json.load(fp)
        if self.kind == 'roberta':
            from transformers import RobertaForMaskedLM
            self.net = RobertaForMaskedLM.from_pretrained(path)
            self.hidden_size = self.net.config.hidden_size
        elif self.kind == 'roberta-mdlm':
            from transformers import RobertaConfig, RobertaForMaskedLM
            self.net = RobertaForMaskedLM(RobertaConfig(**mc['roberta']))
            self.net.load_state_dict(_load_state(path))
            self.hidden_size = mc['roberta']['hidden_size']
        elif self.kind == 'dit':
            from diffchemberta.dit import DiT
            self.net = DiT(**mc['dit'])
            self.net.load_state_dict(_load_state(path))
            self.hidden_size = mc['dit']['hidden_size']
        elif self.kind == 'gpt2':
            from transformers import GPT2LMHeadModel
            self.net = GPT2LMHeadModel.from_pretrained(path)
            self.hidden_size = self.net.config.hidden_size
        else:
            raise ValueError(self.kind)
        self.tokenizer = SentencePieceTokenizer(os.path.join(repo, cfg['tok']))

    def tokenize(self, smiles):
        return [self.tokenizer.encode(s)[: self.max_length] or [self.tokenizer.unk_id] for s in smiles]

    def collate(self, ids, device):
        L = max(len(t) for t in ids)
        pad = self.tokenizer.pad_id
        x = torch.full((len(ids), L), pad, dtype=torch.long)
        m = torch.zeros((len(ids), L), dtype=torch.long)
        for i, t in enumerate(ids):
            x[i, :len(t)] = torch.tensor(t)
            m[i, :len(t)] = 1
        return x.to(device), m.to(device)

    def forward(self, input_ids, attention_mask):
        """(B, L, D) last-layer hidden states."""
        if self.kind == 'dit':
            t = torch.zeros((input_ids.size(0),), dtype=torch.float32, device=input_ids.device)
            mask = attention_mask.unsqueeze(1).unsqueeze(2)
            x = self.net.pos_embed(self.net.x_embedder(input_ids))
            c = self.net.t_embedder(t)
            for block in self.net.blocks:
                x = block(x, c, mask=mask)
            return x
        kw = {'use_cache': False} if self.kind == 'gpt2' else {}
        out = self.net(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, **kw)
        return out.hidden_states[-1]


def mean_pool(hidden, mask):
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)


@torch.inference_mode()
def embed_all(enc, smiles, device, batch_size=256, amp=False):
    """Mean-pooled embeddings (N, D) float32 in the order of `smiles`; sequences are length-sorted for speed."""
    enc.eval().to(device)
    ids = enc.tokenize(smiles)
    order = np.argsort([len(t) for t in ids], kind='stable')
    out = np.zeros((len(ids), enc.hidden_size), dtype=np.float32)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        x, m = enc.collate([ids[i] for i in idx], device)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            h = enc(x, m)
        out[idx] = mean_pool(h.float(), m).cpu().numpy()
    return out
