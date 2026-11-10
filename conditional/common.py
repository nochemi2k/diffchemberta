"""Shared helpers of the conditional-generation scripts (run them from the repository root, e.g. `python conditional/eval_cfg.py ...`)."""
import json
import os
import random
import sys
import typing

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diffchemberta.cond_dit import build_conditional_dit, strip_compile_prefix  # noqa: E402
from diffchemberta.cond_train import SPTokenizer  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(arg: typing.Optional[str] = None) -> str:
    if arg:
        return arg
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def read_lines(path: str, n: typing.Optional[int] = None) -> typing.List[str]:
    out = []
    with open(path) as fp:
        for line in fp:
            line = line.strip()
            if line:
                out.append(line)
                if n is not None and len(out) >= n:
                    break
    return out


def load_json(path: str):
    with open(path) as fp:
        return json.load(fp)


def length_hist(path: str) -> typing.List[float]:
    return load_json(path)


class LoadedModel:
    def __init__(self, kind, model, tokenizer, name):
        self.kind, self.model, self.tokenizer, self.name = kind, model, tokenizer, name


def load_model(spec: str, model_config: dict, tok_plain: str, tok_eos: typing.Optional[str], device: str) -> LoadedModel:
    """spec = '<kind>:<path>' with kind in {dit, roberta-mdlm, roberta-hf, gpt2}; optional name via '<name>=<kind>:<path>'.
        dit          pre-trained DiT-MDLM checkpoint (.pt, state dict under 'model_state_dict', possibly torch.compile prefixed)
        roberta-mdlm RoBERTa-MDLM checkpoint (.pt)            roberta-hf  RoBERTa MLM-15 / MLM-50 folder (save_pretrained)
        gpt2         GPT-2 folder (save_pretrained)  -- uses the tokenizer with EOS
    """
    name = None
    if '=' in spec.split(':')[0]:
        name, spec = spec.split('=', 1)
    kind, path = spec.split(':', 1)
    name = name or kind
    if kind == 'dit':
        model = build_conditional_dit(model_config['dit'], n_props=1, checkpoint_path=path)
        tok = SPTokenizer(tok_plain)
    elif kind == 'roberta-mdlm':
        from transformers import RobertaConfig, RobertaForMaskedLM
        model = RobertaForMaskedLM(RobertaConfig(**model_config['roberta']))
        ckpt = torch.load(path, map_location='cpu')
        model.load_state_dict(strip_compile_prefix(ckpt.get('model_state_dict', ckpt)))
        tok = SPTokenizer(tok_plain)
    elif kind == 'roberta-hf':
        from transformers import RobertaForMaskedLM
        model = RobertaForMaskedLM.from_pretrained(path)
        tok = SPTokenizer(tok_plain)
    elif kind == 'gpt2':
        from transformers import GPT2LMHeadModel
        model = GPT2LMHeadModel.from_pretrained(path)
        if tok_eos is None:
            raise ValueError('gpt2 needs --tokenizer-eos')
        tok = SPTokenizer(tok_eos)
    else:
        raise ValueError(f'unknown model kind {kind!r}')
    model.to(device).eval()
    return LoadedModel(kind, model, tok, name)
