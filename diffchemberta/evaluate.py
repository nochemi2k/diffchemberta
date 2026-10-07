import json
import torch
import typing

import sentencepiece as spm
import numpy as np

from transformers import RobertaConfig, RobertaForMaskedLM
from diffchemberta.dit import DiT

class SentencePieceTokenizer:
    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)

        self.pad_id = self.sp.piece_to_id('[PAD]')
        self.unk_id = self.sp.piece_to_id('[UNK]')
        self.mask_id = self.sp.piece_to_id('[MASK]')

        self.vocab_size = self.sp.get_piece_size()

    def encode(self, text: str) -> typing.List[int]:
        return self.sp.encode_as_ids(text)

    def decode(self, ids: typing.List[int]) -> str:
        return self.sp.decode_ids(ids)

    def __len__(self):
        return self.vocab_size

class ModelInterface:
    def __init__(
        self,
        checkpoint_path : str,
        model_type : typing.Literal['dit', 'roberta', 'roberta-mdlm'],
        tokenizer_path : str,
        model_config : typing.Dict[str, typing.Dict[str, typing.Any]],
        device : typing.Optional[str] = 'cpu',
        max_length : int = 256
    ) -> None:

        self.max_length = max_length
        self.model_type = model_type
        self.device = device

        if model_type == 'dit':
            self.model = torch.compile(DiT(**model_config['dit']))
            self.model.load_state_dict(torch.load(checkpoint_path)['model_state_dict'])
        elif model_type == 'roberta':
            self.model = RobertaForMaskedLM.from_pretrained(checkpoint_path)
        elif model_type == 'roberta-mdlm':
            self.model = torch.compile(RobertaForMaskedLM(RobertaConfig(**model_config['roberta'])))
            self.model.load_state_dict(torch.load(checkpoint_path)['model_state_dict'])
        else:
            raise ValueError(f"Got unexpected model type: {model_type}")
        
        self.model.to(device)
        self.model.eval()
        self.tokenizer = SentencePieceTokenizer(tokenizer_path)

    def __get_model_args(
        self,
        smiles : typing.Union[str, typing.List[str]]
    ) -> typing.Dict[str, torch.Tensor]:
        if isinstance(smiles, str):
            smiles = [smiles]

        token_ids = [self.tokenizer.encode(cur)[:self.max_length] for cur in smiles]
        attention_mask = [
            ([1] * len(cur)) + ([0] * (self.max_length - len(cur))) 
            for cur in token_ids
        ]
        token_ids_padded = [
            cur + [self.tokenizer.pad_id] * (self.max_length - len(cur))
            for cur in token_ids
        ]

        model_args = {
            'input_ids' : torch.tensor(token_ids_padded, dtype=torch.int64, device=self.device),
            'attention_mask' : torch.tensor(attention_mask, dtype=torch.int64, device=self.device),
            
        }

        if self.model_type == 'dit':
            model_args['t'] = torch.zeros((len(smiles),), dtype=torch.float32, device=self.device)

        return model_args

    @torch.inference_mode
    def __get_last_hidden_state(
        self,
        model_args : typing.Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        if self.model_type == 'dit':
            attention_mask = model_args['attention_mask'].unsqueeze(1).unsqueeze(2)
            x = self.model.pos_embed(self.model.x_embedder(model_args['input_ids']))  # (N, T, D)
            t = self.model.t_embedder(model_args['t'])                   # (N, D)
            for block in self.model.blocks:
                x = block(x, t, mask=attention_mask)                      # (N, T, D)
            return x
        else:
            return self.model(**model_args, output_hidden_states=True).hidden_states[-1]
            
    def __call__(
        self,
        smiles : typing.Union[str, typing.List[str]]
    ) -> np.ndarray:
        
        model_args = self.__get_model_args(smiles)

        last_hidden_states = self.__get_last_hidden_state(model_args)
        
        embeddings = (
            last_hidden_states * model_args['attention_mask'].unsqueeze(-1)
        ).sum(dim=1) / model_args['attention_mask'].sum(dim=1).unsqueeze(-1).to(torch.float32)

        return embeddings.cpu().numpy()

        