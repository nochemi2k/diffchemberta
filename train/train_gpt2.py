import os
import gc
import random
from typing import List, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter  
import sentencepiece as spm
import numpy as np
from tqdm.auto import tqdm

from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

class SentencePieceTokenizer:
    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)
        
        self.pad_id = self.sp.piece_to_id('[PAD]')
        self.unk_id = self.sp.piece_to_id('[UNK]')
        self.mask_id = self.sp.piece_to_id('[MASK]')
        
        self.bos_id = self.sp.piece_to_id('[BOS]')
        self.eos_id = self.sp.piece_to_id('[EOS]')

        self.vocab_size = self.sp.get_piece_size()
        
    def encode(self, text: str) -> List[int]:
        return self.sp.encode_as_ids(text, add_bos=True, add_eos=True)
    
    def decode(self, ids: List[int]) -> str:
        return self.sp.decode_ids(ids)
    
    def __len__(self):
        return self.vocab_size

class HFTokenizerAdapter:
    def __init__(self, tokenizer: SentencePieceTokenizer):
        self.tokenizer = tokenizer

        self.pad_token_id = tokenizer.pad_id
        self.mask_token_id = tokenizer.mask_id
        self.unk_token_id = tokenizer.unk_id
        self.bos_token_id = tokenizer.bos_id
        self.eos_token_id = tokenizer.eos_id

        self.vocab_size = tokenizer.vocab_size

        self.pad_token = tokenizer.sp.id_to_piece(tokenizer.pad_id)
        self.mask_token = tokenizer.sp.id_to_piece(tokenizer.mask_id)
        self.unk_token = tokenizer.sp.id_to_piece(tokenizer.unk_id)
        self.bos_token = tokenizer.sp.id_to_piece(tokenizer.bos_id)
        self.eos_token = tokenizer.sp.id_to_piece(tokenizer.eos_id)


        self.model_input_names = [
            "input_ids",
            "attention_mask",
        ]

        self.all_special_ids = [
            self.pad_token_id,
            self.mask_token_id,
            self.unk_token_id,
            self.bos_token_id,
            self.eos_token_id
        ]

    def __len__(self):
        return self.vocab_size

    def get_vocab(self):
        return {
            self.tokenizer.sp.id_to_piece(i): i
            for i in range(self.vocab_size)
        }

    def convert_tokens_to_ids(self, tokens):
        """
        Поддерживает как один token, так и список tokens.
        """
        if isinstance(tokens, str):
            return self.tokenizer.sp.piece_to_id(tokens)

        return [
            self.tokenizer.sp.piece_to_id(token)
            for token in tokens
        ]

    def convert_ids_to_tokens(self, ids):
        """
        Поддерживает как один id, так и список ids.
        """
        if isinstance(ids, int):
            return self.tokenizer.sp.id_to_piece(ids)

        return [
            self.tokenizer.sp.id_to_piece(int(idx))
            for idx in ids
        ]

    def get_special_tokens_mask(
        self,
        token_ids_0,
        token_ids_1=None,
        already_has_special_tokens=False,
    ):
        special_ids = set(self.all_special_ids)

        result = [
            1 if int(token_id) in special_ids else 0
            for token_id in token_ids_0
        ]

        if token_ids_1 is not None:
            result += [
                1 if int(token_id) in special_ids else 0
                for token_id in token_ids_1
            ]

        return result

    def pad(
        self,
        encoded_inputs,
        padding=True,
        max_length=None,
        pad_to_multiple_of=None,
        return_tensors=None,
        **kwargs,
    ):
        input_ids = []
        attention_masks = []

        for item in encoded_inputs:
            input_ids.append(item["input_ids"])
            attention_masks.append(item["attention_mask"])

        input_ids = torch.stack([
            x if isinstance(x, torch.Tensor)
            else torch.tensor(x, dtype=torch.long)
            for x in input_ids
        ])

        attention_mask = torch.stack([
            x if isinstance(x, torch.Tensor)
            else torch.tensor(x, dtype=torch.long)
            for x in attention_masks
        ])

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    def save_pretrained(self, save_directory, **kwargs):
        os.makedirs(save_directory, exist_ok=True)
        return (save_directory,)

class IndexedSMILESDataset(Dataset):
    def __init__(
        self, 
        file_path: str, 
        tokenizer: SentencePieceTokenizer,
        max_length: int = 256,
        index_file: Optional[str] = None
    ):
        self.file_path = file_path
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        if index_file and os.path.exists(index_file):
            print(f"Загрузка индекса из {index_file}...")
            self.offsets = np.load(index_file)
        else:
            print(f"Создание индекса для {file_path}...")
            self.offsets = self._build_index()
            if index_file:
                np.save(index_file, self.offsets)
                print(f"Индекс сохранен в {index_file}")
        
        self.n_samples = len(self.offsets) - 1  
        print(f"Датасет содержит {self.n_samples} примеров")
        
    def _build_index(self) -> np.ndarray:
        offsets = [0]
        with open(self.file_path, 'rb') as f:
            while True:
                line = f.readline()
                if not line:
                    break
                offsets.append(f.tell())
        return np.array(offsets, dtype=np.int64)
    
    def __len__(self):
        return self.n_samples
    
    def _read_line(self, idx: int) -> str:
        with open(self.file_path, 'rb') as f:
            f.seek(self.offsets[idx])
            line = f.readline().decode('utf-8').strip()
        return line
    
    def __getitem__(self, idx: int) -> dict:
        smiles = self._read_line(idx)
        token_ids = self.tokenizer.encode(smiles)
        
        if len(token_ids) > self.max_length:
            token_ids = token_ids[:self.max_length]
        
        attention_mask = [1] * len(token_ids)
        padding_length = self.max_length - len(token_ids)
        token_ids = token_ids + [self.tokenizer.pad_id] * padding_length
        attention_mask = attention_mask + [0] * padding_length
        
        return {
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
        }

def train_gpt2(
    output_dir: str,
    log_dir: str,
    train_file: str,
    val_file: str,
    tokenizer_model: str,
    train_index_file: str,
    val_index_file: str,
):
    seed = 42

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    os.makedirs(output_dir, exist_ok=True)

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    tokenizer = SentencePieceTokenizer(tokenizer_model)
    hf_tokenizer = HFTokenizerAdapter(tokenizer)

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset = IndexedSMILESDataset(
        file_path=train_file,
        tokenizer=tokenizer,
        max_length=256,
        index_file=train_index_file,
    )

    val_dataset = IndexedSMILESDataset(
        file_path=val_file,
        tokenizer=tokenizer,
        max_length=256,
        index_file=val_index_file,
    )

    # --------------------------------------------------------
    # RoBERTa data collator
    # --------------------------------------------------------

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=hf_tokenizer,
        mlm=False,
    )

    # --------------------------------------------------------
    # RoBERTa configuration
    # --------------------------------------------------------

    config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_positions=256,
        n_embd=768,
        n_layer=12,
        n_head=16,
        n_inner=768 * 2,  # 768 * 2, matching intermediate_size in your RoBERTa setup
        pad_token_id=tokenizer.pad_id,
        bos_token_id=tokenizer.bos_id,
        eos_token_id=tokenizer.eos_id,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )

    model = GPT2LMHeadModel(config)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"GPT-2 parameters: {n_params:,}")

    # --------------------------------------------------------
    # TrainingArguments
    # --------------------------------------------------------

    training_args = TrainingArguments(
        output_dir=output_dir,

        #max_steps=100_000,
        num_train_epochs=1,

        per_device_train_batch_size=384,
        per_device_eval_batch_size=384,

        gradient_accumulation_steps=1,

        learning_rate=3e-4,
        weight_decay=0.01,
        warmup_steps=1_000,

        lr_scheduler_type="constant_with_warmup",

        logging_strategy="steps",
        logging_steps=100,

        eval_strategy="steps",
        eval_steps=200_000,

        save_strategy="steps",
        save_steps=200_000,

        # Сохранить лучший checkpoint по eval_loss
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        dataloader_num_workers=4,
        dataloader_pin_memory=True,

        # Если GPU поддерживает BF16, лучше использовать bf16.
        # Иначе оставьте fp16=True.
        fp16=torch.cuda.is_available(),
        bf16=False,

        report_to=["tensorboard"],

        remove_unused_columns=False,

        seed=seed,
        data_seed=seed,

        optim="adamw_torch",

        # Для ускорения
        torch_compile=True,
    )

    # --------------------------------------------------------
    # Trainer
    # --------------------------------------------------------

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        processing_class=None
    )

    # --------------------------------------------------------
    # Обучение
    # --------------------------------------------------------

    trainer.train()

    # Финальное сохранение
    trainer.save_model(output_dir)

    print(f"Модель сохранена в: {output_dir}")

    return trainer

if __name__ == "__main__":
    train_gpt2(
        output_dir="checkpoints/gpt2",
        log_dir="logs/gpt2",

        train_file="data/train.txt",
        val_file="data/test.txt",

        tokenizer_model="checkpoints/chembl_sp_bpe_with_eos.model",

        train_index_file="data/train_index.npy",
        val_index_file="data/test_index.npy",
    )
