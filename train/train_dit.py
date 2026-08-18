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

from diffchemberta.dit import DiT
from diffchemberta.diff_schedule import LogLinearSchedule, BaseSchedule


class SentencePieceTokenizer:
    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)
        
        self.pad_id = self.sp.piece_to_id('[PAD]')
        self.unk_id = self.sp.piece_to_id('[UNK]')
        self.mask_id = self.sp.piece_to_id('[MASK]')
        
        self.vocab_size = self.sp.get_piece_size()
        
    def encode(self, text: str) -> List[int]:
        return self.sp.encode_as_ids(text)
    
    def decode(self, ids: List[int]) -> str:
        return self.sp.decode_ids(ids)
    
    def __len__(self):
        return self.vocab_size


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


class DiffusionDataCollator:    
    def __init__(self, tokenizer: SentencePieceTokenizer, schedule: BaseSchedule):
        self.tokenizer = tokenizer
        self.schedule = schedule
        self.mask_id = tokenizer.mask_id
        
    def __call__(self, batch: List[dict]) -> dict:
        input_ids = torch.stack([item['input_ids'] for item in batch])
        attention_mask = torch.stack([item['attention_mask'] for item in batch])
        
        batch_size, seq_length = input_ids.shape
        
        t = torch.rand(batch_size, device=input_ids.device)
        alpha_t = self.schedule(t)
        
        mask_probs = (1 - alpha_t).unsqueeze(-1).expand(batch_size, seq_length)
        is_corrupted = torch.rand(batch_size, seq_length, device=input_ids.device) < mask_probs
        
        z_t = input_ids.clone()
        z_t[is_corrupted] = self.mask_id
        
        return {
            'input_ids': z_t,
            'original_ids': input_ids,
            'attention_mask': attention_mask,
            'is_corrupted': is_corrupted.to(torch.float32),
            't': t,
            'alpha_t': alpha_t,
        }

def compute_diffusion_loss(model, batch, schedule, mask_id):
    input_ids = batch['input_ids']
    original_ids = batch['original_ids']
    attention_mask = batch['attention_mask']
    is_corrupted = batch['is_corrupted'] # 1 for [MASK], 0 for clean
    t = batch['t']

    # 1. Get Logits
    logits = model(input_ids=input_ids, t=t, attention_mask=attention_mask)
    
    # 2. SUBS Parameterization: Zero out Mask token probability
    logits[:, :, mask_id] = -1e9
    
    # 3. Log Softmax for stability
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    
    # 4. Gather log-probs of the ground truth tokens
    per_token_loss = torch.gather(log_probs, dim=-1, index=original_ids.unsqueeze(-1)).squeeze(-1)
    
    # 5. MDLM Objective (Eq 11): Loss only on masked tokens
    # Unmasked tokens don't contribute (Carry-over unmasking)
    loss_mask = attention_mask * is_corrupted
    weighted_log_probs = per_token_loss * loss_mask
    
    # 6. Apply Diffusion Weights: alpha'_t / (1 - alpha_t)
    alpha_t_grad = schedule.grad(t)
    alpha_t = schedule(t)
    # Ensure denominator is stable
    weights = alpha_t_grad / (1.0 - alpha_t + 1e-7)
    
    # Sum over sequence, average over batch
    loss_per_sample = weighted_log_probs.sum(dim=-1) * weights
    return loss_per_sample.mean()

def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    schedule: BaseSchedule,
    mask_id: int,
    device: torch.device,
    lr_scheduler,
    grad_accum_steps: int = 1,
    writer: Optional[SummaryWriter] = None,
    global_step: int = 0,
    output_dir: str = None,  # <--- Добавлен параметр
    save_every_n_batches: int = 10000,  # <--- Добавлен параметр
    epoch: int = 0  # <--- Добавлен параметр для именования файлов
) -> tuple[float, int]:
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(progress_bar):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                 for k, v in batch.items()}
        
        loss = compute_diffusion_loss(model, batch, schedule, mask_id)
        
        loss = loss / grad_accum_steps
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        if (batch_idx + 1) % grad_accum_steps == 0:
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            
            # Логирование в TensorBoard каждый шаг оптимизатора
            if writer is not None:
                writer.add_scalar('Loss/train_batch', loss.item() * grad_accum_steps, global_step)
                writer.add_scalar('LR/learning_rate', optimizer.param_groups[0]['lr'], global_step)
            
            # Сохранение каждые save_every_n_batches шагов
            if output_dir and (global_step + 1) % save_every_n_batches == 0:
                checkpoint_path = os.path.join(
                    output_dir, 
                    f'checkpoint_step_{global_step + 1}.pt'
                )
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': lr_scheduler.state_dict(),
                    'train_loss': total_loss / max(n_batches, 1),
                    'config': CONFIG if 'CONFIG' in globals() else {},
                    'global_step': global_step + 1,
                }, checkpoint_path)
                print(f"\nЧекпоинт сохранен на шаге {global_step + 1}: {checkpoint_path}")
            
            global_step += 1
        
        total_loss += loss.item() * grad_accum_steps
        n_batches += 1
        
        avg_loss = total_loss / n_batches
        progress_bar.set_postfix({'loss': f'{avg_loss:.4f}'})
        
        if batch_idx % 100 == 0:
            torch.cuda.empty_cache()
    
    return total_loss / n_batches, global_step


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    schedule: BaseSchedule,
    mask_id: int,
    device: torch.device,
    max_batches: Optional[int] = None,
    writer: Optional[SummaryWriter] = None, # <--- Добавлен аргумент
    epoch: int = 0                          # <--- Добавлен аргумент
) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    
    progress_bar = tqdm(dataloader, desc="Evaluating")
    
    for batch_idx, batch in enumerate(progress_bar):
        if max_batches and batch_idx >= max_batches:
            break
            
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                 for k, v in batch.items()}
        
        loss = compute_diffusion_loss(model, batch, schedule, mask_id)
        
        total_loss += loss.item()
        n_batches += 1
        
        avg_loss = total_loss / n_batches
        progress_bar.set_postfix({'loss': f'{avg_loss:.4f}'})
    
    # Логирование среднего loss за эпоху
    if writer is not None:
        writer.add_scalar('Loss/test_epoch', avg_loss, epoch)
        
    return avg_loss

def load_checkpoint(checkpoint_path: str, model: nn.Module, optimizer: torch.optim.Optimizer, 
                   lr_scheduler, device: torch.device) -> dict:
    """Загрузка чекпоинта для возобновления обучения"""
    print(f"Загрузка чекпоинта из {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    start_epoch = checkpoint['epoch'] + 1
    global_step = checkpoint.get('global_step', 0)
    train_loss = checkpoint.get('train_loss', float('inf'))
    test_loss = checkpoint.get('test_loss', float('inf'))
    
    print(f"Возобновление с эпохи {start_epoch}, global_step={global_step}")
    print(f"Предыдущий train_loss: {train_loss:.4f}, test_loss: {test_loss:.4f}")
    
    return {
        'start_epoch': start_epoch,
        'global_step': global_step,
        'best_loss': test_loss
    }

def main():
    torch.set_float32_matmul_precision('high')

    CONFIG = {
        'train_file': 'data/train.txt',
        'test_file': 'data/test.txt',
        'tokenizer_model': 'checkpoints/chembl_sp_bpe.model',
        'output_dir': 'checkpoints/dit-mdlm',
        'log_dir': 'logs/dit-mdlm',
        'index_file_train': 'data/train_index.npy',
        'index_file_test': 'data/test_index.npy',
        
        'hidden_size': 768,
        'mlp_ratio': 2,
        'vocab_size': 512,
        'num_layers': 12,
        'num_heads': 16,
        'max_length': 256,
        
        'batch_size': 640,
        'grad_accum_steps': 1,
        'learning_rate': 3e-4,
        'weight_decay': 0.01,
        'warmup_steps': 1000,
        'num_epochs': 5,
        'num_workers': 4,
        
        'schedule_type': 'log_linear',
        
        'seed': 42,
        'device': 'cuda:7' if torch.cuda.is_available() else 'cpu',
        'save_every_n_epochs': 1,
        'save_every_n_batches': 200000,  # <--- Новый параметр
        'eval_max_batches': 10000,
        
        'resume_from': None,  # <--- Путь к чекпоинту для возобновления (или None)
        # Пример: 'resume_from': 'checkpoints/dit-mdlm/checkpoint_step_10000.pt'
    }
    
    random.seed(CONFIG['seed'])
    torch.manual_seed(CONFIG['seed'])
    np.random.seed(CONFIG['seed'])
    
    device = torch.device(CONFIG['device'])
    print(f"Используемое устройство: {device}")
    
    # Инициализация TensorBoard Writer
    writer = SummaryWriter(log_dir=CONFIG['log_dir'])
    print(f"Логи TensorBoard будут сохранены в: {CONFIG['log_dir']}")
    
    print("\n=== Загрузка токенайзера ===")
    tokenizer = SentencePieceTokenizer(CONFIG['tokenizer_model'])
    print(f"Размер словаря: {tokenizer.vocab_size}")
    print(f"PAD ID: {tokenizer.pad_id}, UNK ID: {tokenizer.unk_id}, MASK ID: {tokenizer.mask_id}")
    
    print("\n=== Создание датасетов ===")
    train_dataset = IndexedSMILESDataset(
        file_path=CONFIG['train_file'],
        tokenizer=tokenizer,
        max_length=CONFIG['max_length'],
        index_file=CONFIG['index_file_train']
    )
    
    test_dataset = IndexedSMILESDataset(
        file_path=CONFIG['test_file'],
        tokenizer=tokenizer,
        max_length=CONFIG['max_length'],
        index_file=CONFIG['index_file_test']
    )
    
    print("\n=== Настройка расписания ===")
    if CONFIG['schedule_type'] == 'log_linear':
        schedule = LogLinearSchedule()
    else:
        raise ValueError(f"Unknown schedule: {CONFIG['schedule_type']}")
    
    print("\n=== Создание DataLoader ===")
    collator = DiffusionDataCollator(tokenizer, schedule)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers'],
        pin_memory=True,
        collate_fn=collator,
        drop_last=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
        pin_memory=True,
        collate_fn=collator,
        drop_last=False,
    )
    
    print(f"Train batches per epoch: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    print("\n=== Создание модели ===")
    model = DiT(
        hidden_size=CONFIG['hidden_size'],
        mlp_ratio=CONFIG['mlp_ratio'],
        vocab_size=CONFIG['vocab_size'],
        num_layers=CONFIG['num_layers'],
        num_heads=CONFIG['num_heads'],
    )
    model.to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Количество параметров: {n_params:,}")
    
    # Логирование гиперпараметров в TensorBoard
    writer.add_hparams({
        'lr': CONFIG['learning_rate'],
        'batch_size': CONFIG['batch_size'],
        'hidden_size': CONFIG['hidden_size'],
        'num_layers': CONFIG['num_layers'],
        'num_heads': CONFIG['num_heads'],
        'vocab_size': CONFIG['vocab_size'],
        'max_length': CONFIG['max_length'],
        'weight_decay': CONFIG['weight_decay'],
    }, {})
    
    print("\n=== Настройка оптимизатора ===")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )
    
    def lr_lambda(step):
        if step < CONFIG['warmup_steps']:
            return step / CONFIG['warmup_steps']
        return 1.0
    
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    
    # Проверка наличия чекпоинта для возобновления
    start_epoch = 1
    global_step = 0
    best_loss = float('inf')
    
    if CONFIG.get('resume_from') and os.path.exists(CONFIG['resume_from']):
        resume_info = load_checkpoint(
            CONFIG['resume_from'], 
            model, 
            optimizer, 
            lr_scheduler, 
            device
        )
        start_epoch = resume_info['start_epoch']
        global_step = resume_info['global_step']
        best_loss = resume_info['best_loss']

    model = torch.compile(model) 
    
    print("\n=== Начало обучения ===")
    
    for epoch in range(start_epoch, CONFIG['num_epochs'] + 1):
        print(f"\n{'='*60}")
        print(f"EPOCH {epoch}/{CONFIG['num_epochs']}")
        print(f"{'='*60}")
        
        # Training
        train_loss, global_step = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            schedule=schedule,
            mask_id=tokenizer.mask_id,
            device=device,
            lr_scheduler=lr_scheduler,
            grad_accum_steps=CONFIG['grad_accum_steps'],
            writer=writer,
            global_step=global_step,
            output_dir=CONFIG['output_dir'],  # <--- Передан output_dir
            save_every_n_batches=CONFIG['save_every_n_batches'],  # <--- Передан параметр
            epoch=epoch  # <--- Передан epoch
        )
        
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"\nTrain Loss: {train_loss:.4f}, LR: {current_lr:.6f}")
        
        # Логирование среднего train loss за эпоху
        writer.add_scalar('Loss/train_epoch', train_loss, epoch)
        
        # Evaluation
        print("\nОценка на тестовом наборе...")
        test_loss = evaluate(
            model=model,
            dataloader=test_loader,
            schedule=schedule,
            mask_id=tokenizer.mask_id,
            device=device,
            max_batches=CONFIG['eval_max_batches'],
            writer=writer,
            epoch=epoch
        )
        
        print(f"Test Loss: {test_loss:.4f}")
        
        if epoch % CONFIG['save_every_n_epochs'] == 0:
            checkpoint_path = os.path.join(
                CONFIG['output_dir'], 
                f'checkpoint_epoch_{epoch}.pt'
            )
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': lr_scheduler.state_dict(),
                'train_loss': train_loss,
                'test_loss': test_loss,
                'config': CONFIG,
                'global_step': global_step,
            }, checkpoint_path)
            
            print(f"Чекпоинт сохранен: {checkpoint_path}")
            
            if test_loss < best_loss:
                best_loss = test_loss
                best_model_path = os.path.join(
                    CONFIG['output_dir'], 
                    'best_model.pt'
                )
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'test_loss': test_loss,
                    'config': CONFIG,
                    'global_step': global_step,
                }, best_model_path)
                print(f"Лучшая модель сохранена: {best_model_path} (loss: {best_loss:.4f})")
        
        gc.collect()
        torch.cuda.empty_cache()
    
    writer.close()
    
    print("\n" + "="*60)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print(f"Лучший test loss: {best_loss:.4f}")
    print("="*60)


if __name__ == '__main__':
    main()
