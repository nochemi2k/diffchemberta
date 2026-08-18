import pandas as pd
from rdkit import Chem
from pathlib import Path
from tqdm import tqdm
import multiprocessing as mp
import random

print("Загрузка ChEMBL...")
df = pd.read_csv('data/ChEMBL.csv', sep=';')
chembl_smiles = set(df[~df['Smiles'].isna()]['Smiles'].unique())
print(f"ChEMBL SMILES: {len(chembl_smiles)}")

print("Загрузка ZINC...")
dir_path = Path('data/ZINC')
smiles = set()

for item in tqdm(dir_path.iterdir(), desc="Чтение ZINC файлов"):
    with open(item, 'r') as f:
        for line in f:
            smiles.add(line.split(' ')[0])

if 'smiles' in smiles:
    smiles.remove('smiles')
    
print(f"ZINC SMILES: {len(smiles)}")

final_smiles = smiles | chembl_smiles
print(f"Всего уникальных SMILES: {len(final_smiles)}")

del df, chembl_smiles, smiles

def is_valid_smiles(smiles):
    """Проверка одного SMILES"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol is not None
    except:
        return False

def validate_batch(args):
    """Валидация батча SMILES"""
    batch, batch_idx = args
    valid = []
    
    for s in batch:
        if is_valid_smiles(s):
            valid.append(s)
    
    return valid

def validate_smiles_parallel(smiles_set, n_workers=2):
    print(f"Используем {n_workers} процессов для валидации...")
    

    smiles_list = list(smiles_set)

    batch_size = max(len(smiles_list) // (n_workers * 20), 50000)
    
    batches = []
    for i in range(0, len(smiles_list), batch_size):
        batch = smiles_list[i:i+batch_size]
        batches.append((batch, i // batch_size))
    
    print(f"Разбито на {len(batches)} батчей по ~{batch_size} SMILES")
    
    # Параллельная обработка (только 2 процесса)
    valid_smiles = []
    
    with mp.Pool(n_workers) as pool:
        for batch_valid in tqdm(
            pool.imap_unordered(validate_batch, batches),
            total=len(batches),
            desc="Валидация SMILES"
        ):
            valid_smiles.extend(batch_valid)
    
    print(f"Валидных SMILES: {len(valid_smiles)} из {len(smiles_list)}")
    return set(valid_smiles)

print("\nНачинаем валидацию...")
valid_smiles = validate_smiles_parallel(final_smiles, n_workers=2)
print(f"После валидации осталось: {len(valid_smiles)} SMILES")


del final_smiles

print("\nРазделение на train/test...")
random.seed(42)
test_ratio = 0.1

smiles_list = list(valid_smiles)
random.shuffle(smiles_list)

split_idx = int(len(smiles_list) * (1 - test_ratio))

train_set = smiles_list[:split_idx]
test_set = smiles_list[split_idx:]

print(f"Train: {len(train_set)} SMILES")
print(f"Test: {len(test_set)} SMILES")


del valid_smiles

print("\nСохранение в файлы...")

with open('data/train.txt', 'w') as f:
    for smiles in tqdm(train_set, desc="Сохранение train"):
        f.write(smiles + '\n')

with open('data/test.txt', 'w') as f:
    for smiles in tqdm(test_set, desc="Сохранение test"):
        f.write(smiles + '\n')

print(f"Train сохранен в: data/train.txt ({len(train_set)} строк)")
print(f"Test сохранен в: data/test.txt ({len(test_set)} строк)")