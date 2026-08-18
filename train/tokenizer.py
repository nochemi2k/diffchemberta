import gc
import sentencepiece as spm
import os

input_file = "data/train.txt"
model_prefix = "checkpoints/chembl_sp_bpe"
model_dir = os.path.dirname(model_prefix)

os.makedirs(model_dir, exist_ok=True)


vocab_size = 512
character_coverage = 1.0 
min_frequency = 2
num_threads = 2  
batch_size = 10000  

print(f"Начинаю обучение SentencePiece BPE токенайзера...")
print(f"Входной файл: {input_file}")
print(f"Размер словаря: {vocab_size}")
print(f"Используем потоков: {num_threads}")


spm.SentencePieceTrainer.train(
    input=input_file,
    model_prefix=model_prefix,
    vocab_size=vocab_size,
    character_coverage=character_coverage,
    model_type='bpe',
    num_threads=num_threads,
    pad_id='0',
    unk_id='1',
    bos_id='-1',  
    eos_id='-1', 
    pad_piece='[PAD]',
    unk_piece='[UNK]',
    user_defined_symbols=['[MASK]'],  # Дополнительные специальные токены
    input_sentence_size=10000000,    # 10 млн строк
    shuffle_input_sentence=True,
    byte_fallback=False, 
)

print('SentencePiece модель обучена')

gc.collect()
print("Память очищена после обучения")

print("\nТестируем SentencePiece токенайзер:")


sp = spm.SentencePieceProcessor()
sp.load(f"{model_prefix}.model")

test_smiles = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"]

for smiles in test_smiles:

    ids = sp.encode_as_ids(smiles)
    pieces = sp.encode_as_pieces(smiles)
    
    decoded = sp.decode_ids(ids)
    
    print(f"  SMILES: {smiles}")
    print(f"    IDs: {ids}")
    print(f"    Pieces: {pieces}")
    print(f"    Decoded: {decoded}")
    print()

print(f"\nИнформация о модели:")
print(f"  Размер словаря: {sp.get_piece_size()}")
print(f"  Модель сохранена: {model_prefix}.model")
print(f"  Vocabulary сохранен: {model_prefix}.vocab")

print(f"\nПервые 20 токенов из словаря:")
for i in range(min(20, sp.get_piece_size())):
    piece = sp.id_to_piece(i)
    score = sp.get_score(i) if hasattr(sp, 'get_score') else 'N/A'
    print(f"  {i:3d}: '{piece}' (score: {score})")
