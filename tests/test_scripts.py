"""Runs every conditional/*.py script end-to-end on tiny CPU artifacts (random tiny models, ~8k benchmark SMILES): pytest -x tests/test_scripts.py"""
import json
import os
import subprocess
import sys

import pandas as pd
import pytest
import sentencepiece as spm
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from diffchemberta.dit import DiT  # noqa: E402

DATA = os.path.join(ROOT, 'benchmark', 'datasets')


def run(script, *args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'conditional', script), *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, f'{script} failed:\n{r.stdout[-1500:]}\n{r.stderr[-3000:]}'
    return r.stdout


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp('scripts')
    df = pd.concat([pd.read_csv(os.path.join(DATA, f'{n}_full.csv')) for n in ['bbbp', 'bace', 'esol', 'lipo', 'freesolv', 'qm7']])
    S = list(dict.fromkeys([x for x in df.smiles if isinstance(x, str) and len(x) < 70]))
    (d / 'train.txt').write_text('\n'.join(S[:6000]))
    (d / 'test.txt').write_text('\n'.join(S[6000:]))
    for name, bos, eos in [('plain', -1, -1), ('eos', 2, 3)]:
        spm.SentencePieceTrainer.train(input=str(d / 'train.txt'), model_prefix=str(d / name), vocab_size=300, model_type='bpe', pad_id=0, unk_id=1,
                                       bos_id=bos, eos_id=eos, pad_piece='[PAD]', unk_piece='[UNK]', user_defined_symbols=['[MASK]'], minloglevel=2)
    dit = dict(vocab_size=300, hidden_size=64, num_layers=2, num_heads=4, mlp_ratio=2, max_length=300)
    rob = dict(vocab_size=300, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, max_position_embeddings=258,
               type_vocab_size=1, pad_token_id=0, mask_token_id=2, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
    (d / 'model_config.json').write_text(json.dumps({'dit': {k: v for k, v in dit.items()}, 'roberta': rob}))
    torch.save({'model_state_dict': {'_orig_mod.' + k: v for k, v in DiT(**dit).state_dict().items()}}, d / 'dit.pt')
    from transformers import GPT2Config, GPT2LMHeadModel, RobertaConfig, RobertaForMaskedLM
    torch.save({'model_state_dict': {'_orig_mod.' + k: v for k, v in RobertaForMaskedLM(RobertaConfig(**rob)).state_dict().items()}}, d / 'rob.pt')
    GPT2LMHeadModel(GPT2Config(vocab_size=300, n_positions=300, n_embd=64, n_layer=2, n_head=4)).save_pretrained(d / 'gpt2')
    return d


def test_pipeline(env):
    d = env
    work = d / 'work'
    out = run('prepare_properties.py', '--train', d / 'train.txt', '--test', d / 'test.txt', '--n', 6000, '--props', 'logp', 'qed', '--n-bins', 8, '--n-jobs', 2, '--out-dir', work)
    assert (work / 'props.npy').exists() and (work / 'bins.json').exists()

    common = ['--model-config', d / 'model_config.json', '--tokenizer', d / 'plain.model', '--data-dir', work, '--device', 'cpu']
    run('finetune_dit_cfg.py', '--checkpoint', d / 'dit.pt', '--out-dir', d / 'dit_cond', '--steps', 12, '--batch-size', 16, '--save-every', 12, '--workers', 0,
        '--warmup', 3, *common)
    run('finetune_gpt2_cond.py', '--checkpoint', d / 'gpt2', '--tokenizer-eos', d / 'eos.model', '--data-dir', work, '--out-dir', d / 'gpt2_cond', '--steps', 6,
        '--batch-size', 8, '--save-every', 6, '--workers', 0, '--device', 'cpu')

    for scale_args in (['--conditions', 'logp', 'logp,qed', '--quantiles', 0.2, 0.8, '--joint-quantiles', 0.2, 0.8, '--scales', 0, 2, '--n-per-cell', 12, '--batch-size', 6]):
        pass
    cells = ['--conditions', 'logp', 'logp,qed', '--quantiles', 0.2, 0.8, '--joint-quantiles', 0.2, 0.8, '--scales', 0, 2, '--n-per-cell', 12, '--batch-size', 6,
             '--novelty-ref', 200, '--steps', 4, '--temperature', 0.8, '--top-k', 20]
    run('eval_cfg.py', '--model-kind', 'dit', '--checkpoint', d / 'dit_cond' / 'checkpoint_step_12.pt', '--out-dir', d / 'cfg_dit', *cells, *common)
    s = pd.read_csv(d / 'cfg_dit' / 'summary.csv')
    assert {'logp_mae', 'logp_pearson', 'validity'} <= set(s.columns) and len(s) == 4
    run('eval_cfg.py', '--model-kind', 'gpt2', '--checkpoint', d / 'gpt2_cond' / 'checkpoint-6', '--tokenizer-eos', d / 'eos.model', '--out-dir', d / 'cfg_gpt2', *cells, *common)
    assert (d / 'cfg_gpt2' / 'cells.csv').exists()

    run('eval_infill.py', '--models', f'dit-mdlm=dit:{d / "dit.pt"}', f'roberta-mdlm=roberta-mdlm:{d / "rob.pt"}', f'gpt2=gpt2:{d / "gpt2"}',
        '--model-config', d / 'model_config.json', '--tokenizer', d / 'plain.model', '--tokenizer-eos', d / 'eos.model', '--source', d / 'test.txt',
        '--out-dir', d / 'infill', '--n-scaffolds', 4, '--n-per-scaffold', 4, '--steps', 4, '--layouts', 'prefix', 'middle', '--device', 'cpu', '--decoding', 'gpt2=0,0.8,20')
    s = pd.read_csv(d / 'infill' / 'summary.csv')
    assert set(s.model) == {'dit-mdlm', 'roberta-mdlm', 'gpt2'} and (s.retained >= 0).all()

    run('finetune_predictor.py', '--checkpoint', d / 'dit.pt', '--property', 'qed', '--n-labelled', 200, '--n-val', 100, '--steps', 10, '--batch-size', 32,
        '--out-dir', d / 'pred', *common)
    run('eval_guidance.py', '--checkpoint', d / 'dit.pt', '--predictor', d / 'pred' / 'predictor.pt', '--out-dir', d / 'guid', '--quantiles', 0.2, 0.8, '--scales', 0, 10,
        '--n-per-cell', 8, '--batch-size', 4, '--novelty-ref', 100, '--steps', 4, *common)
    s = pd.read_csv(d / 'guid' / 'summary.csv')
    assert len(s) == 2 and 'qed_mae' in s.columns
