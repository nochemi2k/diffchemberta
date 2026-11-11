# Conditional generation, infilling and predictor guidance (paper experiments)

Run everything from the repository root. Paths below follow the notebooks (`checkpoints/...`, `data/train.txt`); adapt as needed.
Decoding settings (`--steps/--temperature/--top-k`, `--decoding`) must be the Optuna-selected values of each model.
Everything was tested on tiny CPU models (`pytest tests/`); the real runs need a GPU.

| step | script | what | rough cost |
|---|---|---|---|
| 0 | `prepare_properties.py` | logP / QED of the first N pre-training molecules, scaler, GPT-2 bins | 4M molecules ~10 min on 16 cores |
| 1a | `finetune_dit_cfg.py` | DiT-MDLM -> property-conditional DiT with condition dropout | 30k steps, batch 256 |
| 1b | `finetune_gpt2_cond.py` | GPT-2 with property-bin prefix tokens (same data / steps) | same |
| 2 | `eval_cfg.py` (dit, gpt2) | controllability vs guidance scale, validity / uniqueness / novelty / diversity | 1000 molecules x 5 targets x 5 scales x 3 conditions |
| 3 | `eval_infill.py` | scaffold-constrained generation, no training | 300 scaffolds x 20 samples x layouts |
| 4a | `finetune_predictor.py` | noise-aware property predictor on the same backbone (500 / 2000 / 10000 labels) | minutes |
| 4b | `eval_guidance.py` | predictor-guided sampling of the unmodified pre-trained DiT | like step 2 |

```bash
# 0
python conditional/prepare_properties.py --train data/train.txt --test data/test.txt --n 4000000 --props logp qed --out-dir conditional/work
# 1
python conditional/finetune_dit_cfg.py  --checkpoint checkpoints/dit-mdlm/checkpoint_step_1000000.pt --model-config model_config.json \
    --tokenizer checkpoints/chembl_sp_bpe.model --data-dir conditional/work --out-dir checkpoints/dit-mdlm-cond --steps 30000 --batch-size 256
python conditional/finetune_gpt2_cond.py --checkpoint checkpoints/gpt2/checkpoint-1000000 --tokenizer-eos checkpoints/chembl_sp_bpe_with_eos.model \
    --data-dir conditional/work --out-dir checkpoints/gpt2-cond --steps 30000 --batch-size 256
# 2
python conditional/eval_cfg.py --model-kind dit  --checkpoint checkpoints/dit-mdlm-cond/checkpoint_step_30000.pt --model-config model_config.json \
    --tokenizer checkpoints/chembl_sp_bpe.model --data-dir conditional/work --out-dir results/cfg_dit  --steps 50 --temperature 0.8 --top-k 50
python conditional/eval_cfg.py --model-kind gpt2 --checkpoint checkpoints/gpt2-cond/checkpoint-30000 --tokenizer-eos checkpoints/chembl_sp_bpe_with_eos.model \
    --data-dir conditional/work --out-dir results/cfg_gpt2 --temperature 0.8 --top-k 50
# 3
python conditional/eval_infill.py --model-config model_config.json --tokenizer checkpoints/chembl_sp_bpe.model --tokenizer-eos checkpoints/chembl_sp_bpe_with_eos.model \
    --source conditional/work/holdout_smiles.txt --out-dir results/infill \
    --models dit-mdlm=dit:checkpoints/dit-mdlm/checkpoint_step_1000000.pt roberta-mdlm=roberta-mdlm:checkpoints/roberta-mdlm/checkpoint_step_1000000.pt \
             roberta-mlm-50=roberta-hf:checkpoints/roberta-mlm-50/checkpoint-1000000 gpt2=gpt2:checkpoints/gpt2/checkpoint-1000000
# 4 (repeat with --n-labelled 500 / 2000 / 10000)
python conditional/finetune_predictor.py --checkpoint checkpoints/dit-mdlm/checkpoint_step_1000000.pt --model-config model_config.json \
    --tokenizer checkpoints/chembl_sp_bpe.model --data-dir conditional/work --property qed --n-labelled 2000 --out-dir checkpoints/predictor-qed-2000
python conditional/eval_guidance.py --checkpoint checkpoints/dit-mdlm/checkpoint_step_1000000.pt --predictor checkpoints/predictor-qed-2000/predictor.pt \
    --model-config model_config.json --tokenizer checkpoints/chembl_sp_bpe.model --data-dir conditional/work --out-dir results/guidance_qed_2000
```

Then copy `results/cfg_dit`, `results/cfg_gpt2`, `results/infill`, `results/guidance_qed_*` (and `checkpoints/predictor-qed-*/val.json` next to the matching
`guidance_*` folder) to `diffchemberta_manuscript/data/conditional/` and run `python diffchemberta_manuscript/tools/build_conditional.py`.

## Design notes / known approximations
* Conditioning enters through adaLN (timestep embedding + property embeddings); zero-initialised, so fine-tuning starts from the pre-trained DiT.
* Classifier-free guidance combines logits: `(1+w) l_cond - w l_null` (identical for DiT and GPT-2).
* Predictor guidance is a first-order Taylor estimate (exact for predictors that are linear in the embeddings, tested); `--sigma` and `w` jointly set the strength.
  The predictor is fine-tuned from the same pre-trained checkpoint as the generator; it is a separate network, not shared weights.
* Infilling: fixed tokens are never changed; GPT-2 can only continue a prefix and is run in the 'prefix' layout with free length.
* The GPT-2 baseline resolves a property only to its quantile bin (default 40 bins).
* `LogLinearSchedule.grad` in `diffchemberta/diff_schedule.py` modifies its argument in place; `cond_train.py` passes copies.

## Run order after the evaluation fixes (whitespace-SMILES invalid, fragment tokenisation, `decorated` metric) -- nothing has to be re-trained
The two fine-tunings (steps 1a, 1b) are valid and stay. Everything below is evaluation only. Use for every model its Optuna-selected
`--steps/--temperature/--top-k` (`--decoding` in eval_infill.py); the same scale grid for DiT and GPT-2 so that the tables are comparable.

```bash
SCALES="0 0.25 0.5 0.75 1 1.5 2 3"
python conditional/eval_cfg.py --model-kind dit  ... --out-dir results/cfg_dit  --scales $SCALES --steps S --temperature T --top-k K
python conditional/eval_cfg.py --model-kind gpt2 ... --out-dir results/cfg_gpt2 --scales $SCALES --temperature T --top-k K
python conditional/eval_infill.py ... --out-dir results/infill --decoding dit-mdlm=S,T,K roberta-mdlm=S,T,K roberta-mlm-50=S,T,K gpt2=0,T,K
# then step 4 (pilot first: --scales 0 1 3 10 30 100 --n-per-cell 200 --quantiles 0.5 0.9)
```
`recompute_metrics.py` re-scores an existing results folder from its samples.json (no GPU); a fresh `eval_cfg.py` run makes it unnecessary.
