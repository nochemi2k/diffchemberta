# Rethinking Pretraining Objectives for Chemical Foundation Models

**Which language-modelling objective should a chemical foundation model use: masked LM, masked diffusion or autoregression?**

Code, configurations and aggregated results for *Rethinking Pretraining Objectives for Chemical Foundation Models*
(I. Bespalov, M. Shandybo, I. Zlobin, N. Rekut, A. Beznosikov; BRAIn Lab, Moscow Independent Research Institute of AI, Kurnakov Institute, Innopolis University).
We pre-train five transformers of equal size on the same 3.8 × 10⁸ SMILES strings with a shared tokeniser,
optimiser and step budget, change **only the pre-training objective**, and compare them as feature extractors (frozen probing, fine-tuning) and as unconditional generators
(sampling-temperature sweep, sampling cost).

| Model | Backbone | Pre-training objective | Parameters |
|---|---|---|---|
| `RoBERTa-MLM-15` | RoBERTa encoder, 12 layers | masked LM, fixed 15 % masking | 57.9 M |
| `RoBERTa-MLM-50` | RoBERTa encoder, 12 layers | masked LM, fixed 50 % masking (mean masking rate of MDLM) | 57.9 M |
| `RoBERTa-MDLM` | RoBERTa encoder, 12 layers | masked diffusion (MDLM), masking ratio ~ U(0,1) | 57.9 M |
| `DiT-MDLM` | Diffusion Transformer (adaLN-Zero, time-conditioned) | masked diffusion (MDLM) | 102.0 M |
| `GPT-2` | causal decoder, 12 layers | next-token prediction | ≈ 57 M |

## Main results

Per-task values and R² / RMSE / MAE of probing and fine-tuning are in `metrics/`; generation numbers come from `generation_compare/compare_results.csv` (20,000 molecules per model and setting, MOSES metrics against 100,000 held-out in-domain molecules).

**Representations** (13 MoleculeNet tasks; XGBoost probe on frozen mean-pooled embeddings; fine-tuning with the same splits):

| Model | Frozen ROC-AUC (7 cls.) ↑ | Frozen nRMSE (6 reg.) ↓ | Frozen R² ↑ | Fine-tuned ROC-AUC ↑ | Fine-tuned R² ↑ |
|---|---|---|---|---|---|
| RoBERTa-MLM-15 | 0.799 | 0.836 | 0.273 | 0.805 | 0.408 |
| RoBERTa-MLM-50 | 0.776 | 0.847 | 0.246 | 0.796 | 0.431 |
| RoBERTa-MDLM | 0.787 | 0.835 | 0.269 | 0.781 | 0.420 |
| DiT-MDLM | 0.790 | 0.757 | 0.376 | 0.809 | 0.423 |
| GPT-2 | 0.793 | 0.795 | 0.324 | 0.803 | 0.447 |
| *RDKit descriptors (XGBoost)* | *0.828* | *0.632* | *0.542* | *0.828* | *0.542* |
| *Morgan FP / ECFP4 (XGBoost)* | *0.812* | *0.741* | *0.407* | *0.812* | *0.407* |

nRMSE = RMSE / s.d. of the training targets. Rows in italics are XGBoost on classical features (no learned embedding, no fine-tuning).

**Generation** (MOSES; main setting T = 0.5, 128 reverse steps for masked models; GPT-2 sampled from `[BOS]` with KV cache):

| Model | Validity ↑ | Unique@10k ↑ | FCD/Test ↓ | SNN ↑ | Frag ↑ | Scaf ↑ | s per 1k valid unique ↓ |
|---|---|---|---|---|---|---|---|
| RoBERTa-MLM-15 | 0.212 | 0.9988 | 4.05 | 0.404 | 0.925 | 0.309 | 82.9 |
| RoBERTa-MLM-50 | 0.867 | 1.0000 | 2.84 | 0.506 | 0.986 | 0.663 | 20.2 |
| RoBERTa-MDLM | 0.917 | 0.9999 | 1.95 | 0.519 | 0.990 | 0.674 | 19.1 |
| DiT-MDLM | 0.935 | 1.0000 | 2.28 | 0.525 | 0.988 | 0.667 | 33.5 |
| GPT-2 | 1.000 | 0.9978 | 3.72 | 0.562 | 0.911 | 0.403 | 1.3 |

Best FCD over the temperature sweep (T = 0.1 … 1.4, 11 values): GPT-2 0.075 at T = 1.0 (validity 0.995, Unique@10k 1.000); RoBERTa-MDLM 0.227 (validity 0.709);
DiT-MDLM 0.233 (0.767); RoBERTa-MLM-50 0.646 (0.483); RoBERTa-MLM-15 never exceeds 0.33 validity at low T. At a matched validity of 0.8 the masked MDLM models
reach FCD 0.29–0.32 (MLM-50: 1.88). GPT-2 collapses onto few SMILES below T ≈ 0.5 (uniqueness) and is 15–25× cheaper per valid molecule than the masked models.
Raw per-setting results: `generation_compare/compare_results.csv`, matched-validity table: `generation_compare/matched_validity.csv`.

* **Representations.** The five frozen embeddings span 0.776–0.799 in macro ROC-AUC (XGBoost) and 0.757–0.847 in nRMSE; a Friedman test over the 13 tasks separates the models (χ²(4) = 12.0, p = 0.017; p = 0.38 on the seven
  classification tasks alone). RoBERTa-MDLM is not significantly different from RoBERTa-MLM-15 (paired Wilcoxon p = 0.54).
* **Fine-tuning** gives a narrower spread (macro ROC-AUC 0.781–0.809); RoBERTa-MDLM is the lowest of the five.
* **Classical features.** RDKit descriptors with XGBoost remain the strongest option for property prediction alone; no learned model is better on a majority of tasks.
* **Generation.** The ranking depends on the decoding setting: at the validity-optimised T = 0.5 GPT-2 has the highest validity but a worse FCD than the MDLM
  encoders, whereas across the whole temperature range the autoregressive model attains the best validity–FCD trade-off and by far the lowest sampling cost.
  Scaffold similarity (Scaf) is higher for the masked models. The MDLM loss turns the MLM encoder into a usable generator (validity 0.21 → 0.92 at T = 0.5).
* Additional experiments: decoding sweep (steps, temperature, top-k, sampling time) for RoBERTa-MDLM and the TDC ADMET benchmark group (22 tasks, scaffold test sets).

## Repository layout

```
train/                  pre-training: tokenizer.py, train_mlm.py (RoBERTa MLM-15/50), train_roberta_mdlm.py, train_dit.py (DiT-MDLM), train_gpt2.py
diffchemberta/          model code: dit.py (DiT), diff_schedule.py (MDLM noise schedules), evaluate.py (ModelInterface: embeddings)
data_processing/        prep_data.py: ChEMBL + ZINC -> de-duplicated, RDKit-valid, train/val/test split
benchmark/              MoleculeNet splits (datasets/), frozen probing (probe_test_only.py -> results_test/), classical baselines (run_classical_baselines.py), aggregation
finetune/               fine-tuning results per model and dataset (results_finetuned*/), training curves, aggregate_finetune_results.py
metrics/                aggregated results (CSV): probing, classical baselines, fine-tuning, generation
notebooks/              splits, frozen probing, fine-tuning, generation and MOSES evaluation (see the table below)
decoding_sweep/         steps / temperature / top-k sweep for RoBERTa-MDLM with timing (generate_sweep.py, eval_sweep.py)
generation_compare/     decoding landscape of all five models (11 temperatures, 128 reverse steps), GPT-2 sampled from `[BOS]` with KV cache, sampling cost, matched-validity analysis
overlap_audit/          overlap of generated / reference / MoleculeNet molecules with the pre-training corpus (novelty against the full corpus)
tdc_admet/              TDC ADMET group: embeddings, probes, fine-tuning (README inside)
checkpoints/            tokenisers (*.model) and selected decoding settings (*_best_params.json); weights are not in git
model_config.json       architecture of the RoBERTa and DiT models;  req.txt  pinned environment
```

### Notebooks

| Notebook | Purpose |
|---|---|
| `split_molnet.ipynb` | MoleculeNet splits: random 80/10/10 (seed 42) and scaffold splits |
| `finetune_out.ipynb`, `finetune_mlm50_out.ipynb`, `finetune_mlm15_qm9_out.ipynb`, `finetune_gpt_out.ipynb`, `finetune_metrics.ipynb` | end-to-end fine-tuning and its aggregation |
| `generation.ipynb` | MDLM sampler (RoBERTa and DiT), generation of SMILES |
| `generation_params_opt.ipynb` | Optuna search of (steps, temperature, top-k) for every model (TPE sampler, seed 42, 50 trials × 4,992 samples, objective = validity) and the generation of the 200,000 samples per model (batches of 100, seeds 42 + batch index; GPT-2 with Hugging Face `generate`) |
| `generation_benchmarking.ipynb`, `eval_models.ipynb` | MOSES metrics (five random 50,000-molecule subsets of 200,000 samples per model) |
| `*_100k_samples_t_0_8.json`, `train_lens_hist.json` | preliminary samples at T = 0.8 (preliminary); histogram of training lengths used by the sampler (the sequence length of a sample is drawn from it) |

## Environment

```bash
python -m venv .venv && source .venv/bin/activate          # Python >= 3.11
pip install -r req.txt                                      # torch 2.11.0, transformers 4.57.6, rdkit, xgboost 3.4.1, scikit-learn 1.9.0, ...
pip install PyTDC                                           # only for tdc_admet/
```

* **MOSES** (`molsets`) pins old dependencies; run `generation_benchmarking.ipynb` and `decoding_sweep/eval_sweep.py` in a separate environment with `molsets`
  (we used Python 3.9).
* The classical baselines (`benchmark/run_classical_baselines.py`) were run with RDKit 2026.09.1 and scikit-learn 1.9.1; `benchmark/probe_test_only.py` and the baselines also work with scikit-learn < 1.4.
* Pre-training and fine-tuning need a GPU; the decoding-landscape timings are from one NVIDIA RTX 6000 Ada; the steps / top-k sweep timings are from an A100.

## Using the models

Weights are not stored in git (≈ 0.7–1.1 GB per model). RoBERTa-MDLM, RoBERTa-MLM-15/50 and GPT-2 are published on Hugging Face under CC-BY-4.0; DiT-MDLM is published on Zenodo (see links below). The scripts of this repository expect the following layout:

```
checkpoints/roberta-mlm-15/checkpoint-1000000/      Hugging Face format
checkpoints/roberta-mlm-50/checkpoint-1000000/      Hugging Face format
checkpoints/roberta-mdlm/checkpoint_step_1000000.pt  state dict (key: model_state_dict)
checkpoints/dit-mdlm/checkpoint_step_1000000.pt      state dict (key: model_state_dict)
checkpoints/gpt2/checkpoint-1000000/                Hugging Face format
checkpoints/chembl_sp_bpe.model                      SentencePiece BPE, 512 tokens (GPT-2: chembl_sp_bpe_with_eos.model)
```

### Loading all models
| Model | Source | Repo / checkpoint |
|---|---|---|
| `RoBERTa-MDLM` | Hugging Face | [`IvanBespalov/diffchemberta-roberta-mdlm`](https://huggingface.co/IvanBespalov/diffchemberta-roberta-mdlm) |
| `RoBERTa-MLM-15` | Hugging Face | `IvanBespalov/pretrain-roberta-mlm-15` |
| `RoBERTa-MLM-50` | Hugging Face | `IvanBespalov/pretrain-roberta-mlm-50` |
| `GPT-2` | Hugging Face | `IvanBespalov/pretrain-gpt2` |
| `DiT-MDLM` | Zenodo | <https://zenodo.org/records/25388906> |
RoBERTa and GPT-2 use standard `transformers` classes. The tokenizer is a custom SentencePiece wrapper, so pass `trust_remote_code=True`:
```python
from transformers import AutoModelForMaskedLM, AutoModelForCausalLM, AutoTokenizer
# RoBERTa-MDLM (also works for RoBERTa-MLM-15/50 with their repo names)
model = AutoModelForMaskedLM.from_pretrained("IvanBespalov/diffchemberta-roberta-mdlm")
tokenizer = AutoTokenizer.from_pretrained(
    "IvanBespalov/diffchemberta-roberta-mdlm",
    trust_remote_code=True,
)
# GPT-2 (trained with [BOS]/[EOS])
gpt2 = AutoModelForCausalLM.from_pretrained("IvanBespalov/pretrain-gpt2")
gpt2_tokenizer = AutoTokenizer.from_pretrained(
    "IvanBespalov/pretrain-gpt2",
    trust_remote_code=True,
)
```
DiT-MDLM is a plain PyTorch module. Download the checkpoint from Zenodo, then load it directly:
```python
import json
import torch
from diffchemberta.dit import DiT
# Architecture is stored in model_config.json (or use the DiT defaults).
cfg = json.load(open("model_config.json")).get("dit", {})
checkpoint = torch.load("checkpoints/dit-mdlm/checkpoint_step_1000000.pt", map_location="cpu")
model = DiT(**cfg)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```
DiT-MDLM uses the same SentencePiece tokenizer as the RoBERTa models (`chembl_sp_bpe.model`, no `[BOS]`/`[EOS]`); load it from `IvanBespalov/diffchemberta-roberta-mdlm` or use the local `.model` file.
### Unconditional generation
The `diffchemberta.generate.generate_samples` helper works with any of the above model + tokenizer pairs (for DiT, pass `uses_time=True`):
```python
from diffchemberta.generate import generate_samples
samples = generate_samples(
    model=model,
    tokenizer=tokenizer,
    batch_size=1000,
    n_samples=10000,
    num_steps=50,
    temperature=0.8,
    top_k=50,
    seed=42,
    device="cuda",
)
```
See also `notebooks/generation.ipynb` and `decoding_sweep/generate_sweep.py` for the original sampling implementations and timing code.

Mean-pooled embeddings of the last layer (DiT-MDLM evaluated at t = 0):

```python
import json
from diffchemberta.evaluate import ModelInterface

cfg = json.load(open('model_config.json'))
model = ModelInterface('checkpoints/roberta-mdlm/checkpoint_step_1000000.pt', 'roberta-mdlm',
                       'checkpoints/chembl_sp_bpe.model', cfg, device='cuda')
emb = model(['CCO', 'CC(=O)Oc1ccccc1C(=O)O'])      # numpy array (2, 768)
```

`tdc_admet/encoders.py` wraps all five models (including GPT-2) behind one interface. Sampling with the reverse (unmasking) process is implemented in
`notebooks/generation.ipynb` and, as a script with timing, in `decoding_sweep/generate_sweep.py`; the selected decoding settings of every model are in
`checkpoints/*_best_params.json` (steps / temperature / top-k).

## Reproducing the results

Run all scripts from the repository root.

| Step | Script | Output |
|---|---|---|
| 1. Corpus | `data_processing/prep_data.py` (needs `data/ChEMBL.csv`, `data/ZINC/`) | `data/{train,val,test,test+val}.txt` (90 / 5 / 5 %, seed 42) |
| 2. Tokeniser | `train/tokenizer.py` | `checkpoints/chembl_sp_bpe.model` (BPE, 512 tokens, 10 M training sentences, coverage 1.0) |
| 3. Pre-training | `train/train_mlm.py` (`mask_probability` = 0.15 / 0.50), `train/train_roberta_mdlm.py`, `train/train_dit.py`, `train/train_gpt2.py` | `checkpoints/...` (step 10⁶ is used) |
| 4. MoleculeNet splits | `notebooks/split_molnet.ipynb` | `benchmark/datasets/` |
| 5. Frozen probing | `benchmark/probe_test_only.py` → `benchmark/aggregate_probe_results.py` | `benchmark/results_test/`, `metrics/best_*.csv`, `metrics/probe_test_metrics.csv` |
| 6. Fine-tuning | `notebooks/finetune_*_out.ipynb` → `finetune/aggregate_finetune_results.py` | `finetune/results_finetuned*/`, `metrics/{classification,regression}_*_test.csv` |
| 7. Classical baselines | `benchmark/run_classical_baselines.py` | `metrics/*_classical.csv`, `metrics/classical_per_target.csv`, `metrics/finetune_comparable_classical_xgboost.csv` |
| 8. Generation, validity-optimised setting | `notebooks/generation_params_opt.ipynb` (Optuna settings), `generation.ipynb` (sampler), `generation_benchmarking.ipynb` (MOSES) | `checkpoints/*_best_params.json`, `metrics/all_generative_metrics_vs_test.csv` |
| 9. Decoding landscape (main generation comparison) | `generation_compare/generate_compare.py` → `eval_compare.py` → `analyze_compare.py` | `compare_results.csv`, `matched_validity.csv`, `figS_compare.png` |
| 9a. Steps / temperature / top-k sweep (RoBERTa-MDLM) | `decoding_sweep/generate_sweep.py` → `eval_sweep.py` | `decoding_sweep/runs/` |
| 9b. Overlap audit | `overlap_audit/overlap_audit.py` | novelty against the full corpus, MoleculeNet / MOSES overlap |
| 10. TDC ADMET | see `tdc_admet/README.md` | `tdc_admet/results/` |

### Protocol in one place

* **Splits.** Pre-training corpus: random split by molecule, 90 / 5 / 5 %. MoleculeNet: random 80 / 10 / 10 % (seed 42), invalid and duplicate SMILES removed.
  Multi-target datasets are treated as independent single-target problems; the score of a dataset is the mean over its targets.
* **Frozen probing.** Mean-pooled last-layer embeddings (GPT-2 after the final layer norm), `StandardScaler`, XGBoost or logistic / ridge regression with library
  defaults; fitted on the training split, scored on the test split (ROC-AUC; R², RMSE and MAE divided by the training-target s.d.; `benchmark/probe_test_only.py`). Classical features use the same pipeline. Validation-split scores are stored alongside in `benchmark/results_test/`. Targets whose test split has a single class (MUV-733, MUV-859) have no ROC-AUC and are skipped, so MUV is the mean over 15 targets.
* **Fine-tuning.** Mean pooling + two-layer MLP head (512 units); AdamW, lr 1e-5 (encoder) / 3e-4 (head), weight decay 1e-3, batch 256, ≤ 50 epochs,
  early stopping (patience 5) on the validation score; test score of the best checkpoint; one seed (42) per target.
* **Generation.** Masked models: iterative reverse unmasking from `[MASK]` sequences of a length drawn from the empirical training-length distribution, uniform time grid, logits of `[MASK]` / `[PAD]` set to −∞, temperature scaling; GPT-2: ancestral sampling from `[BOS]` with KV cache.
  The temperature was selected with Optuna to maximise validity (`checkpoints/*_best_params.json`; 0.5 for all five models). The main comparison uses T = 0.5 and 128 steps; the landscape
  (`generation_compare/`) sweeps T over eleven values from 0.1 to 1.4 with 20,000 molecules per point, records wall-clock time and forward passes per 1,000 molecules (one NVIDIA RTX 6000 Ada), and varies the number of steps (4–256) for RoBERTa-MDLM.
  MOSES metrics are computed against 100,000 held-out in-domain molecules (Test); FCD depends on the number of molecules.
* **TDC ADMET.** Official 22 tasks, fixed scaffold test sets, train/validation seeds 1–5; probes and fine-tuning as above (effective batch 256 via micro-batches of 64).

## Notes on reproducibility

* All four training scripts train for one epoch (`num_train_epochs=1`, batch 384, ≈ 1.13 M steps) except `train_dit.py` (batch 640, 5 epochs configured); the checkpoint
  at step 10⁶ is the one evaluated. The MLM and GPT-2 runs use fp16 mixed precision and `torch.compile`.
* `train_gpt2.py` adds `[BOS]` (id 2) and `[EOS]` (id 3) to every sequence. The sampling loops in `notebooks/generation_params_opt.ipynb` prompt GPT-2 with token id 1
  (`[UNK]` in `chembl_sp_bpe_with_eos.model`); `generation_compare/generate_compare.py` samples from `[BOS]` (`--gpt2-start unk` reproduces the notebook prompt).
* The creation of the 100,000-molecule Test subset (`test_100k_subset.txt`) is not included as a script.
* MoleculeNet evaluation uses random splits (scaffold splits can overestimate performance, Guo et al., ICANN 2024); the scaffold-split TDC ADMET benchmark is in `tdc_admet/`.
* All fine-tuning runs used batch size 256; the batch size set as default in `finetune_out.ipynb` is 512.

## Citation

```bibtex
@article{bespalov2026rethinking,
  title   = {Rethinking Pretraining Objectives for Chemical Foundation Models},
  author  = {Bespalov, Ivan and Shandybo, Maksim and Zlobin, Ivan and Rekut, Nikolai and Beznosikov, Aleksandr},
  year    = {2026},
  note    = {Manuscript; journal / arXiv identifier to be added}
}
```

## License and contact

Code license: **\[to be added\]**; the published RoBERTa-MDLM weights are CC-BY-4.0. Contact: **\[corresponding author e-mail\]**.
