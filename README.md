# DiffChemBERTa

**One pre-training loss for chemical embeddings *and* molecule generation.**

Code, configurations, aggregated results and manuscript sources for *DiffChemBERTa: The middle-way of chemical foundational models*
(I. Bespalov, M. Shandybo). We pre-train five transformers on the same 4.3 × 10⁸ SMILES strings, change **only the pre-training loss** and ask what that costs
in representation quality and what it adds in generation.

<p align="center"><img src="jcim_submission/toc_graphic.png" width="620" alt="Overview: one masked-diffusion loss gives one encoder with embeddings and generation"></p>

| Model | Backbone | Pre-training objective | Parameters |
|---|---|---|---|
| `RoBERTa-MLM-15` | RoBERTa encoder, 12 layers | masked LM, fixed 15 % masking | 57.9 M |
| `RoBERTa-MLM-50` | RoBERTa encoder, 12 layers | masked LM, fixed 50 % masking (mean masking rate of MDLM) | 57.9 M |
| `RoBERTa-MDLM` | RoBERTa encoder, 12 layers | masked diffusion (MDLM), masking ratio ~ U(0,1) | 57.9 M |
| `DiT-MDLM` | Diffusion Transformer (adaLN-Zero, time-conditioned) | masked diffusion (MDLM) | 102.0 M |
| `GPT-2` | causal decoder, 12 layers | next-token prediction | ≈ 57 M |

## Main results

Frozen embeddings (XGBoost probe, 13 MoleculeNet tasks), fine-tuning, and unconditional generation (MOSES; 200,000 samples per model, metrics on five random
50,000-molecule subsets). All numbers are reproduced from the files in this repository (see [Verifying the numbers](#verifying-the-numbers)).

| Model | Frozen ROC-AUC (7 cls.) ↑ | Frozen nRMSE (6 reg.) ↓ | Fine-tuned ROC-AUC ↑ | Validity ↑ | FCD/Test ↓ | Unique@50k ↑ |
|---|---|---|---|---|---|---|
| RoBERTa-MLM-15 | 0.781 | 0.827 | 0.805 | 0.207 | 3.88 | 0.9994 |
| RoBERTa-MLM-50 | 0.778 | 0.844 | 0.796 | 0.870 | 2.78 | 0.9996 |
| **RoBERTa-MDLM** | 0.783 | 0.837 | 0.781 | 0.911 | **1.93** | **0.9998** |
| DiT-MDLM | 0.789 | 0.757 | 0.809 | 0.934 | 2.21 | 0.9995 |
| GPT-2 | 0.781 | 0.794 | 0.803 | **0.963** | 3.54 | 0.9040 |
| *RDKit descriptors (XGBoost)* | *0.825* | *0.625* | *0.832* | – | – | – |
| *Morgan FP / ECFP4 (XGBoost)* | *0.813* | *0.757* | *0.812* | – | – | – |

* The loss does not change the frozen embeddings within checkpoint-to-checkpoint noise; it decides whether the encoder can generate.
* Relative to a GPT-2 decoder of the same size, the MDLM encoder generates more unique molecules that are closer to the test distribution, at a lower validity.
* Hand-crafted RDKit descriptors remain the stronger choice for property prediction alone; we do not claim predictive superiority for learned embeddings.
* Additional experiments: decoding sweep (steps, temperature, top-k, sampling time) for RoBERTa-MDLM and the TDC ADMET benchmark group (22 tasks, scaffold test sets).

## Repository layout

```
train/                  pre-training: tokenizer.py, train_mlm.py (RoBERTa MLM-15/50), train_roberta_mdlm.py, train_dit.py (DiT-MDLM), train_gpt2.py
diffchemberta/          model code: dit.py (DiT), diff_schedule.py (MDLM noise schedules), evaluate.py (ModelInterface: embeddings)
data_processing/        prep_data.py: ChEMBL + ZINC -> de-duplicated, RDKit-valid, train/val/test split
benchmark/              MoleculeNet splits (datasets/) and frozen-probing results (results/)
finetune/               fine-tuning results per model and dataset (results_finetuned*/), training curves
metrics/                aggregated results used in the paper (CSV)
notebooks/              splits, frozen probing, fine-tuning, generation and MOSES evaluation (see the table below)
decoding_sweep/         steps / temperature / top-k sweep for RoBERTa-MDLM with timing (generate_sweep.py, eval_sweep.py)
generation_compare/     matched decoding comparison of all five models: temperature (and steps) grid, GPT-2 with KV cache, Pareto and matched-validity analysis
overlap_audit/          overlap of generated / reference / MoleculeNet molecules with the pre-training corpus (novelty against the full corpus)
tdc_admet/              TDC ADMET group: embeddings, probes, fine-tuning (README inside)
paper_scripts/          tables, figures and statistics of the paper from the CSV files (tools/, data/)
checkpoints/            tokenisers (*.model) and selected decoding settings (*_best_params.json); weights are not in git
arxiv_submission/       full-length manuscript (arXiv style) with the Supporting Information, LaTeX sources and PDF
jcim_submission/        shortened manuscript in the J. Chem. Inf. Model. (ACS) format, separate Supporting Information, TOC graphic
model_config.json       architecture of the RoBERTa and DiT models;  req.txt  pinned environment
```

### Notebooks

| Notebook | Purpose |
|---|---|
| `split_molnet.ipynb` | MoleculeNet splits: random 80/10/10 (seed 42) and scaffold splits |
| `benchmarking.ipynb`, `frozen_downstream_metric_aggregation.ipynb` | frozen embeddings + XGBoost / linear probes; aggregation to `metrics/best_*.csv` |
| `finetune_out.ipynb`, `finetune_mlm50_out.ipynb`, `finetune_mlm15_qm9_out.ipynb`, `finetune_gpt_out.ipynb`, `finetune_metrics.ipynb` | end-to-end fine-tuning and its aggregation |
| `generation.ipynb` | MDLM sampler (RoBERTa and DiT), generation of SMILES |
| `generation_params_opt.ipynb` | Optuna search of (steps, temperature, top-k) for every model (TPE sampler, seed 42, 50 trials × 4,992 samples, objective = validity) and the generation of the 200,000 samples per model (batches of 100, seeds 42 + batch index; GPT-2 with Hugging Face `generate`) |
| `generation_benchmarking.ipynb`, `eval_models.ipynb` | MOSES metrics (five random 50,000-molecule subsets of 200,000 samples per model) |
| `*_100k_samples_t_0_8.json`, `train_lens_hist.json` | preliminary samples at T = 0.8 (not used in the paper); histogram of training lengths used by the sampler |

## Environment

```bash
python -m venv .venv && source .venv/bin/activate          # Python >= 3.11
pip install -r req.txt                                      # torch 2.11.0, transformers 4.57.6, rdkit 2025.9.3, xgboost 3.4.1, scikit-learn 1.9.0, ...
pip install PyTDC                                           # only for tdc_admet/
```

* **MOSES** (`molsets`) pins old dependencies; run `generation_benchmarking.ipynb` and `decoding_sweep/eval_sweep.py` in a separate environment with `molsets`
  (we used Python 3.9).
* The classical baselines (`paper_scripts/tools/run_classical_baselines.py`) were run with RDKit 2026.09.1 and scikit-learn 1.9.1.
* Pre-training and fine-tuning need a GPU; the decoding timings in the paper are from one NVIDIA A100 (40 GB, bf16 autocast).

## Using the models

Weights are not stored in git (≈ 0.7–1.1 GB per model). **RoBERTa-MDLM** is published on Hugging Face under CC-BY-4.0:
[`IvanBespalov/diffchemberta-roberta-mdlm`](https://huggingface.co/IvanBespalov/diffchemberta-roberta-mdlm) (Hugging Face format, `model.safetensors` + tokeniser);
the other four models: **\[to be added\]**. The scripts of this repository expect the following layout:

```
checkpoints/roberta-mlm-15/checkpoint-1000000/      Hugging Face format
checkpoints/roberta-mlm-50/checkpoint-1000000/      Hugging Face format
checkpoints/roberta-mdlm/checkpoint_step_1000000.pt  state dict (key: model_state_dict)
checkpoints/dit-mdlm/checkpoint_step_1000000.pt      state dict (key: model_state_dict)
checkpoints/gpt2/checkpoint-1000000/                Hugging Face format
checkpoints/chembl_sp_bpe.model                      SentencePiece BPE, 512 tokens (GPT-2: chembl_sp_bpe_with_eos.model)
```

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

## Reproducing the paper

Run all scripts from the repository root.

| Step | Script | Output |
|---|---|---|
| 1. Corpus | `data_processing/prep_data.py` (needs `data/ChEMBL.csv`, `data/ZINC/`) | `data/{train,val,test,test+val}.txt` (90 / 5 / 5 %, seed 42) |
| 2. Tokeniser | `train/tokenizer.py` | `checkpoints/chembl_sp_bpe.model` (BPE, 512 tokens, 10 M training sentences, coverage 1.0) |
| 3. Pre-training | `train/train_mlm.py` (`mask_probability` = 0.15 / 0.50), `train/train_roberta_mdlm.py`, `train/train_dit.py`, `train/train_gpt2.py` | `checkpoints/...` (step 10⁶ is used) |
| 4. MoleculeNet splits | `notebooks/split_molnet.ipynb` | `benchmark/datasets/` |
| 5. Frozen probing | `notebooks/benchmarking.ipynb`, `frozen_downstream_metric_aggregation.ipynb` | `benchmark/results/`, `metrics/best_*.csv` |
| 6. Fine-tuning | `notebooks/finetune_*_out.ipynb`, `finetune_metrics.ipynb` | `finetune/results_finetuned*/`, `metrics/*_test.csv` |
| 7. Classical baselines | `paper_scripts/tools/run_classical_baselines.py` | `metrics/*_classical.csv`, `finetune_comparable_classical_xgboost.csv` |
| 8. Generation | `notebooks/generation_params_opt.ipynb` (settings + samples), `generation.ipynb` (sampler), `generation_benchmarking.ipynb` (MOSES) | `checkpoints/*_best_params.json`, `metrics/all_generative_metrics_vs_test.csv` |
| 9. Decoding sweep | `decoding_sweep/generate_sweep.py` → `eval_sweep.py` | `paper_scripts/data/decoding_sweep_mdlm.csv` |
| 9b. Matched decoding comparison | `generation_compare/generate_compare.py` → `eval_compare.py` → `analyze_compare.py` | validity–FCD–uniqueness–runtime curves, matched-validity table |
| 9c. Overlap audit | `overlap_audit/overlap_audit.py` | novelty against the full corpus, MoleculeNet / MOSES overlap |
| 10. TDC ADMET | see `tdc_admet/README.md` | `tdc_admet/results/`, `paper_scripts/data/tdc_admet_*.csv` |
| 11. Tables, figures, statistics | `paper_scripts/tools/build_tables.py`, `build_figures.py`, `build_decoding_sweep.py`, `build_tdc_admet.py`, `stats_report.py` | LaTeX tables and figures of both manuscripts |

### Protocol in one place

* **Splits.** Pre-training corpus: random split by molecule, 90 / 5 / 5 %. MoleculeNet: random 80 / 10 / 10 % (seed 42), invalid and duplicate SMILES removed.
  Multi-target datasets are treated as independent single-target problems; the score of a dataset is the mean over its targets.
* **Frozen probing.** Mean-pooled last-layer embeddings (GPT-2 after the final layer norm), `StandardScaler`, XGBoost or logistic / ridge regression with library
  defaults; fitted on the training split, scored on the test split only (ROC-AUC; R², RMSE and MAE divided by the training-target s.d.; `benchmark/probe_test_only.py`). Classical features use the same pipeline. (The earlier notebook `benchmarking.ipynb` scored the pooled validation + test molecules; those numbers are kept in `paper_scripts/data/legacy_valtest/` only.)
* **Fine-tuning.** Mean pooling + two-layer MLP head (512 units); AdamW, lr 1e-5 (encoder) / 3e-4 (head), weight decay 1e-3, batch 256, ≤ 50 epochs,
  early stopping (patience 5) on the validation score; test score of the best checkpoint; one seed (42) per target.
* **Generation.** 200,000 SMILES per model at the settings in `checkpoints/*_best_params.json` (selected with Optuna to maximise validity); MOSES metrics on five random
  50,000-molecule subsets (drawn without replacement), Test = 100,000 held-out molecules of the in-domain test split, TestSF = MOSES scaffold test set.
  FCD depends on the number of molecules; the decoding sweep uses 30,000 molecules per setting.
* **TDC ADMET.** Official 22 tasks, fixed scaffold test sets, train/validation seeds 1–5; probes and fine-tuning as above (effective batch 256 via micro-batches of 64).

### Verifying the numbers

```bash
cd paper_scripts/tools
python stats_report.py            # macro-averages, Friedman tests, checkpoint variability, MOSES summary
python build_tables.py && python build_figures.py && python build_decoding_sweep.py && python build_tdc_admet.py
```

The generated LaTeX tables are byte-identical to the ones in the submitted manuscripts. See [`paper_scripts/README.md`](paper_scripts/README.md).

## Manuscript

* [`arxiv_submission/`](arxiv_submission/) – full-length version in arXiv style (`main.tex`, `main.pdf`) with the Supporting Information appended.
* [`jcim_submission/`](jcim_submission/) – shortened version in the ACS format for *J. Chem. Inf. Model.* (`manuscript.tex`, `supporting-information.tex`, TOC graphic, cover letter).

## Notes on reproducibility

* All four training scripts train for one epoch (`num_train_epochs=1`, batch 384, ≈ 1.13 M steps) except `train_dit.py` (batch 640, 5 epochs configured); the checkpoint
  at step 10⁶ is the one evaluated. The MLM and GPT-2 runs use fp16 mixed precision and `torch.compile`.
* `train_gpt2.py` adds `[BOS]` (id 2) and `[EOS]` (id 3) to every sequence. The sampling loops in `notebooks/generation_params_opt.ipynb` prompt GPT-2 with token id 1
  (`[UNK]` in `chembl_sp_bpe_with_eos.model`); `generation_compare/generate_compare.py` samples from `[BOS]` and can reproduce the old prompt (`--gpt2-start unk`).
* The creation of the 100,000-molecule Test subset (`test_100k_subset.txt`) is not included as a script.
* Scaffold-split results for MoleculeNet exist in `benchmark/` but are not part of the paper; the paper uses random splits (scaffold splits can overestimate
  performance, Guo et al., ICANN 2024) and reports the scaffold-split TDC ADMET benchmark in the Supporting Information.
* All reported fine-tuning runs used batch size 256 (confirmed by the authors); the result files record no hyper-parameters, and the default left in
  `finetune_out.ipynb` is 512.

## Citation

```bibtex
@article{bespalov2026diffchemberta,
  title   = {DiffChemBERTa: The middle-way of chemical foundational models},
  author  = {Bespalov, Ivan and Shandybo, Maksim},
  year    = {2026},
  note    = {Manuscript; journal / arXiv identifier to be added}
}
```

## License and contact

Code license: **\[to be added\]**; the published RoBERTa-MDLM weights are CC-BY-4.0. Contact: **\[corresponding author e-mail\]**.
