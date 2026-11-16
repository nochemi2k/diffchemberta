# DiffChemBERTa manuscript – build notes

Main file: `template.tex` (arXiv style, npj / Nature-portfolio structure: Abstract, Introduction, Results, Discussion, Methods, Data/Code availability, References, Supplementary Information).

## Build

```bash
pip install pandas matplotlib scipy        # for the tools only
python tools/run_classical_baselines.py     # RDKit descriptors + Morgan FP baselines on the same splits (~5 min, 16 cores) -> data/*_classical.csv (and data/finetune_comparable_classical_xgboost.csv)
python tools/build_tables.py                # tables/*.tex   from data/*.csv
python tools/build_figures.py               # figures/*.pdf  from data/*.csv
python tools/make_references.py             # references_nature.tex  (Nature-style list, only cited keys, order of first citation)
pdflatex template && pdflatex template      # two runs, no BibTeX needed
```

`python tools/stats_report.py` prints every aggregate number quoted in the text (macro-averages, mean ranks, Friedman tests,
checkpoint variability, generative metrics). Re-run it if a result file changes and update the prose accordingly.

Bibliography: `references.bib` is the source of truth (authors/volumes/pages verified against Crossref and the arXiv API). After adding
or removing a `\cite{...}`, re-run `tools/make_references.py`. The list is a plain `thebibliography` in Nature format, so no `.bst` file is needed.

## Items marked in red in the PDF (`\tbc{...}`) – confirm before submission

1. ChEMBL / ZINC releases and the ZINC subset (Methods, "Pre-training corpus").
2. Batch size and optimiser settings of RoBERTa-MDLM and GPT-2 (scripts for these two runs are not in the repository; MLM = 384, DiT = 640).
3. Generation settings behind `all_generative_metrics_vs_test.csv`: reverse steps, temperature, top-k, GPT-2 decoding, number of replicates behind "mean ± s.d.".
   (`generation.ipynb` used 50 steps, T = 0.8, top-k = 50, but its metrics differ from the final table, e.g. DiT validity 0.78 vs 0.93.)
4. RDKit version used for the learned-model experiments (draft said 2024.03.2, requirements file lists 2025.9.3; the classical baselines were run with 2026.09.1).
5. Which set the `Test` columns of the generative metrics refer to (`all_generative_metrics_vs_test.csv` replaced the earlier file; `TestSF` columns are unchanged, i.e. the MOSES scaffold test set).
6. Data / code availability URLs, acknowledgements, author contributions, competing interests; author list is commented out under `\title`.

## Data in `data/`

Copies, under the same file names, of the files in the repository folder `../metrics/` (the single place of the final results; the fine-tuning tables there come from
`finetune/results_finetuned_tables/`, the raw runs are in `finetune/results_finetuned/`):
`best_non_linear_roc_auc_rmse.csv`, `best_linear_roc_auc_rmse.csv` (frozen probing), `all_generative_metrics_vs_test.csv` (MOSES metrics, the corrected final version),
`classification_roc_auc_test.csv`, `regression_r2_test.csv`, `epoch_summary.csv` (fine-tuning), `dit_checkpoint_stability.csv`
(built by `tools/extract_checkpoint_stability.py` from `benchmark/results/dit/`), and the classical baselines `best_*_roc_auc_rmse_classical.csv`, `finetune_comparable_classical_xgboost.csv`
(written by `tools/run_classical_baselines.py`).

## Classical baselines (added in v2)

`tools/run_classical_baselines.py` reads `../../benchmark/datasets/*_{train,val,test}_random.csv` (override with `BENCH_DATASETS`) and writes
`data/best_non_linear_roc_auc_rmse_classical.csv`, `data/best_linear_roc_auc_rmse_classical.csv` (held-out val+test, same metrics as the embedding probes),
`data/finetune_comparable_classical_xgboost.csv` (test split only: ROC-AUC / R2, comparable to the fine-tuning tables) and `data/classical_per_target.csv`.
Features: 217 RDKit 2D descriptors (NaN -> train median) and Morgan r=2, 2048 bits. Same StandardScaler + default XGBoost / LogisticRegression / Ridge pipeline.
The v1 text (models only, no classical features) is kept outside the repository at the scratchpad of the session that produced v2.
