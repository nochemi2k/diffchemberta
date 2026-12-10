# paper_scripts: tables, figures and statistics of the paper

Everything in the manuscripts that is computed from results is produced here from the CSV files in `data/` (copies of `../metrics/` plus the aggregated
decoding-sweep and TDC ADMET results). Run from `paper_scripts/tools/`; outputs go to `paper_scripts/tables/` and `paper_scripts/figures/`
(regenerable, not tracked; the submitted copies are in `../arxiv_submission/` and `../jcim_submission/`).

| Script | Reads | Writes |
|---|---|---|
| `stats_report.py` | `data/*.csv` | prints every aggregate number quoted in the text (macro-averages, mean ranks, Friedman tests, checkpoint variability, MOSES summary) |
| `build_tables.py` | `data/*.csv` | `tab_summary`, `tab_probe_*`, `tab_ft_*`, `tab_gen_*`, `tab_ckpt`, `tab_datasets` |
| `build_figures.py` | `data/*.csv` | `fig2_probing`, `fig3_generation`, `fig4_finetune`, `fig5_tradeoff`, `fig_summary` (`fig1_design` is drawn by the same script) |
| `build_decoding_sweep.py` | `data/decoding_sweep_mdlm.csv` | `figS_decoding_sweep`, `tab_decoding_sweep`; prints the linear fit of the sampling time |
| `build_tdc_admet.py` | `../tdc_admet/results/` | `data/tdc_admet_{per_task,summary,tests}.csv`, `tab_tdc_*`, `fig_tdc_admet` |
| `plot_tdc_heatmap.py` | `data/tdc_admet_per_task.csv` | `fig_tdc_heatmap` |
| `make_toc_graphic.py` | – | `toc_graphic` (8.25 × 4.45 cm, JCIM) |
| `run_classical_baselines.py` | `../benchmark/datasets/` | RDKit-descriptor and Morgan-fingerprint baselines on the same splits and probes (`data/*_classical.csv`) |
| `extract_checkpoint_stability.py` | `../benchmark/results/` | `data/dit_checkpoint_stability.csv` |

Dependencies: `pandas`, `scipy`, `matplotlib` (plus `rdkit`, `scikit-learn`, `xgboost` for the classical baselines).

`data/decoding_sweep_mdlm.csv` is `decoding_sweep/runs/mdlm/sweep_results.csv` (written by `decoding_sweep/eval_sweep.py`; the raw samples are not tracked).
