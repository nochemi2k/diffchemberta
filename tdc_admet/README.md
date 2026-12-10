# TDC ADMET group (22 tasks) — frozen probes and fine-tuning of the five encoders

Protocol: official TDC ADMET benchmark group. Fixed scaffold test set per task; train/validation = TDC default scaffold split of the
remaining molecules, seeds 1-5; metric per task as defined by TDC (MAE, AUROC, AUPRC, Spearman); result = mean ± s.d. over the five seeds.
Frozen probes and the fine-tuning recipe are those of the paper (XGBoost / linear on mean-pooled embeddings; AdamW 1e-5 / 3e-4,
effective batch 256, patience 5); classical references: RDKit descriptors and ECFP4. See the docstring of every script for details.

Order (run from the repository root; checkpoints in `checkpoints/`, same as for the other experiments):

```bash
pip install PyTDC
python tdc_admet/prepare_tdc_admet.py                                     # internet; writes data/ (splits, tasks.json)
python tdc_admet/embed_tdc.py --models mlm15,mlm50,mdlm,dit,gpt2 --device cuda:0
python tdc_admet/embed_tdc.py --classical --jobs 16
python tdc_admet/probe_tdc.py --jobs 16                                   # 7 feature sets x {xgboost, linear} x 22 tasks x 5 seeds
for m in mlm15 mlm50 mdlm dit gpt2; do python tdc_admet/finetune_tdc.py --model $m --device cuda:0 --micro-batch 64; done   # or one GPU per model
cd paper_scripts/tools && python build_tdc_admet.py && python plot_tdc_heatmap.py   # tables, statistics, figures
```

Every script skips results that already exist, so interrupted runs can simply be restarted.

The reported runs used `--micro-batch 64` (gradient accumulation; the effective batch stays 256) in fp32. The aggregated results of the paper are in
`paper_scripts/data/tdc_admet_*.csv`; the raw per-run JSON files (with test predictions) are in `tdc_admet/results/`.
