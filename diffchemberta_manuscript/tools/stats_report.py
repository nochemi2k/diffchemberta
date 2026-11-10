"""Prints every aggregate number that the manuscript text quotes (run: python tools/stats_report.py)."""
import json, os
import numpy as np, pandas as pd
from scipy import stats
from common import *

def fried(score_df_cls, score_df_reg, reg_higher=False):
    # blocks = tasks, treatments = models. Convert so that larger = better for every task.
    X = pd.concat([score_df_cls, (score_df_reg if reg_higher else -score_df_reg)], axis=1).T  # tasks x models
    stat, p = stats.friedmanchisquare(*[X[m].values for m in MODELS])
    return stat, p

pn, pl = load_probe('xgboost'), load_probe('linear')
fc, fr = load_finetune()
for name, d in [('XGBoost', pn), ('Linear', pl)]:
    print(f'=== {name} probing')
    cls, reg = d[CLS], d[REG]
    rk = ranks_matrix(cls, reg)
    t = pd.DataFrame({'mean_AUC': cls.mean(1), 'mean_nRMSE': reg.mean(1), 'mean_rank': rk.mean(1), 'cls_rank': rk[CLS].mean(1), 'reg_rank': rk[REG].mean(1)})
    print(t.round(4).rename(index=LABEL))
    print('wins:', {LABEL[m]: [TASK_LABEL[c] for c in rk.columns if rk.loc[m, c] == 1] for m in MODELS})
    s, p = fried(cls, reg)
    print('Friedman chi2(4)=%.2f p=%.4f (n=13)' % (s, p))
    sc, pc = stats.friedmanchisquare(*[cls.loc[m].values for m in MODELS]); sr, pr = stats.friedmanchisquare(*[(-reg).loc[m].values for m in MODELS])
    print('  cls-only chi2=%.2f p=%.3f ; reg-only chi2=%.2f p=%.3f' % (sc, pc, sr, pr))
    rng = (cls.max() - cls.min()); print('  between-model range (AUC) per cls task: median %.3f max %.3f' % (rng.median(), rng.max()))
    rng = (reg.max() - reg.min()); print('  between-model range (nRMSE) per reg task: median %.3f max %.3f' % (rng.median(), rng.max()))

print('=== Fine-tuning (test)')
rk = ranks_matrix(fc, fr, reg_higher_is_better=True)
t = pd.DataFrame({'mean_AUC': fc.mean(1), 'mean_R2': fr.mean(1), 'mean_rank': rk.mean(1), 'cls_rank': rk[CLS].mean(1), 'reg_rank': rk[REG].mean(1)})
print(t.round(4).rename(index=LABEL))
print('wins:', {LABEL[m]: [TASK_LABEL[c] for c in rk.columns if rk.loc[m, c] == 1] for m in MODELS})
s, p = fried(fc, fr, reg_higher=True); print('Friedman chi2(4)=%.2f p=%.4f' % (s, p))
ep = load_epochs(); print(ep[['mean_best_epoch', 'median_best_epoch', 'mean_n_epochs', 'frac_hit_max']].round(2).rename(index=LABEL))

print('=== DiT checkpoint stability (XGBoost held-out metric over 200k..1M steps)')
cs = pd.read_csv(os.path.join(DATA, 'dit_checkpoint_stability.csv'), index_col=0)
print(cs.round(4))
print('median sd cls %.4f / reg %.4f ; max range cls %.4f / reg %.4f' % (cs.loc[CLS, 'sd'].median(), cs.loc[REG, 'sd'].median(), cs.loc[CLS, 'range'].max(), cs.loc[REG, 'range'].max()))
step_cols = [c for c in cs.columns if c.startswith('step_')]
print('mean over tasks of metric by checkpoint (cls AUC / reg nRMSE):')
print(cs.loc[CLS, step_cols].mean().round(4).tolist(), cs.loc[REG, step_cols].mean().round(4).tolist())

print('=== Generative (mean +- sd)')
gm, gs = load_generative()
print(gm[['valid','unique@1000','unique@10000','unique@50000','Novelty','FCD/Test','FCD/TestSF','SNN/Test','Frag/Test','Scaf/Test','Scaf/TestSF','IntDiv','IntDiv2','Filters','logP','SA','QED','weight']].round(4).rename(index=LABEL).T)
print('max sd per metric across models:'); print(gs.max().round(4).to_dict())


print('=== Classical reference features (same splits and probes)')
for kind in ['xgboost', 'linear']:
    d = load_probe_all(kind)
    cls, reg = d[CLS], d[REG]
    rk = ranks_matrix(cls, reg)
    t = pd.DataFrame({'mean_AUC': cls.mean(axis=1), 'mean_nRMSE': reg.mean(axis=1), 'mean_rank(7)': rk.mean(axis=1),
                      'cls_rank': rk[CLS].mean(axis=1), 'reg_rank': rk[REG].mean(axis=1)})
    print(f'--- {kind}'); print(t.round(4).rename(index=NAME))
    print('wins:', {NAME[m]: [TASK_LABEL[c] for c in rk.columns if rk.loc[m, c] == 1] for m in ALL if (rk.loc[m] == 1).any()})
    s_, p_ = stats.friedmanchisquare(*[pd.concat([cls, -reg], axis=1).loc[m].values for m in ALL])
    print('Friedman over 7 feature sets: chi2(6)=%.2f p=%.2g' % (s_, p_))
    for ref in REFS:
        for m in MODELS:
            better_cls = [TASK_LABEL[c] for c in CLS if cls.loc[m, c] > cls.loc[ref, c]]
            better_reg = [TASK_LABEL[c] for c in REG if reg.loc[m, c] < reg.loc[ref, c]]
            print(f'  {LABEL[m]:15s} beats {ref:6s} on cls {better_cls} reg {better_reg}   macro dAUC={cls.loc[m].mean()-cls.loc[ref].mean():+.3f} dnRMSE={reg.loc[m].mean()-reg.loc[ref].mean():+.3f}')
    best_m = cls.loc[MODELS].mean(axis=1).idxmax()
    print('  best-model macro AUC:', LABEL[best_m], round(cls.loc[best_m].mean(), 4), '| best-per-task AUC over models, mean:', round(cls.loc[MODELS].max().mean(), 4),
          '| best-per-task nRMSE over models, mean:', round(reg.loc[MODELS].min().mean(), 4))
    for ref in REFS:
        print(f'  per-task gap (best model - {ref}) cls AUC:', (cls.loc[MODELS].max() - cls.loc[ref]).round(3).to_dict())
        print(f'  per-task gap (best model - {ref}) reg nRMSE (neg = model better):', (reg.loc[MODELS].min() - reg.loc[ref]).round(3).to_dict())

print('=== Fine-tuned (test split) vs XGBoost on classical features')
fca, fra = load_finetune_all()
rk = ranks_matrix(fca, fra, reg_higher_is_better=True)
print(pd.DataFrame({'mean_AUC': fca.mean(axis=1), 'mean_R2': fra.mean(axis=1), 'mean_rank': rk.mean(axis=1)}).round(4).rename(index=NAME))
print('wins:', {NAME[m]: [TASK_LABEL[c] for c in rk.columns if rk.loc[m, c] == 1] for m in ALL if (rk.loc[m] == 1).any()})
for ref in REFS:
    for m in MODELS:
        print(f'  {LABEL[m]:15s} vs {ref:6s}: cls wins {[TASK_LABEL[c] for c in CLS if fca.loc[m, c] > fca.loc[ref, c]]}  reg wins {[TASK_LABEL[c] for c in REG if fra.loc[m, c] > fra.loc[ref, c]]}')
