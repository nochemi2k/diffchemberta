"""Per-task rank heatmap of all methods on TDC ADMET (rank 1 = best among the shown methods); reads data/tdc_admet_per_task.csv."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
d = pd.read_csv(os.path.join(root, 'data', 'tdc_admet_per_task.csv'))
NAME = {'mlm15': 'MLM-15', 'mlm50': 'MLM-50', 'mdlm': 'RoBERTa-MDLM', 'dit': 'DiT-MDLM', 'gpt2': 'GPT-2', 'rdkit': 'RDKit desc.', 'morgan': 'ECFP4'}
rows = [('xgboost', m) for m in ['rdkit', 'morgan']] + [('finetune', m) for m in ['mlm15', 'mlm50', 'mdlm', 'dit', 'gpt2']] \
     + [('xgboost', m) for m in ['mlm15', 'mlm50', 'mdlm', 'dit', 'gpt2']]
lab = [('FT ' if s == 'finetune' else 'XGB ') + NAME[m] for s, m in rows]
d['k'] = list(zip(d.setting, d.method))
d = d[d.k.isin(rows)]
P = d.pivot_table(index='task', columns='k', values='mean')[rows]
met = d.groupby('task').metric.first()
sign = np.where(met.reindex(P.index) == 'mae', 1, -1)
R = P.mul(sign, axis=0).rank(axis=1)
short = lambda t: t.replace('_AstraZeneca', '').replace('_Veith', ' (Veith)').replace('_CarbonMangels', ' subs.').replace('_Lombardo', '').replace('_Obach', '').replace('_Martins', '').replace('_Wang', '').replace('_Zhu', '').replace('_Hou', '').replace('_Ma', '').replace('_Broccatelli', '').replace('_AZ', '').replace('_AqSolDB', '').replace('_', ' ')
fig, ax = plt.subplots(figsize=(11, 6.2))
im = ax.imshow(R.values.T, cmap='RdYlBu_r', vmin=1, vmax=len(rows), aspect='auto')
ax.set_xticks(range(len(R))); ax.set_xticklabels([f'{short(t)} [{met[t]}]' for t in R.index], rotation=60, ha='right', fontsize=8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels(lab, fontsize=9)
for i in range(R.shape[1]):
    for j in range(R.shape[0]):
        ax.text(j, i, f'{R.values[j, i]:.0f}', ha='center', va='center', fontsize=7, color='k')
for y in (1.5, 6.5): ax.axhline(y, color='w', lw=3)
mr = R.mean().values
ax2 = ax.secondary_yaxis('right'); ax2.set_yticks(range(len(rows))); ax2.set_yticklabels([f'{v:.2f}' for v in mr], fontsize=9); ax2.set_ylabel('mean rank')
fig.colorbar(im, ax=ax, pad=0.08, fraction=0.025, label='rank within task (1 = best)')
ax.set_title('TDC ADMET (22 tasks, scaffold test, mean of 5 seeds): rank of every method on every task', fontsize=11)
fig.tight_layout()
os.makedirs(os.path.join(root, 'figures'), exist_ok=True)
for e in ('png', 'pdf'): fig.savefig(os.path.join(root, 'figures', f'fig_tdc_heatmap.{e}'), dpi=200)
