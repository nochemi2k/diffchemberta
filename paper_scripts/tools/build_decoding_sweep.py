"""Supplementary figure + table: RoBERTa-MDLM MOSES metrics and sampling time as a function of the decoding settings.

Input : ../data/decoding_sweep_mdlm.csv  (copy of decoding_sweep/runs/mdlm/sweep_results.csv, written by decoding_sweep/eval_sweep.py)
Output: ../figures/figS_decoding_sweep.{pdf,png}, ../tables/tab_decoding_sweep.tex
Run:    python tools/build_decoding_sweep.py

One factor at a time: each column varies one setting, the two others stay at the Optuna optimum (dashed line).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import COLOR, DATA  # noqa: E402

FIG = os.path.join(HERE, '..', 'figures')
TAB = os.path.join(HERE, '..', 'tables')
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "decoding_sweep_mdlm.csv")
BEST = os.path.join(HERE, '..', '..', 'checkpoints', 'roberta_mdlm_best_params.json')

INK, INK2, GRID = '#0b0b0b', '#52514e', '#e5e4e1'
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'axes.edgecolor': INK2, 'axes.linewidth': 0.6,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'text.color': INK, 'axes.labelcolor': INK2, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 150,
})

AXES = [('steps', 'Reverse steps', 'log2'), ('temperature', 'Temperature', 'linear'), ('top_k', 'top-$k$', 'log')]
ROWS = [('valid', 'Validity', '↑'), ('unique@10000', 'Unique@10k', '↑'), ('FCD/Test', 'FCD/Test', '↓'),
        ('SNN/Test', 'SNN/Test', '↑'), ('Scaf/Test', 'Scaf/Test', '↑'), ('IntDiv', 'IntDiv', '↑'),
        ('Novelty', 'Novelty', '↑'), ('sec_per_1k_mean', 's / 1000 mol.', '')]


def load():
    df = pd.read_csv(SRC, index_col=0)
    best = {'steps': 112, 'temperature': 0.5, 'top_k': 460}
    if os.path.exists(BEST):
        with open(BEST) as fp:
            best.update(json.load(fp))
    return df, best


def ofat_slice(df, axis, best):
    m = np.ones(len(df), bool)
    for other in ('steps', 'temperature', 'top_k'):
        if other != axis:
            m &= np.isclose(df[other].astype(float), float(best[other]))
    return df[m].sort_values(axis)


def figure(df, best):
    rows = [r for r in ROWS if r[0] in df.columns]
    fig, axs = plt.subplots(len(rows), 3, figsize=(7.1, 1.25 * len(rows)), sharex='col', squeeze=False)
    c = COLOR['mdlm']
    for j, (axis, xlabel, scale) in enumerate(AXES):
        s = ofat_slice(df, axis, best)
        for i, (col, label, arrow) in enumerate(rows):
            ax = axs[i, j]
            y = s[col].astype(float)
            ax.plot(s[axis], y, color=c, lw=1.2, marker='o', ms=3)  # no error bars on time: the s.d. over batches is set by the longest molecule of the batch, not by noise
            ax.axvline(best[axis], color=INK2, lw=0.7, ls='--', zorder=0)
            if scale == 'log2':
                ax.set_xscale('log', base=2)
                if col == 'sec_per_1k_mean':
                    ax.set_yscale('log')  # log-log: time linear in the number of steps = slope-1 line
            elif scale == 'log':
                ax.set_xscale('log')
            lim = {'unique@10000': (0.98, 1.002), 'Novelty': (0.99, 1.0005), 'sec_per_1k_mean': (0, None)}.get(col)
            if lim and not (col == 'sec_per_1k_mean' and axis == 'steps'):  # flat panels: fixed range, so that noise in the 4th digit is not read as a trend
                ax.set_ylim(lim[0], lim[1] if lim[1] is not None else 1.25 * float(y.max()))
            ax.grid(True, color=GRID, lw=0.5)
            ax.spines[['top', 'right']].set_visible(False)
            if j == 0:
                ax.set_ylabel(f'{label} {arrow}'.strip())
            if i == len(rows) - 1:
                ax.set_xlabel(xlabel)
        axs[0, j].set_title({'steps': f"T = {best['temperature']:g}, top-$k$ = {best['top_k']}",
                             'temperature': f"{best['steps']} steps, top-$k$ = {best['top_k']}",
                             'top_k': f"{best['steps']} steps, T = {best['temperature']:g}"}[axis], fontsize=7.5, color=INK2)
    fig.tight_layout(h_pad=0.4, w_pad=0.8)
    os.makedirs(FIG, exist_ok=True)
    for ext, kw in (('pdf', {}), ('png', {'dpi': 200})):
        fig.savefig(os.path.join(FIG, f'figS_decoding_sweep.{ext}'), bbox_inches='tight', **kw)
    plt.close(fig)
    print('wrote figS_decoding_sweep')


def table(df, best):
    cols = [('valid', 'Valid', 3), ('unique@10000', 'U@10k', 3), ('FCD/Test', 'FCD', 2), ('SNN/Test', 'SNN', 3),
            ('Frag/Test', 'Frag', 3), ('Scaf/Test', 'Scaf', 3), ('IntDiv', 'IntDiv', 3), ('Novelty', 'Novelty', 3),
            ('sec_per_1k_mean', 's/1k', 1)]
    cols = [c for c in cols if c[0] in df.columns]
    lines = [r'\begin{tabular}{rrr' + 'r' * len(cols) + '}', r'\toprule',
             'Steps & $T$ & top-$k$ & ' + ' & '.join(c[1] for c in cols) + r' \\', r'\midrule']
    for axis in ('steps', 'temperature', 'top_k'):
        for _, r in ofat_slice(df, axis, best).iterrows():
            is_best = all(np.isclose(float(r[k]), float(best[k])) for k in ('steps', 'temperature', 'top_k'))
            cells = [f"{int(r['steps'])}", f"{r['temperature']:g}", f"{int(r['top_k'])}"]
            cells += ['--' if pd.isna(r[c]) else f'{float(r[c]):.{d}f}' for c, _, d in cols]
            if is_best:
                cells = [r'\textbf{' + x + '}' for x in cells]
            lines.append(' & '.join(cells) + r' \\')
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines.append(r'\end{tabular}')
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, 'tab_decoding_sweep.tex'), 'w') as fp:
        fp.write('\n'.join(lines) + '\n')
    print('wrote tab_decoding_sweep.tex')


def time_fit(df, best):
    """Least-squares fit sec/1k = a + b * model_calls on the steps slice (the sampler costs one forward pass per step)."""
    s = ofat_slice(df, 'steps', best)
    x = s['model_calls_mean'] if 'model_calls_mean' in s else s['steps']
    b, a = np.polyfit(x.astype(float), s['sec_per_1k_mean'].astype(float), 1)
    r = np.corrcoef(x.astype(float), s['sec_per_1k_mean'].astype(float))[0, 1]
    print(f'sampling time per 1000 molecules ~ {a:.3f} s + {b:.4f} s x (forward passes), Pearson r = {r:.4f}')


if __name__ == '__main__':
    df, best = load()
    figure(df, best)
    table(df, best)
    time_fit(df, best)
