"""Figures and tables of the conditional-generation experiments (property CFG, infilling, predictor guidance).

Input  (../data/conditional, copy the results/ folders of the experiment scripts there):
    cfg_dit/{cells,summary}.csv  cfg_gpt2/{cells,summary}.csv          conditional/eval_cfg.py
    infill/{summary,per_scaffold}.csv                                  conditional/eval_infill.py
    guidance_<name>/{cells,summary}.csv + val.json                     conditional/eval_guidance.py (one folder per number of labels, e.g. guidance_qed_2000)
Output (../figures, ../tables):  fig_cfg.pdf, fig_infill.pdf, fig_guidance.pdf, tab_cfg.tex, tab_infill.tex, tab_guidance.tex
Each part is skipped if its input is missing. Run:  python tools/build_conditional.py [--main-scale 2.0]
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import COLOR, HERE

COND = os.environ.get('COND_DIR', os.path.join(HERE, '..', 'data', 'conditional'))                      # input (override for tests)
FIG = os.environ.get('COND_FIG_DIR', os.path.join(HERE, '..', 'figures'))
TAB = os.environ.get('COND_TAB_DIR', os.path.join(HERE, '..', 'tables'))
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e5e4e1'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 8, 'axes.edgecolor': INK2,
                     'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.labelcolor': INK2, 'pdf.fonttype': 42})
RAMP = ['#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']   # one-hue ramp for increasing guidance scale
MODEL_COLOR = {'dit': COLOR['dit'], 'gpt2': COLOR['gpt2']}
MODEL_LABEL = {'dit': 'DiT-MDLM', 'gpt2': 'GPT-2'}
PROP_LABEL = {'logp': 'Crippen logP', 'qed': 'QED', 'mw': 'molecular weight'}


def _read(*parts):
    p = os.path.join(COND, *parts)
    return pd.read_csv(p) if os.path.exists(p) else None


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(FIG, name + '.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)


def fmt(v, nd=3):
    return '--' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.{nd}f}'


# ----------------------------------------------------------------------------------------------------- property CFG
def cfg_outputs(main_scale):
    cells = {m: _read(f'cfg_{m}', 'cells.csv') for m in ['dit', 'gpt2']}
    summ = {m: _read(f'cfg_{m}', 'summary.csv') for m in ['dit', 'gpt2']}
    if all(v is None for v in cells.values()):
        return
    conds = [c for c in ['logp', 'qed'] if any(v is not None and c in set(v.condition) for v in cells.values())]
    fig, axs = plt.subplots(len(conds), 3, figsize=(7.2, 2.5 * len(conds)), squeeze=False, gridspec_kw={'wspace': 0.38, 'hspace': 0.45})
    for r, prop in enumerate(conds):
        for c, m in enumerate(['dit', 'gpt2']):
            ax = axs[r, c]
            df = cells[m]
            style(ax)
            if df is None:
                ax.axis('off')
                continue
            d = df[df.condition == prop]
            scales = sorted(d.scale.unique())
            for i, w in enumerate(scales):
                g = d[d.scale == w].sort_values(f'{prop}_target')
                ax.plot(g[f'{prop}_target'], g[f'{prop}_mean'], '-o', ms=3.5, lw=1.1, color=RAMP[min(i, len(RAMP) - 1)], label=f'w = {w:g}')
            lim = [d[f'{prop}_target'].min(), d[f'{prop}_target'].max()]
            ax.plot(lim, lim, '--', color=INK2, lw=0.7)
            ax.set_xlabel(f'requested {PROP_LABEL[prop]}')
            ax.set_ylabel(f'achieved {PROP_LABEL[prop]} (mean)')
            ax.set_title(MODEL_LABEL[m], loc='left', fontsize=8, color=MODEL_COLOR[m])
            if r == 0 and c == 0:
                ax.legend(frameon=False, fontsize=6, loc='upper left')
        ax = axs[r, 2]
        style(ax)
        for m in ['dit', 'gpt2']:
            if summ[m] is None:
                continue
            s = summ[m][summ[m].condition == prop].sort_values('scale')
            ax.plot(s[f'{prop}_mae'], s['validity'], '-o', ms=4, color=MODEL_COLOR[m], lw=1.2, label=MODEL_LABEL[m])
            for _, row in s.iterrows():
                ax.annotate(f"{row['scale']:g}", (row[f'{prop}_mae'], row['validity']), xytext=(3, 3), textcoords='offset points', fontsize=5.5, color=INK2)
        ax.set_xlabel(f'MAE to requested {PROP_LABEL[prop]}')
        ax.set_ylabel('validity')
        ax.set_title('guidance scale w (labels)', loc='left', fontsize=8, color=INK2)
        if r == 0:
            ax.legend(frameon=False, fontsize=6.5)
    for r in range(len(conds)):
        for c, l in enumerate('abc'):
            axs[r, c].text(-0.18, 1.12, l if r == 0 else 'def'[c], transform=axs[r, c].transAxes, fontsize=10, fontweight='bold')
    save(fig, 'fig_cfg')

    rows = []
    for m in ['dit', 'gpt2']:
        s = summ[m]
        if s is None:
            continue
        for _, row in s.iterrows():
            if row['scale'] not in (0.0, main_scale):
                continue
            props = row['condition'].split(',')
            rows.append((MODEL_LABEL[m], row['condition'], row['scale'], np.mean([row[f'{p}_mae'] for p in props]), np.mean([row[f'{p}_spearman'] for p in props]),
                         row['validity'], row['uniqueness'], row.get('novelty', np.nan), row['intdiv1']))
    lines = [r'\begin{tabular}{llccccccc}', r'\toprule',
             r'Model & Condition & $w$ & MAE\textsuperscript{a} & Spearman $\rho$\textsuperscript{b} & Validity & Unique & Novel & IntDiv$_1$ \\', r'\midrule']
    for mdl, cond, w, mae, rho, v, u, nv, idv in rows:
        lines.append(f"{mdl} & {'+'.join(PROP_LABEL[c].split()[-1] if c != 'logp' else 'logP' for c in cond.split(','))} & {w:g} & {fmt(mae)} & {fmt(rho, 2)} & {fmt(v)} & {fmt(u)} & {fmt(nv)} & {fmt(idv)}" + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', '']
    open(os.path.join(TAB, 'tab_cfg.tex'), 'w').write('\n'.join(lines))
    print('wrote tab_cfg.tex')


# ------------------------------------------------------------------------------------------------------- infilling
def infill_outputs():
    s = _read('infill', 'summary.csv')
    if s is None:
        return
    models = list(dict.fromkeys(s.model))
    layouts = [l for l in ['prefix', 'prefix_free', 'prefix_len', 'middle', 'suffix'] if l in set(s.layout)]
    colors = {**{'dit-mdlm': COLOR['dit'], 'roberta-mdlm': COLOR['mdlm'], 'roberta-mlm-50': COLOR['mlm50'], 'roberta-mlm-15': COLOR['mlm15'], 'gpt2': COLOR['gpt2']}}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw={'wspace': 0.3})
    width = 0.8 / max(len(models), 1)
    for ax, (col, title) in zip(axs, [('validity', 'validity'), ('decorated', 'scaffold kept, atoms added'), ('strict_decorated', 'only side chains generated')]):
        style(ax)
        for i, m in enumerate(models):
            vals = [s[(s.model == m) & (s.layout == l)][col].mean() if ((s.model == m) & (s.layout == l)).any() else np.nan for l in layouts]
            ax.bar(np.arange(len(layouts)) + i * width - 0.4 + width / 2, vals, width * 0.92, color=colors.get(m, '#888888'), label=m)
        ax.set_xticks(range(len(layouts)))
        ax.set_xticklabels(layouts)
        ax.set_ylim(0, 1.02)
        ax.set_title(title, loc='left', fontsize=8, color=INK)
    axs[0].legend(frameon=False, fontsize=6, loc='lower left')
    for a, l in zip(axs, 'abc'):
        a.text(-0.12, 1.12, l, transform=a.transAxes, fontsize=10, fontweight='bold')
    save(fig, 'fig_infill')
    lines = [r'\begin{tabular}{llccccc}', r'\toprule', r'Model & Fragment position & Validity & Retained & Side chains only & Unique\textsuperscript{a} & Sim.\ to source \\', r'\midrule']
    for _, r in s.iterrows():
        lines.append(f"{r['model']} & {r['layout']} & {fmt(r['validity'])} & {fmt(r['decorated'])} & {fmt(r['strict_decorated'])} & {fmt(r['unique_decorated'])} & {fmt(r['sim_to_source'])}" + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', '']
    open(os.path.join(TAB, 'tab_infill.tex'), 'w').write('\n'.join(lines))
    print('wrote tab_infill.tex')


# ------------------------------------------------------------------------------------------------------- guidance
def guidance_outputs():
    dirs = sorted(glob.glob(os.path.join(COND, 'guidance_*')))
    if not dirs:
        return
    data = []
    for d in dirs:
        name = os.path.basename(d)
        cells, summ = pd.read_csv(os.path.join(d, 'cells.csv')), pd.read_csv(os.path.join(d, 'summary.csv'))
        val = json.load(open(os.path.join(d, 'val.json'))) if os.path.exists(os.path.join(d, 'val.json')) else {}
        data.append((name, cells, summ, val))
    prop = data[0][1]['property'].iloc[0]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={'wspace': 0.38})
    name, cells, _, _ = data[-1]
    style(axs[0])
    scales = sorted(cells.scale.unique())
    for i, w in enumerate(scales):
        g = cells[cells.scale == w].sort_values('target')
        axs[0].plot(g['target'], g[f'{prop}_mean'], '-o', ms=3.5, lw=1.1, color=RAMP[min(i, len(RAMP) - 1)], label=f'w = {w:g}')
    lim = [cells.target.min(), cells.target.max()]
    axs[0].plot(lim, lim, '--', color=INK2, lw=0.7)
    axs[0].set_xlabel(f'requested {PROP_LABEL.get(prop, prop)}')
    axs[0].set_ylabel('achieved (RDKit, mean)')
    axs[0].legend(frameon=False, fontsize=6)
    axs[0].set_title(name.replace('guidance_', '').replace('_', ', n = '), loc='left', fontsize=8, color=INK2)
    for ax, (col, lab) in zip(axs[1:], [(f'{prop}_mae', f'MAE to requested {PROP_LABEL.get(prop, prop)}'), ('validity', 'validity')]):
        style(ax)
        for i, (n, _, summ, val) in enumerate(data):
            n_lab = val.get('n_labelled', n.split('_')[-1])
            ax.plot(summ['scale'], summ[col], '-o', ms=3.5, lw=1.1, color=RAMP[min(i + 1, len(RAMP) - 1)], label=f'{n_lab} labels')
        ax.set_xlabel('guidance scale $w$')
        ax.set_ylabel(lab)
    axs[1].legend(frameon=False, fontsize=6)
    for a, l in zip(axs, 'abc'):
        a.text(-0.16, 1.12, l, transform=a.transAxes, fontsize=10, fontweight='bold')
    save(fig, 'fig_guidance')
    lines = [r'\begin{tabular}{rcccccc}', r'\toprule', r'Labels & Predictor $R^2$ ($t=0$ / $0.5$)\textsuperscript{a} & $w$ & MAE & Validity & Unique & IntDiv$_1$ \\', r'\midrule']
    for n, _, summ, val in data:
        for _, r in summ.iterrows():
            lines.append(f"{val.get('n_labelled', n.split('_')[-1])} & {fmt(val.get('r2_t0.0'), 2)} / {fmt(val.get('r2_t0.3'), 2)} & {r['scale']:g} & {fmt(r[prop + '_mae'])} & {fmt(r['validity'])} & {fmt(r['uniqueness'])} & {fmt(r['intdiv1'])}" + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', '']
    open(os.path.join(TAB, 'tab_guidance.tex'), 'w').write('\n'.join(lines))
    print('wrote tab_guidance.tex')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--main-scale', type=float, default=2.0)
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    cfg_outputs(a.main_scale)
    infill_outputs()
    guidance_outputs()
