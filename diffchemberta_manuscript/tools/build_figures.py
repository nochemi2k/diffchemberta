"""Builds the manuscript figures (vector PDF + PNG preview) in ../figures from the CSV files in ../data.

Run:  python tools/build_figures.py
Colour = model identity everywhere (fixed order, see common.COLOR; palette checked with the dataviz validator).
Heat-maps are coloured by within-task rank (1 = best) and print the raw values, so identity never relies on colour alone.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
from common import *

FIG = os.path.join(HERE, '..', 'figures')
os.makedirs(FIG, exist_ok=True)

INK, INK2, GRID = '#0b0b0b', '#52514e', '#e5e4e1'
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'axes.edgecolor': INK2, 'axes.linewidth': 0.6,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'text.color': INK, 'axes.labelcolor': INK2, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 150,
})
RANKMAP = LinearSegmentedColormap.from_list('rank', ['#184f95', '#5598e7', '#9ec5f4', '#cde2fb', '#f1f6fd'])  # rank 1 (dark) -> 5 (pale)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(FIG, name + '.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def panel_letter(ax, s, dx=-0.0, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')


def rank_heatmap(ax, df, cls_tasks, reg_tasks, reg_higher_better, decimals=3, title=None, rows=None):
    """df: rows x tasks (raw values). Colour = within-task rank over all rows, text = raw value.
    Rows listed in REFS are drawn below a separator as 'classical features'."""
    rows = rows or list(df.index)
    cols = cls_tasks + reg_tasks
    rk = ranks_matrix(df.loc[rows, cls_tasks], df.loc[rows, reg_tasks], reg_higher_is_better=reg_higher_better)[cols]
    nM, nT = len(rows), len(cols)
    gap = 0.35  # visual gap between classification and regression blocks
    xs = np.array([i + (gap if i >= len(cls_tasks) else 0) for i in range(nT)])
    ypos = []
    y = 0.0
    for m in rows:
        if m in REFS and (not ypos or rows[len(ypos) - 1] not in REFS):
            y += 0.28  # separator between learned and classical rows
        ypos.append(y)
        y += 1
    for yy, m in zip(ypos, rows):
        for j, c in enumerate(cols):
            r = rk.loc[m, c]
            col = RANKMAP((r - 1) / max(nM - 1, 1))
            ax.add_patch(Rectangle((xs[j] - 0.5, yy - 0.5), 1, 1, facecolor=col, edgecolor='white', linewidth=1.2))
            txt_c = 'white' if (r - 1) / max(nM - 1, 1) <= 0.35 else INK
            ax.text(xs[j], yy, f'{df.loc[m, c]:.{decimals}f}', ha='center', va='center', fontsize=6.6, color=txt_c,
                    fontweight='bold' if r == 1 else 'normal')
    ax.set_xlim(-0.5, xs[-1] + 0.5)
    ax.set_ylim(ypos[-1] + 0.5, -0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([TASK_LABEL[c] for c in cols], rotation=0, fontsize=7)
    ax.xaxis.tick_top()
    ax.set_yticks(ypos)
    ax.set_yticklabels([NAME[m] for m in rows], fontsize=7.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return xs


def rank_legend(fig, rect):
    cax = fig.add_axes(rect)
    cax.imshow(np.linspace(0, 1, 256)[None, :], aspect='auto', cmap=RANKMAP)
    cax.set_yticks([])
    cax.set_xticks([0, 255])
    cax.set_xticklabels(['best in task', 'worst in task'], fontsize=6.8)
    cax.tick_params(length=0, pad=1.5)
    for s in cax.spines.values():
        s.set_visible(False)


# ====================================================================== Figure 1: design
def fig1():
    smi = list('CC(=O)Oc1ccccc1C(=O)O')
    n = len(smi)
    fig = plt.figure(figsize=(7.2, 3.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.15, 1], wspace=0.5)
    ax = fig.add_subplot(gs[0])
    rows = [
        ('Input SMILES', 'clean', set()),
        ('RoBERTa-MLM-15', 'fixed ratio 15%', {5, 13, 19}),
        ('RoBERTa-MLM-50', 'fixed ratio 50%', {1, 3, 4, 6, 8, 10, 12, 14, 17, 20}),
        ('MDLM,  $t=0.2$', 'ratio ~ $U(0,1)$', {4, 12, 16, 20}),
        ('MDLM,  $t=0.6$', '', {0, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 19}),
        ('MDLM,  $t=0.95$', '', set(range(n)) - {11}),
        ('GPT-2 (causal)', 'next token', set(range(9, n))),
    ]
    w, h, x0 = 0.86, 0.86, 9.3
    for r, (name, sub, masked) in enumerate(rows):
        y = r * 1.28
        ax.text(0.0, y + 0.43, name, ha='left', va='center', fontsize=7.6, fontweight='bold', color=INK)
        if sub:
            ax.text(0.0, y + 0.43 + 0.37, sub, ha='left', va='center', fontsize=6.4, color=INK2)
        for i, ch in enumerate(smi):
            is_m = i in masked
            if r == 6:
                face = '#f1f6fd' if not is_m else '#fbe3d8'
            else:
                face = '#ffffff' if not is_m else '#fbe3d8'
            edge = INK2 if not is_m else '#eb6834'
            ax.add_patch(FancyBboxPatch((x0 + i * 0.95, y), w, h, boxstyle='round,pad=0,rounding_size=0.12',
                                        facecolor=face, edgecolor=edge, linewidth=0.7))
            label = ('?' if r == 6 else '[M]') if is_m else ch
            ax.text(x0 + i * 0.95 + w / 2, y + h / 2, label, ha='center', va='center',
                    fontsize=6.2 if label == '[M]' else 7.4, color='#b63f12' if is_m else INK, family='DejaVu Sans Mono' if label == '[M]' else 'sans-serif')
    ax.set_xlim(-0.1, x0 + n * 0.95 + 0.1)
    ax.set_ylim(7 * 1.28, -0.9)
    ax.axis('off')
    panel_letter(ax, 'a', dx=-0.0, dy=0.995)
    ax.text(x0, -0.62, 'Corruption of one SMILES (aspirin)', ha='left', fontsize=7.2, color=INK2)

    # parameters
    ax2 = fig.add_subplot(gs[1])
    params = {'mlm15': 57.9, 'mlm50': 57.9, 'mdlm': 57.9, 'dit': 102.0, 'gpt2': 57.3}
    y = np.arange(len(MODELS))
    ax2.barh(y, [params[m] for m in MODELS], height=0.58, color=[COLOR[m] for m in MODELS], edgecolor='none')
    for i, m in enumerate(MODELS):
        ax2.text(params[m] + 2, i, f'{params[m]:.0f} M' if m != 'gpt2' else r'$\approx$57 M', va='center', fontsize=7.2, color=INK)
    ax2.set_yticks(y)
    ax2.set_yticklabels([LABEL[m] for m in MODELS], fontsize=7.4)
    ax2.set_ylim(len(MODELS) - 0.4, -0.7)
    ax2.set_xlim(0, 150)
    ax2.set_xlabel('Trainable parameters (millions)')
    ax2.xaxis.grid(True, color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    for s in ['top', 'right', 'left']:
        ax2.spines[s].set_visible(False)
    ax2.tick_params(axis='y', length=0)
    # timestep conditioning markers
    ax2.text(params['dit'] + 2, 3 + 0.42, r'incl. 44 M for adaLN-Zero' + '\n' + r'and time embedding', fontsize=6.0, color=INK2, ha='left', va='center')
    panel_letter(ax2, 'b', dx=-0.75, dy=0.995)
    save(fig, 'fig1_design')


# ====================================================================== Figure 2: frozen probing
def fig2():
    px, pl = load_probe_all('xgboost'), load_probe_all('linear')
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 5.5), gridspec_kw={'hspace': 0.40})
    rank_heatmap(axs[0], px, CLS, REG, reg_higher_better=False)
    rank_heatmap(axs[1], pl, CLS, REG, reg_higher_better=False)
    panel_letter(axs[0], 'a', dx=-0.2, dy=1.14)
    panel_letter(axs[1], 'b', dx=-0.2, dy=1.14)
    axs[0].text(0.01, 1.14, 'XGBoost on frozen embeddings and on classical features', transform=axs[0].transAxes, fontsize=8, color=INK2, va='bottom')
    axs[1].text(0.01, 1.14, 'Linear model (logistic / ridge) on frozen embeddings and on classical features', transform=axs[1].transAxes, fontsize=8, color=INK2, va='bottom')
    fig.text(0.125, 0.045, 'Classification: ROC-AUC (higher is better).   Regression: RMSE / $\\sigma_{train}$ (lower is better).   Colour = rank among the seven feature sets within each task.',
             fontsize=6.8, color=INK2, ha='left')
    pos = axs[0].get_position()
    rank_legend(fig, [0.70, pos.y1 + 0.075, 0.2, 0.014])
    save(fig, 'fig2_probing')


# ====================================================================== Figure 2b: headline summary
def fig_summary():
    """One glance: representation quality (macro ROC-AUC / macro nRMSE, XGBoost) and generative ability of every feature set."""
    px = load_probe_all('xgboost')
    gm, _ = load_generative()
    auc, nrmse = px[CLS].mean(axis=1), px[REG].mean(axis=1)
    order = ['rdkit', 'morgan', 'dit', 'gpt2', 'mdlm', 'mlm15', 'mlm50']
    colr = {**COLOR, **REF_COLOR}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True, gridspec_kw={'wspace': 0.12, 'width_ratios': [1, 1, 1]})
    y = np.arange(len(order))
    for ax, (vals, title, lo, hi, fmt, hib) in zip(axs[:2], [(auc, 'Macro ROC-AUC (7 classification)', 0.765, 0.835, '{:.3f}', True),
                                                          (nrmse, 'Macro RMSE / $\\sigma$ (6 regression)', 0.58, 0.88, '{:.3f}', False)]):
        for i, m in enumerate(order):
            ax.barh(i, vals[m] - lo, left=lo, height=0.6, color=colr[m], edgecolor='none')
            ax.text(vals[m] + (hi - lo) * 0.015, i, fmt.format(vals[m]), va='center', fontsize=6.8, color=INK)
        ax.set_xlim(lo, hi + (hi - lo) * 0.18)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title + (r'  $\uparrow$' if hib else r'  $\downarrow$'), loc='left', fontsize=7.6, color=INK)
        for s_ in ['top', 'right', 'left']:
            ax.spines[s_].set_visible(False)
        ax.tick_params(axis='y', length=0)
    ax = axs[2]
    for i, m in enumerate(order):
        if m in REFS:
            ax.text(0.02, i, 'cannot generate', va='center', fontsize=6.8, color=INK2, style='italic')
        else:
            ax.barh(i, gm.loc[m, 'valid'], height=0.6, color=colr[m], edgecolor='none')
            ax.text(gm.loc[m, 'valid'] + 0.02, i, f"{gm.loc[m, 'valid']:.3f}", va='center', fontsize=6.8, color=INK)
    ax.set_xlim(0, 1.25)
    ax.set_xticks([0, 0.5, 1.0])
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(r'Validity of generated SMILES  $\uparrow$', loc='left', fontsize=7.6, color=INK)
    for s_ in ['top', 'right', 'left']:
        ax.spines[s_].set_visible(False)
    ax.tick_params(axis='y', length=0)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([NAME[m] for m in order], fontsize=7.2)
    axs[0].set_ylim(len(order) - 0.5, -0.5)
    for k, a in enumerate(axs):
        panel_letter(a, 'abc'[k], dx=-0.0, dy=1.13)
    for a in axs:
        a.tick_params(axis='x', labelsize=6.6)
    save(fig, 'fig_summary')


# ====================================================================== Figure 3: generation
def fig3():
    gm, gs_ = load_generative()
    spec = [('valid', 'Validity', True, '{:.3f}'), ('unique@50000', 'Unique@50k', True, '{:.3f}'),
            ('FCD/Test', 'FCD / Test', False, '{:.2f}'), ('Scaf/TestSF', 'Scaf / TestSF', True, '{:.3f}'),
            ('IntDiv', 'IntDiv$_1$', True, '{:.3f}'), ('Filters', 'Filters', True, '{:.3f}')]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.1), sharey=True, gridspec_kw={'hspace': 0.62, 'wspace': 0.1})
    y = np.arange(len(MODELS))
    for k, (ax, (col, title, hib, fmt)) in enumerate(zip(axs.ravel(), spec)):
        v = gm[col].values
        sd = gs_[col].values
        for i, m in enumerate(MODELS):
            ax.errorbar(v[i], i, xerr=sd[i], fmt='o', ms=6.2, color=COLOR[m], ecolor=COLOR[m], elinewidth=1, capsize=0, mec='white', mew=0.8, zorder=3)
        lo, hi = v.min(), v.max()
        XL = {'valid': (0, 1.08), 'unique@50000': (0.89, 1.012), 'FCD/Test': (1.3, 4.4), 'Scaf/TestSF': (0.0, 0.14),
              'IntDiv': (0.82, 0.885), 'Filters': (0.78, 1.0)}[col]
        ax.set_xlim(*XL)
        for i, m in enumerate(MODELS):
            ax.text(v[i] + (XL[1] - XL[0]) * 0.025, i - 0.34, fmt.format(v[i]), fontsize=6.4, color=INK2, ha='left', va='center')
        best = int(np.argmax(v) if hib else np.argmin(v))
        ax.text(0.09, 1.07, title + (r'  $\uparrow$' if hib else r'  $\downarrow$'), transform=ax.transAxes, fontsize=8, color=INK, va='bottom')
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[m] for m in MODELS], fontsize=7)
        ax.set_ylim(len(MODELS) - 0.5, -0.6)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
        ax.tick_params(axis='x', labelsize=6.8)
        ax.set_xticks({'valid': [0, 0.25, 0.5, 0.75, 1.0], 'unique@50000': [0.9, 0.95, 1.0], 'FCD/Test': [2, 3, 4], 'Scaf/TestSF': [0, 0.05, 0.1], 'IntDiv': [0.82, 0.84, 0.86, 0.88], 'Filters': [0.8, 0.9, 1.0]}[col])
        for s in ['top', 'right', 'left']:
            ax.spines[s].set_visible(False)
        panel_letter(ax, 'abcdef'[k], dx=0.0, dy=1.07)
        if k % 3 != 0:
            ax.tick_params(axis='y', labelleft=False)
    fig.text(0.125, 0.0, 'Dots: mean; whiskers: $\\pm$ s.d. as reported (often smaller than the marker). Scales are not shared between panels.',
             fontsize=6.8, color=INK2, ha='left')
    save(fig, 'fig3_generation')


# ====================================================================== Figure 4: fine-tuning
def fig4():
    fc, fr = load_finetune()
    fca, fra = load_finetune_all()
    df = pd.concat([fca, fra], axis=1)
    ep = load_epochs()
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.1, 1.15], hspace=0.62, wspace=0.42, width_ratios=[1, 1.25])
    ax = fig.add_subplot(gs[0, :])
    rank_heatmap(ax, df, CLS, REG, reg_higher_better=True, decimals=3)
    panel_letter(ax, 'a', dx=-0.2, dy=1.16)
    ax.text(0.01, 1.16, 'Test performance: fine-tuned models and XGBoost on classical features (ROC-AUC / $R^2$; higher is better)', transform=ax.transAxes, fontsize=8, color=INK2, va='bottom')
    rank_legend(fig, [0.70, 0.452, 0.2, 0.014])
    ax2 = fig.add_subplot(gs[1, 0])
    y = np.arange(len(MODELS))
    ax2.barh(y, [ep.loc[m, 'mean_best_epoch'] for m in MODELS], height=0.58, color=[COLOR[m] for m in MODELS])
    for i, m in enumerate(MODELS):
        ax2.text(ep.loc[m, 'mean_best_epoch'] + 0.2, i, f"{ep.loc[m, 'mean_best_epoch']:.1f}  (median {ep.loc[m, 'median_best_epoch']:.0f})", va='center', fontsize=6.8, color=INK)
    ax2.set_yticks(y)
    ax2.set_yticklabels([LABEL[m] for m in MODELS], fontsize=7)
    ax2.set_ylim(len(MODELS) - 0.5, -0.5)
    ax2.set_xlim(0, 16.5)
    ax2.set_xlabel('Epoch of best validation score (mean over 93 target-wise runs)')
    ax2.xaxis.grid(True, color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    for s in ['top', 'right', 'left']:
        ax2.spines[s].set_visible(False)
    ax2.tick_params(axis='y', length=0)
    panel_letter(ax2, 'b', dx=-0.4, dy=1.08)

    ax3 = fig.add_subplot(gs[1, 1])
    macro_c, macro_r = fca.mean(axis=1), fra.mean(axis=1)
    for m in ALL:
        mk = 's' if m in REFS else 'o'
        ax3.scatter(macro_c[m], macro_r[m], s=46, marker=mk, color=({**COLOR, **REF_COLOR})[m], edgecolor='white', linewidth=0.8, zorder=3)
    offs = {'mlm15': (0, -10, 'center'), 'mlm50': (-6, 6, 'right'), 'mdlm': (-6, 0, 'right'), 'dit': (7, 6, 'left'), 'gpt2': (0, 9, 'center'),
            'rdkit': (-7, 0, 'right'), 'morgan': (7, -3, 'left')}
    short = {'mlm15': 'MLM-15', 'mlm50': 'MLM-50', 'mdlm': 'RoBERTa-MDLM', 'dit': 'DiT-MDLM', 'gpt2': 'GPT-2', 'rdkit': 'RDKit descriptors', 'morgan': 'ECFP4'}
    for m in ALL:
        dx, dy, h = offs[m]
        ax3.annotate(short[m], xy=(macro_c[m], macro_r[m]), xytext=(dx, dy), textcoords='offset points', fontsize=6.4, color=INK, ha=h, va='center')
    ax3.set_xlabel('Mean test ROC-AUC (7 classification datasets)')
    ax3.set_ylabel('Mean test $R^2$ (6 regression)')
    ax3.set_xlim(0.765, 0.842)
    ax3.set_ylim(0.365, 0.575)
    ax3.grid(True, color=GRID, lw=0.6)
    ax3.set_axisbelow(True)
    for s_ in ['top', 'right']:
        ax3.spines[s_].set_visible(False)
    panel_letter(ax3, 'c', dx=-0.25, dy=1.08)
    save(fig, 'fig4_finetune')


# ====================================================================== Figure 5: representation vs generation
def fig5():
    px = load_probe('xgboost')
    gm, gs_ = load_generative()
    ck = pd.read_csv(os.path.join(DATA, 'dit_checkpoint_stability.csv'), index_col=0)
    step_cols = [c for c in ck.columns if c.startswith('step_')]
    dit_macro = ck.loc[CLS, step_cols].mean()
    macro = px[CLS].mean(axis=1)
    params = {'mlm15': 57.9, 'mlm50': 57.9, 'mdlm': 57.9, 'dit': 102.0, 'gpt2': 57.3}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={'wspace': 0.32})
    spec = [(axs[0], 'valid', 'Validity of generated SMILES', False), (axs[1], 'FCD/Test', 'FCD to held-out test set (axis inverted)', True)]
    # label offsets in points: (dx, dy, ha)
    OFF = {'valid': {'mlm15': (14, 0, 'left'), 'mlm50': (14, -38, 'left'), 'mdlm': (10, -24, 'left'), 'gpt2': (-14, 14, 'right'), 'dit': (18, 12, 'left')},
           'FCD/Test': {'mlm15': (14, 0, 'left'), 'mlm50': (14, 0, 'left'), 'mdlm': (-14, 0, 'right'), 'dit': (18, 10, 'left'), 'gpt2': (14, 0, 'left')}}
    for k, (ax, col, ylab, invert) in enumerate(spec):
        ax.axvspan(dit_macro.min(), dit_macro.max(), color='#efeefb', zorder=0, lw=0)
        for m in MODELS:
            ax.scatter(macro[m], gm.loc[m, col], s=params[m] * 3.2, color=COLOR[m], edgecolor='white', linewidth=0.9, zorder=3, alpha=0.95)
        for m in MODELS:
            dx, dy, h = OFF[col][m]
            ax.annotate(LABEL[m], xy=(macro[m], gm.loc[m, col]), xytext=(dx, dy), textcoords='offset points', fontsize=6.7, ha=h, va='center', color=INK,
                        arrowprops=dict(arrowstyle='-', lw=0.5, color=INK2, shrinkA=0, shrinkB=4))
        ax.set_xlabel('Macro ROC-AUC, frozen XGBoost probe (7 datasets)')
        ax.set_ylabel(ylab)
        cm = load_classical('xgboost')[CLS].mean(axis=1)
        for rname, ls in [('rdkit', '-'), ('morgan', '--')]:
            ax.axvline(cm[rname], color=REF_COLOR[rname], lw=0.9, ls=ls, zorder=1)
            ax.text(cm[rname] - 0.0006, 0.5, REF_LABEL[rname] + (' - no generation' if rname == 'rdkit' else ''), rotation=90, fontsize=6.0, color=INK2, ha='right', va='center', transform=ax.get_xaxis_transform())
        ax.set_xlim(0.764, 0.8285)
        if invert:
            ax.set_ylim(4.3, 1.4)
        else:
            ax.set_ylim(-0.02, 1.08)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s_ in ['top', 'right']:
            ax.spines[s_].set_visible(False)
        panel_letter(ax, 'ab'[k], dx=-0.2, dy=1.03)
    axs[0].text(dit_macro.mean(), 0.06, 'DiT-MDLM checkpoints\n(200k-1M steps)', fontsize=6.2, color='#4a3aa7', ha='center', va='bottom')
    fig.text(0.125, -0.07, 'Marker area $\\propto$ parameter count. Shaded band: DiT-MDLM checkpoint range. Vertical lines: classical features (cannot generate).',
             fontsize=6.8, color=INK2, ha='left')
    save(fig, 'fig5_tradeoff')


if __name__ == '__main__':
    fig1(); fig_summary(); fig2(); fig3(); fig4(); fig5()
