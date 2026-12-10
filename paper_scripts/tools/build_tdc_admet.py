"""TDC ADMET group: tables, statistics and figure for the manuscript.

Input : ../../tdc_admet/results/{probe,finetune}/**.json   (written by tdc_admet/probe_tdc.py and tdc_admet/finetune_tdc.py;
        pass another folder as argv[1], e.g. a copy in ../data/tdc_admet_results)
Output: ../data/tdc_admet_per_task.csv   mean / s.d. over the five seeds per (setting, method, task)
        ../data/tdc_admet_summary.csv    mean ranks, family means, Friedman tests, MDLM-vs-MLM comparison
        ../tables/tab_tdc_xgb.tex, tab_tdc_ft.tex, tab_tdc_summary.tex
        ../figures/fig_tdc_admet.{pdf,png}
Run   : python tools/build_tdc_admet.py [results_dir]

Scores are the TDC test metrics (roc-auc, pr-auc, spearman: higher is better; mae: lower is better), mean +- s.d. over seeds 1-5. The
seeds change the scaffold train/validation split (and, for fine-tuning, the initialisation of the head and the batch order); the test
set is fixed, so the s.d. does not contain test-set sampling error. Ranks are computed per task within a setting (1 = best, ties share).
"""
import os
import sys
import json
import glob

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import MODELS, LABEL, COLOR, REFS, REF_LABEL, REF_COLOR, DATA  # noqa: E402

import importlib.util  # noqa: E402
# tdc_admet/common.py has the same module name as tools/common.py, so it is loaded by path under another name
_spec = importlib.util.spec_from_file_location('tdc_common', os.path.join(HERE, '..', '..', 'tdc_admet', 'common.py'))
tdc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tdc)

FIG = os.path.join(HERE, '..', 'figures')
TAB = os.path.join(HERE, '..', 'tables')
RESULTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', '..', 'tdc_admet', 'results')
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e5e4e1'
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 8, 'axes.labelsize': 8,
    'axes.titlesize': 8.5, 'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'text.color': INK, 'axes.labelcolor': INK2, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})
ALL_COLOR = {**COLOR, **REF_COLOR}
ALL_LABEL = {**LABEL, **REF_LABEL}
ARROW = {'mae': r'$\downarrow$', 'roc-auc': r'$\uparrow$', 'pr-auc': r'$\uparrow$', 'spearman': r'$\uparrow$'}
METRIC_LABEL = {'mae': 'MAE', 'roc-auc': 'AUROC', 'pr-auc': 'AUPRC', 'spearman': 'Spearman'}


def load():
    rows = []
    for path in glob.glob(os.path.join(RESULTS, '*', '*', '*.json')):
        with open(path) as fp:
            r = json.load(fp)
        rows.append({k: r[k] for k in ('method', 'setting', 'task', 'seed', 'metric', 'test', 'val', 'y_std_train')})
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit(f'no results in {RESULTS}')
    return df


def per_task(df):
    g = df.groupby(['setting', 'method', 'task'])
    out = g.agg(mean=('test', 'mean'), sd=('test', lambda x: x.std(ddof=1) if len(x) > 1 else np.nan), n_seeds=('test', 'size'),
                metric=('metric', 'first'), y_std=('y_std_train', 'mean')).reset_index()
    return out


def ranks(pt, setting, methods):
    """Rank (1 = best) of every method within each task, from the seed means."""
    sub = pt[(pt.setting == setting) & pt.method.isin(methods)]
    wide = sub.pivot(index='task', columns='method', values='mean').reindex(columns=[m for m in methods if m in set(sub.method)])
    wide = wide.dropna()
    sign = pd.Series({t: (1 if tdc.higher_is_better(t) else -1) for t in wide.index})
    rk = (-wide.mul(sign, axis=0)).rank(axis=1, method='average')
    return wide, rk


def family_means(pt, setting, methods):
    sub = pt[(pt.setting == setting) & pt.method.isin(methods)].copy()
    sub['score'] = np.where(sub.metric == 'mae', sub['mean'] / sub['y_std'], sub['mean'])  # MAE normalised by the s.d. of the training targets
    tab = sub.pivot_table(index='method', columns='metric', values='score', aggfunc='mean')
    return tab.reindex([m for m in methods if m in tab.index])


def friedman(rk_wide):
    if rk_wide.shape[0] < 3 or rk_wide.shape[1] < 3:
        return np.nan, np.nan
    chi, p = stats.friedmanchisquare(*[rk_wide[c].values for c in rk_wide.columns])
    return float(chi), float(p)


def rel_diff(pt, setting, a='mdlm', b='mlm15'):
    """Percent change of method a relative to method b per task; positive = a is better."""
    sub = pt[pt.setting == setting].pivot(index='task', columns='method', values='mean')
    if a not in sub or b not in sub:
        return pd.Series(dtype=float)
    d = sub[[a, b]].dropna()
    out = {}
    for t, r in d.iterrows():
        out[t] = 100 * ((r[a] - r[b]) if tdc.higher_is_better(t) else (r[b] - r[a])) / abs(r[b])
    return pd.Series(out)


def fmt(m, s, bold):
    txt = f'{m:.3f}' if np.isfinite(m) else '--'
    if np.isfinite(s):
        txt += f'{{\\scriptsize$\\pm${s:.3f}}}'
    return f'\\textbf{{{txt}}}' if bold else txt


def table_full(pt, setting, methods, name, caption_note=''):
    sub = pt[pt.setting == setting]
    methods = [m for m in methods if m in set(sub.method)]
    cols = 'l' + 'r' * len(methods)
    lines = [rf'\begin{{tabular}}{{{cols}}}', r'\toprule',
             'Task (metric) & ' + ' & '.join(ALL_LABEL[m].replace('RoBERTa-', 'R-') for m in methods) + r' \\', r'\midrule']
    for t in tdc.TASK_NAMES:
        s = sub[sub.task == t].set_index('method')
        if s.empty:
            continue
        means = np.array([s.loc[m, 'mean'] if m in s.index else np.nan for m in methods])
        best = np.nanargmax(means) if tdc.higher_is_better(t) else np.nanargmin(means)
        cells = [fmt(means[i], s.loc[m, 'sd'] if m in s.index else np.nan, i == best) for i, m in enumerate(methods)]
        lines.append(f"{tdc.SHORT[t]} ({METRIC_LABEL[tdc.METRIC[t]]}{ARROW[tdc.METRIC[t]]}) & " + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    with open(os.path.join(TAB, name), 'w') as fp:
        fp.write('\n'.join(lines) + '\n')


def table_summary(summ, name):
    lines = [r'\begin{tabular}{llrrrrrr}', r'\toprule',
             r'Setting & Features / model & Mean rank & AUROC & AUPRC & Spearman & nMAE & $\chi^2$ test \\', r'\midrule']
    for setting, label in (('xgboost', 'Frozen, XGBoost'), ('linear', 'Frozen, linear'), ('finetune', 'Fine-tuned')):
        s = summ[summ.setting == setting]
        if s.empty:
            continue
        best = s['mean_rank'].min()
        for i, (_, r) in enumerate(s.iterrows()):
            f = lambda v, d=3: '--' if not np.isfinite(v) else f'{v:.{d}f}'
            rank_txt = f(r['mean_rank'], 2)
            rank_txt = f'\\textbf{{{rank_txt}}}' if r['mean_rank'] == best else rank_txt
            test = ''
            if i == 0 and np.isfinite(r['friedman_p']):
                test = rf"$\chi^2_{{{int(r['friedman_df'])}}}={r['friedman_chi2']:.1f}$, $P={r['friedman_p']:.2g}$"
            lines.append(f"{label if i == 0 else ''} & {ALL_LABEL[r['method']]} & {rank_txt} & {f(r['roc-auc'])} & {f(r['pr-auc'])} & "
                         f"{f(r['spearman'])} & {f(r['mae'])} & {test} \\\\")
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines.append(r'\end{tabular}')
    with open(os.path.join(TAB, name), 'w') as fp:
        fp.write('\n'.join(lines) + '\n')


def figure(pt, summ):
    fig = plt.figure(figsize=(7.1, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.9], wspace=0.55, hspace=0.62)
    for k, (setting, title) in enumerate((('xgboost', 'Frozen features, XGBoost'), ('finetune', 'Fine-tuned encoders'))):
        ax = fig.add_subplot(gs[k, 0])
        s = summ[summ.setting == setting].sort_values('mean_rank', ascending=False)
        ax.barh([ALL_LABEL[m] for m in s.method], s.mean_rank, color=[ALL_COLOR[m] for m in s.method], height=0.62)
        for i, v in enumerate(s.mean_rank):
            ax.text(v + 0.05, i, f'{v:.2f}', va='center', fontsize=7, color=INK2)
        ax.set_xlim(1, max(s.mean_rank.max() + 0.5, 3))
        ax.set_xlabel('Mean rank over tasks (1 = best)')
        ax.set_title(title, loc='left', fontsize=8.5)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(True, axis='x', color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.text(-0.42, 1.14, 'ab'[k], transform=ax.transAxes, fontsize=10, fontweight='bold')
    ax = fig.add_subplot(gs[:, 1])
    d = rel_diff(pt, 'finetune').sort_values()
    if not d.empty:
        ax.barh([tdc.SHORT[t] for t in d.index], d.values, color=[COLOR['mdlm'] if v > 0 else '#8f8e89' for v in d.values], height=0.7)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_xlabel('Change in test score (%); > 0: MDLM better')
        ax.set_title('Fine-tuned RoBERTa-MDLM vs MLM-15', loc='left', fontsize=8.5)
        ax.tick_params(axis='y', labelsize=6.5)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(True, axis='x', color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.text(-0.14, 1.04, 'c', transform=ax.transAxes, fontsize=10, fontweight='bold')
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, 'fig_tdc_admet.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(FIG, 'fig_tdc_admet.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    os.makedirs(TAB, exist_ok=True)
    df = load()
    pt = per_task(df)
    pt.to_csv(os.path.join(DATA, 'tdc_admet_per_task.csv'), index=False)
    coverage = pt.groupby(['setting', 'method']).task.nunique()
    print('tasks per (setting, method):\n', coverage.to_string())
    incomplete = pt[pt.n_seeds < len(tdc.SEEDS)]
    if len(incomplete):
        print(f'WARNING: {len(incomplete)} (setting, method, task) cells have fewer than {len(tdc.SEEDS)} seeds')

    summ_rows = []
    for setting, methods in (('xgboost', MODELS + REFS), ('linear', MODELS + REFS), ('finetune', MODELS)):
        wide, rk = ranks(pt, setting, methods)
        if rk.empty:
            continue
        fam = family_means(pt, setting, list(rk.columns))
        chi, p = friedman(rk)
        chi_l, p_l = friedman(rk[[m for m in MODELS if m in rk.columns]]) if setting != 'finetune' else (chi, p)
        for m in rk.columns:
            summ_rows.append({'setting': setting, 'method': m, 'mean_rank': rk[m].mean(), 'n_tasks': len(rk),
                              'wins': int((rk[m] == 1).sum()), **{k: fam.loc[m, k] if k in fam.columns else np.nan for k in
                                                                   ('roc-auc', 'pr-auc', 'spearman', 'mae')},
                              'friedman_chi2': chi, 'friedman_df': rk.shape[1] - 1, 'friedman_p': p,
                              'friedman_learned_p': p_l})
    summ = pd.DataFrame(summ_rows)
    summ.to_csv(os.path.join(DATA, 'tdc_admet_summary.csv'), index=False)

    for setting in ('xgboost', 'finetune'):
        d = rel_diff(pt, setting)
        if len(d) >= 5:
            w = stats.wilcoxon(d.values)
            print(f'{setting}: RoBERTa-MDLM vs MLM-15, {len(d)} tasks: median change {d.median():+.2f}%, '
                  f'{int((d > 0).sum())} better / {int((d < 0).sum())} worse, Wilcoxon P = {w.pvalue:.3g}')
    tests = []  # paired Wilcoxon tests over the 22 tasks, written to data/tdc_admet_tests.csv and tables/tab_tdc_tests.tex
    for setting, label in (('xgboost', 'Frozen XGBoost'), ('finetune', 'Fine-tuned')):
        d = rel_diff(pt, setting)
        if len(d) >= 5:
            tests.append({'comparison': f'RoBERTa-MDLM vs RoBERTa-MLM-15, {label}', 'n_better': int((d > 0).sum()),
                          'n_worse': int((d < 0).sum()), 'median_change_pct': d.median(), 'wilcoxon_p': stats.wilcoxon(d.values).pvalue})
    wide_x = pt[pt.setting == 'xgboost'].pivot(index='task', columns='method', values='mean')
    wide_f = pt[pt.setting == 'finetune'].pivot(index='task', columns='method', values='mean')
    for m in MODELS:
        if m in wide_x and m in wide_f:
            sg = np.array([1.0 if tdc.higher_is_better(t) else -1.0 for t in wide_f.index])
            d = pd.Series(sg * (wide_f[m] - wide_x[m]).values, index=wide_f.index).dropna()  # > 0: fine-tuning better
            rel = 100 * d / wide_x[m].reindex(d.index).abs()
            tests.append({'comparison': f'{ALL_LABEL.get(m, m)}: fine-tuned vs frozen XGBoost', 'n_better': int((d > 0).sum()),
                          'n_worse': int((d < 0).sum()), 'median_change_pct': rel.median(), 'wilcoxon_p': stats.wilcoxon(d.values).pvalue})
    if tests:
        tt = pd.DataFrame(tests)
        tt.to_csv(os.path.join(DATA, 'tdc_admet_tests.csv'), index=False)
        lines = [r'\begin{tabular}{lcccc}', r'\toprule',
                 r'Comparison (22 tasks) & Better & Worse & Median change (\%) & Wilcoxon $P$ \\', r'\midrule']
        for _, r in tt.iterrows():
            lines.append(f"{r.comparison} & {r.n_better} & {r.n_worse} & {r.median_change_pct:+.2f} & {r.wilcoxon_p:.3f} \\\\")
        lines += [r'\bottomrule', r'\end{tabular}']
        with open(os.path.join(TAB, 'tab_tdc_tests.tex'), 'w') as fp:
            fp.write('\n'.join(lines) + '\n')
        print(tt.round(3).to_string(index=False))
    table_full(pt, 'xgboost', MODELS + REFS, 'tab_tdc_xgb.tex')
    table_full(pt, 'finetune', MODELS, 'tab_tdc_ft.tex')
    table_summary(summ, 'tab_tdc_summary.tex')
    figure(pt, summ)
    print(summ[['setting', 'method', 'mean_rank', 'wins', 'roc-auc', 'pr-auc', 'spearman', 'mae', 'friedman_p']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
