"""Step 3 of 3: Pareto curves and matched-validity comparison of the five models from compare_results.csv (pandas, numpy, matplotlib).

    python generation_compare/analyze_compare.py --results generation_compare/runs/compare_results.csv --out generation_compare/out

Writes figS_compare.{pdf,png}, tab_compare_matched.tex, matched_validity.csv and prints the numbers. For every model the settings are ordered by
temperature; a metric at a target validity (default 0.80, 0.90 and 0.95) is obtained by linear interpolation between the two neighbouring settings
(NaN = the target is outside the validity range reached by the model). Only runs with the standard setting are used (gpt2_unkstart is compared separately).
"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

LABEL = {'mlm15': 'RoBERTa-MLM-15', 'mlm50': 'RoBERTa-MLM-50', 'mdlm': 'RoBERTa-MDLM', 'dit': 'DiT-MDLM', 'gpt2': 'GPT-2', 'gpt2_unkstart': 'GPT-2 ([UNK] prompt)'}
COLOR = {'mlm15': '#2a78d6', 'mlm50': '#1baf7a', 'mdlm': '#eb6834', 'dit': '#6250d6', 'gpt2': '#e87ba4', 'gpt2_unkstart': '#b0b0b0'}
METRICS = [('FCD/Test', 'FCD'), ('unique@10000', 'Unique@10k'), ('yield_unique_valid', 'Yield'), ('SNN/Test', 'SNN'), ('Scaf/Test', 'Scaf'),
           ('sec_per_1k_valid_unique', 's per 1k valid unique')]


def at_validity(df, target, col):
    d = df[['valid', col]].dropna().sort_values('valid')
    v, y = d['valid'].values, d[col].values
    if len(v) < 2 or target < v.min() or target > v.max():
        return np.nan
    return float(np.interp(target, v, y))


def at_validity_T(df, target):
    d = df[['valid', 'temperature']].dropna().sort_values('valid')
    v, T = d['valid'].values, d['temperature'].values
    return float(np.interp(target, v, T)) if len(v) >= 2 and v.min() <= target <= v.max() else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default='generation_compare/runs/compare_results.csv')
    ap.add_argument('--out', default='generation_compare/out')
    ap.add_argument('--targets', default='0.8,0.9,0.95')
    ap.add_argument('--steps', type=int, default=128, help='step count of the masked models used for the temperature curves')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df = pd.read_csv(args.results)
    df['run'] = df['run'].astype(str)
    targets = [float(x) for x in args.targets.split(',')]
    temp_df = df[(df['steps'].isna()) | (df['steps'] == args.steps)]

    rows = []
    for run in [r for r in LABEL if r in set(df['run'])]:
        d = temp_df[temp_df['run'] == run]
        for tg in targets:
            row = {'model': LABEL[run], 'target_validity': tg, 'temperature': at_validity_T(d, tg)}
            for col, short in METRICS:
                if col in d:
                    row[short] = at_validity(d, tg, col)
            rows.append(row)
    mt = pd.DataFrame(rows)
    mt.to_csv(os.path.join(args.out, 'matched_validity.csv'), index=False)
    print(mt.round(3).to_string(index=False))

    lines = [r'\begin{tabular}{llccccc}', r'\toprule', r'Validity & Model & $T$ & FCD$\downarrow$ & Unique@10k$\uparrow$ & Yield$\uparrow$ & s per 1k valid unique$\downarrow$ \\', r'\midrule']
    for tg in targets:
        sub = mt[mt['target_validity'] == tg]
        for i, (_, r) in enumerate(sub.iterrows()):
            f = lambda x, p: '--' if pd.isna(x) else f'{x:.{p}f}'
            lines.append(f"{tg:.2f} & {r['model']} & {f(r['temperature'], 2)} & {f(r.get('FCD'), 2)} & {f(r.get('Unique@10k'), 3)} & {f(r.get('Yield'), 3)} & {f(r.get('s per 1k valid unique'), 1)} \\\\")
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines.append(r'\end{tabular}')
    with open(os.path.join(args.out, 'tab_compare_matched.tex'), 'w') as fp:
        fp.write('\n'.join(lines) + '\n')

    fig, ax = plt.subplots(2, 2, figsize=(9, 6.5))
    for run in [r for r in LABEL if r in set(df['run'])]:
        d = temp_df[temp_df['run'] == run].sort_values('temperature')
        kw = dict(color=COLOR[run], marker='o', ms=3.5, lw=1.4, label=LABEL[run], ls='--' if run == 'gpt2_unkstart' else '-')
        ax[0, 0].plot(d['temperature'], d['valid'], **kw)
        if 'FCD/Test' in d:
            ax[0, 1].plot(d['valid'], d['FCD/Test'], **kw)
        if 'unique@10000' in d:
            ax[1, 0].plot(d['valid'], d['unique@10000'], **kw)
        if 'sec_per_1k_valid_unique' in d and 'FCD/Test' in d:
            ax[1, 1].plot(d['FCD/Test'], d['sec_per_1k_valid_unique'], **kw)
    for tg in targets:
        for a in (ax[0, 1], ax[1, 0]):
            a.axvline(tg, color='#cccccc', lw=0.7, zorder=0)
    ax[0, 0].set(xlabel='Temperature', ylabel='Validity')
    ax[0, 1].set(xlabel='Validity', ylabel='FCD to test set', yscale='log')
    ax[1, 0].set(xlabel='Validity', ylabel='Unique@10k (of valid)')
    ax[1, 1].set(xlabel='FCD to test set', ylabel='Sampling s per 1,000 valid unique', yscale='log', xscale='log')
    ax[0, 0].legend(frameon=False, fontsize=8)
    for a, l in zip(ax.ravel(), 'abcd'):
        a.set_title(l, loc='left', fontweight='bold')
        a.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for e in ('pdf', 'png'):
        fig.savefig(os.path.join(args.out, f'figS_compare.{e}'), dpi=200)

    if df['steps'].dropna().nunique() > 1:
        fig, a = plt.subplots(figsize=(5, 4))
        for run in [r for r in LABEL if r in set(df['run']) and r.startswith(('mlm', 'mdlm', 'dit'))]:
            d = df[(df['run'] == run) & df['steps'].notna()]
            for T, g in d.groupby('temperature'):
                g = g.sort_values('steps')
                a.plot(g['sec_per_1k_valid_unique'], g['FCD/Test'], marker='o', ms=3, lw=1, color=COLOR[run], alpha=0.8, label=f'{LABEL[run]} (T={T:g})')
        a.set(xlabel='Sampling s per 1,000 valid unique', ylabel='FCD to test set', xscale='log', yscale='log')
        a.legend(frameon=False, fontsize=6)
        fig.tight_layout()
        for e in ('pdf', 'png'):
            fig.savefig(os.path.join(args.out, f'figS_compare_steps.{e}'), dpi=200)


if __name__ == '__main__':
    main()
