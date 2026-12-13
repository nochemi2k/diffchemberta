"""Generates the LaTeX tabulars in ../tables from the CSV files in ../data.

Run:  python tools/build_tables.py
Every table is a bare `tabular` that the manuscript wraps in a `table` environment, so captions stay in template.tex.
The best value of each column (row, for the transposed generative tables) is set in bold.
"""
import os
import numpy as np
import pandas as pd
from common import *

OUT = os.path.join(HERE, '..', 'tables')
os.makedirs(OUT, exist_ok=True)


def f(v, nd=3):
    return r'\textit{n/a}' if pd.isna(v) else f'{v:.{nd}f}'


def write(name, text):
    with open(os.path.join(OUT, name), 'w') as fp:
        fp.write(text)
    print('wrote', name)


def score_table(df, tasks, higher_better, nd=3, mean_label='Mean'):
    """Learned models and (if present) the classical reference features as rows, tasks as columns plus a macro-average.
    Bold = best of all rows in the column, underline = best of the learned models when a classical feature set is better."""
    rows = [m for m in ALL if m in df.index]
    d = df.loc[rows, tasks].copy()
    d[mean_label] = d[tasks].mean(axis=1)
    pick = (lambda x: x.idxmax()) if higher_better else (lambda x: x.idxmin())
    best_all = pick(d)
    best_learned = pick(d.loc[[m for m in rows if m in MODELS]])
    cols = [TASK_LABEL[t] for t in tasks] + [mean_label]
    lines = [r'\begin{tabular}{l' + 'c' * len(tasks) + r'|c}', r'\toprule', 'Features / model & ' + ' & '.join(cols) + r' \\', r'\midrule']
    for m in rows:
        if m == REFS[0] and any(r in MODELS for r in rows):
            lines.append(r'\midrule')
        cells = []
        for c in tasks + [mean_label]:
            v = f(d.loc[m, c], nd)
            if best_all[c] == m:
                v = r'\textbf{' + v + '}'
            elif best_learned[c] == m and m in MODELS:
                v = r'\underline{' + v + '}'
            cells.append(v)
        lines.append(NAME[m] + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', '']
    return '\n'.join(lines)


# ---------------------------------------------------------------- probing / fine-tuning
px, pl = load_probe_all('xgboost'), load_probe_all('linear')
write('tab_probe_cls_xgb.tex', score_table(px, CLS, True))
write('tab_probe_reg_xgb.tex', score_table(px, REG, False))
write('tab_probe_cls_lin.tex', score_table(pl, CLS, True))
write('tab_probe_reg_lin.tex', score_table(pl, REG, False))
fc, fr = load_finetune_all()
write('tab_ft_cls.tex', score_table(fc, CLS, True))
write('tab_ft_reg.tex', score_table(fr, REG, True))

# all regression metrics: probing R2 / MAE, fine-tuning RMSE / MAE (RMSE and MAE are divided by the training-set sigma)
for kind, short in ([('xgboost', 'xgb'), ('linear', 'lin')] if os.path.isfile(os.path.join(DATA, 'best_non_linear_r2.csv')) else []):
    r2 = pd.concat([load_probe_reg(kind, 'r2'), load_classical_r2(kind)])
    write(f'tab_probe_reg_r2_{short}.tex', score_table(r2, REG, True))
    write(f'tab_probe_reg_mae_{short}.tex', score_table(load_probe_reg(kind, 'mae'), REG, False))
write('tab_ft_reg_rmse.tex', score_table(load_finetune_reg('rmse'), REG, False))
write('tab_ft_reg_mae.tex', score_table(load_finetune_reg('mae'), REG, False))

# ---------------------------------------------------------------- generative
gm, gs = load_generative()
# (column, label, higher_is_better, decimals)
MAIN = [('valid', r'Validity $\uparrow$', True, 4),
        ('unique@50000', r'Unique@50k $\uparrow$', True, 4),
        ('Novelty', r'Novelty $\uparrow$', True, 4),
        ('FCD/Test', r'FCD/Test $\downarrow$', False, 2),
        ('SNN/Test', r'SNN/Test $\uparrow$', True, 4),
        ('Frag/Test', r'Frag/Test $\uparrow$', True, 4),
        ('Scaf/Test', r'Scaf/Test $\uparrow$', True, 4),
        ('Scaf/TestSF', r'Scaf/TestSF $\uparrow$', True, 4),
        ('IntDiv', r'IntDiv$_1$ $\uparrow$', True, 4),
        ('Filters', r'Filters $\uparrow$', True, 4)]
FULL = [('valid', r'Validity $\uparrow$', True, 4),
        ('unique@1000', r'Unique@1k $\uparrow$', True, 4),
        ('unique@10000', r'Unique@10k $\uparrow$', True, 4),
        ('unique@50000', r'Unique@50k $\uparrow$', True, 4),
        ('Novelty', r'Novelty $\uparrow$', True, 4),
        ('FCD/Test', r'FCD/Test $\downarrow$', False, 2),
        ('FCD/TestSF', r'FCD/TestSF $\downarrow$', False, 2),
        ('SNN/Test', r'SNN/Test $\uparrow$', True, 4),
        ('SNN/TestSF', r'SNN/TestSF $\uparrow$', True, 4),
        ('Frag/Test', r'Frag/Test $\uparrow$', True, 4),
        ('Frag/TestSF', r'Frag/TestSF $\uparrow$', True, 4),
        ('Scaf/Test', r'Scaf/Test $\uparrow$', True, 4),
        ('Scaf/TestSF', r'Scaf/TestSF $\uparrow$', True, 4),
        ('IntDiv', r'IntDiv$_1$ $\uparrow$', True, 4),
        ('IntDiv2', r'IntDiv$_2$ $\uparrow$', True, 4),
        ('Filters', r'Filters $\uparrow$', True, 4),
        ('logP', r'logP distance $\downarrow$', False, 3),
        ('SA', r'SA distance $\downarrow$', False, 3),
        ('QED', r'QED distance $\downarrow$', False, 4),
        ('weight', r'Weight distance $\downarrow$', False, 2)]


def gen_table(spec):
    heads = ' & '.join(LABEL[m].replace('RoBERTa-', 'RoBERTa-') for m in MODELS)
    lines = [r'\begin{tabular}{l' + 'c' * len(MODELS) + '}', r'\toprule', 'Metric & ' + heads + r' \\', r'\midrule']
    for col, lab, hib, nd in spec:
        vals = gm[col]
        best = vals.idxmax() if hib else vals.idxmin()
        cells = []
        for m in MODELS:
            mean, sd = f(gm.loc[m, col], nd), f(gs.loc[m, col], nd)
            main = r'\textbf{' + mean + '}' if m == best else mean
            cells.append(main + r'{\scriptsize$\,\pm\,$' + sd + '}')
        lines.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', '']
    return '\n'.join(lines)


write('tab_gen_main.tex', gen_table(MAIN))
write('tab_gen_full.tex', gen_table(FULL))

# ---------------------------------------------------------------- checkpoint stability (DiT-MDLM, XGBoost probe)
cs = pd.read_csv(os.path.join(DATA, 'dit_checkpoint_stability.csv'), index_col=0)
steps = [c for c in cs.columns if c.startswith('step_')]
hdr = ' & '.join(f'{int(c.split("_")[1]) // 1000}k' for c in steps)
lines = [r'\begin{tabular}{lccccc|cc}', r'\toprule', 'Task & ' + hdr + r' & s.d. & Range \\', r'\midrule']
for t in CLS + REG:
    row = ' & '.join(f(cs.loc[t, c], 3) for c in steps)
    lines.append(f'{TASK_LABEL[t]} & {row} & {f(cs.loc[t, "sd"], 3)} & {f(cs.loc[t, "range"], 3)}' + r' \\')
    if t == CLS[-1]:
        lines.append(r'\midrule')
lines += [r'\bottomrule', r'\end{tabular}', '']
write('tab_ckpt.tex', '\n'.join(lines))

# ---------------------------------------------------------------- dataset overview (counts after RDKit standardisation + de-duplication)
DS = [('BBBP', 'cls', 1, 1975, 'ROC-AUC'), ('BACE', 'cls', 1, 1513, 'ROC-AUC'), ('ClinTox', 'cls', 2, 1461, 'ROC-AUC'),
      ('Tox21', 'cls', 12, 7823, 'ROC-AUC'), ('SIDER', 'cls', 27, 1427, 'ROC-AUC'), ('HIV', 'cls', 1, 41120, 'ROC-AUC'),
      ('MUV', 'cls', 17, 93087, 'ROC-AUC'), ('ESOL', 'reg', 1, 1117, 'RMSE/$\\sigma$'), ('FreeSolv', 'reg', 1, 642, 'RMSE/$\\sigma$'),
      ('Lipophilicity', 'reg', 1, 4200, 'RMSE/$\\sigma$'), ('QM7', 'reg', 1, 6836, 'RMSE/$\\sigma$'),
      ('QM8', 'reg', 16, 21722, 'RMSE/$\\sigma$'), ('QM9', 'reg', 12, 131698, 'RMSE/$\\sigma$')]
lines = [r'\begin{tabular}{llrrrr}', r'\toprule', r'Dataset & Task & Targets & Molecules & Train / val. / test & Metric \\', r'\midrule']
for n, ty, k, m, met in DS:
    # random split: train_test_split(train_size=0.8), then the remainder halved into validation / test
    ntr = m - int(np.ceil(m * 0.2))
    rest = m - ntr
    nte = int(np.ceil(rest / 2))
    nva = rest - nte
    lines.append(f'{n} & {"classification" if ty == "cls" else "regression"} & {k} & {m:,} & {ntr:,} / {nva:,} / {nte:,} & {met}' + r' \\')
    if n == 'MUV':
        lines.append(r'\midrule')
lines += [r'\bottomrule', r'\end{tabular}', '']
write('tab_datasets.tex', '\n'.join(lines))


# ---------------------------------------------------------------- headline summary (representation + generation in one table)
pxa = load_probe_all('xgboost')
fca_, fra_ = load_finetune_all()
rows = [('Frozen / XGBoost', None)]
cols = {
    'auc': pxa[CLS].mean(axis=1), 'nr': pxa[REG].mean(axis=1),
    'ftauc': fca_.mean(axis=1), 'ftr2': fra_.mean(axis=1),
    'valid': gm['valid'], 'fcd': gm['FCD/Test'], 'uniq': gm['unique@50000'],
}
spec = [('auc', True, 3), ('nr', False, 3), ('ftauc', True, 3), ('ftr2', True, 3), ('valid', True, 3), ('uniq', True, 4), ('fcd', False, 2)]
best = {k: (cols[k].dropna().idxmax() if hib else cols[k].dropna().idxmin()) for k, hib, _ in spec}
best_learned = {k: (cols[k].loc[MODELS].idxmax() if hib else cols[k].loc[MODELS].idxmin()) for k, hib, _ in spec}
lines = [r'\begin{tabular}{lcc|cc|ccc}', r'\toprule',
         r' & \multicolumn{2}{c|}{Frozen features} & \multicolumn{2}{c|}{Fine-tuned / XGBoost\textsuperscript{a}} & \multicolumn{3}{c}{Generation (MOSES)} \\',
         r'Features / model & ROC-AUC $\uparrow$ & RMSE/$\sigma$ $\downarrow$ & ROC-AUC $\uparrow$ & $R^2$ $\uparrow$ & Validity $\uparrow$ & Unique@50k $\uparrow$ & FCD $\downarrow$ \\', r'\midrule']
for m in ALL:
    if m == REFS[0]:
        lines.append(r'\midrule')
    cells = []
    for k, hib, nd in spec:
        v = cols[k].get(m, np.nan)
        if pd.isna(v):
            cells.append(r'\textit{n/a}')
            continue
        t = f(v, nd)
        if best[k] == m:
            t = r'\textbf{' + t + '}'
        elif best_learned[k] == m and m in MODELS:
            t = r'\underline{' + t + '}'
        cells.append(t)
    lines.append(NAME[m] + ' & ' + ' & '.join(cells) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}', '']
write('tab_summary.tex', '\n'.join(lines))
