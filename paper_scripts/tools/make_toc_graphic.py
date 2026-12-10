"""Table-of-contents graphic for JCIM (8.25 x 4.45 cm): one pre-training loss -> embeddings + generation."""
import os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
os.makedirs(out, exist_ok=True)
cm = 1 / 2.54
fig = plt.figure(figsize=(8.25 * cm, 4.45 * cm), dpi=600)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 8.25); ax.set_ylim(0, 4.45); ax.axis('off')
plt.rcParams['font.family'] = ['Arial', 'Helvetica', 'DejaVu Sans']
INK, BLUE, ORANGE, GREY = '#0b0b0b', '#2a78d6', '#ec6a35', '#e9e8e4'
F = 0.74

def box(x, y, w, h, fc, ec='none', lw=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.12', fc=fc, ec=ec, lw=lw))

def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7, lw=1.0, color=INK, shrinkA=0, shrinkB=0))

def t(x, y, s, size, **kw):
    ax.text(x, y, s, ha='center', va='center', fontsize=size * F, **kw)

box(0.12, 1.25, 1.85, 1.95, GREY)
t(1.045, 2.95, 'SMILES corpus', 6.2, fontweight='bold', color=INK)
t(1.045, 2.62, '4.3 $\\times$ 10$^{8}$ molecules', 5.6, color=INK)
t(1.045, 2.05, 'CCO', 6.2, family='monospace', color=INK)
t(1.045, 1.72, 'C[M]O ... [M][M]O', 3.7, family='monospace', color=INK)
t(1.045, 1.42, 'masked at 0-100 %', 5, color=INK)
arrow(2.0, 2.2, 2.55, 2.2)
box(2.58, 1.25, 2.0, 1.95, BLUE)
t(3.58, 2.87, 'one pre-training loss', 6, color='white', fontweight='bold')
t(3.58, 2.5, 'masked diffusion (MDLM)', 5.8, color='white')
t(3.58, 1.95, 'one RoBERTa encoder', 6, color='white', fontweight='bold')
t(3.58, 1.6, 'a fixed-ratio MLM loss\ngives no generator', 4.8, color='white')
arrow(4.62, 2.65, 5.15, 3.2)
arrow(4.62, 1.8, 5.15, 1.25)
box(5.18, 2.62, 2.95, 1.25, 'white', ec=ORANGE, lw=1.1)
t(6.655, 3.58, 'Embeddings (property prediction)', 5.6, fontweight='bold', color=INK)
t(6.655, 3.22, 'ROC-AUC 0.78, on par with MLM', 5.2, color=INK)
t(6.655, 2.88, '(13 MoleculeNet tasks, frozen)', 4.8, color='#52514e')
box(5.18, 0.62, 2.95, 1.25, 'white', ec=ORANGE, lw=1.1)
t(6.655, 1.58, 'De novo molecule generation', 5.6, fontweight='bold', color=INK)
t(6.655, 1.22, '91 % valid SMILES (MLM-15: 21 %)', 5.2, color=INK)
t(6.655, 0.88, 'unique 99.98 %, FCD 1.9', 4.8, color='#52514e')
t(4.125, 0.2, 'DiffChemBERTa: change the loss, keep the features, gain a generator', 5.3, style='italic', color=INK)
for e, kw in (('png', dict(dpi=600)), ('pdf', {})):
    fig.savefig(os.path.join(out, f'toc_graphic.{e}'), **kw)
