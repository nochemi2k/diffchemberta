"""Metrics for property-conditional generation and for scaffold-constrained infilling (RDKit only)."""
import typing

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from diffchemberta.properties import compute_properties

RDLogger.DisableLog('rdApp.*')


def parse(smiles: str):
    """RDKit molecule or None. A string with whitespace is invalid: RDKit would silently parse only the part before the space
    (a truncated molecule), which happens when a model emits a SentencePiece word-start piece inside a sequence."""
    if not smiles or any(c.isspace() for c in smiles):
        return None
    return Chem.MolFromSmiles(smiles)


def canonical(smiles: str) -> typing.Optional[str]:
    mol = parse(smiles)
    return None if mol is None else Chem.MolToSmiles(mol)


def canonical_set(smiles: typing.Iterable[str], n_jobs: int = 1, chunk: int = 20000) -> set:
    """Set of canonical SMILES (novelty reference); parallel over chunks."""
    smiles = list(smiles)
    if n_jobs <= 1 or len(smiles) < 2 * chunk:
        return {c for c in map(canonical, smiles) if c is not None}
    from multiprocessing import Pool
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    with Pool(n_jobs) as pool:
        return {c for out in pool.map(_canon_chunk, parts) for c in out if c is not None}


def _canon_chunk(chunk):
    return [canonical(s) for s in chunk]


_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _fp(mol):
    return _GEN.GetFingerprint(mol)


def _fps(smiles_list):
    fps = []
    for s in smiles_list:
        m = parse(s)
        if m is not None:
            fps.append(_fp(m))
    return fps


def internal_diversity(smiles_valid: typing.Sequence[str]) -> float:
    """IntDiv_1 = 1 - mean pairwise Tanimoto similarity of Morgan(2, 2048) fingerprints (MOSES definition)."""
    fps = _fps(smiles_valid)
    if len(fps) < 2:
        return float('nan')
    total = 0.0
    for i in range(1, len(fps)):
        total += sum(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))
    n_pairs = len(fps) * (len(fps) - 1) / 2
    return float(1.0 - total / n_pairs)


def distribution_metrics(samples: typing.Sequence[str], train_canonical: typing.Optional[set] = None) -> dict:
    """validity over all samples; uniqueness and novelty over valid canonical SMILES; IntDiv_1 over unique valid."""
    can = [canonical(s) for s in samples]
    valid = [c for c in can if c is not None]
    uniq = list(dict.fromkeys(valid))
    out = {
        'n': len(samples),
        'validity': len(valid) / max(len(samples), 1),
        'uniqueness': len(uniq) / max(len(valid), 1),
        'intdiv1': internal_diversity(uniq) if len(uniq) > 1 else float('nan'),
    }
    if train_canonical is not None:
        out['novelty'] = sum(c not in train_canonical for c in uniq) / max(len(uniq), 1)
    return out


def controllability(samples: typing.Sequence[str], names: typing.Sequence[str], targets: typing.Sequence[float]) -> dict:
    """Achieved properties of the valid samples against the requested ones (one target vector for the whole batch)."""
    can = [canonical(s) for s in samples]
    valid = [c for c in can if c is not None]
    out = {}
    vals = compute_properties(valid, names) if valid else np.full((0, len(names)), np.nan)
    for k, n in enumerate(names):
        out[f'{n}_target'] = float(targets[k])
        if len(valid):
            out[f'{n}_mean'] = float(np.nanmean(vals[:, k]))
            out[f'{n}_std'] = float(np.nanstd(vals[:, k]))
            out[f'{n}_mae'] = float(np.nanmean(np.abs(vals[:, k] - targets[k])))
        else:
            out[f'{n}_mean'] = out[f'{n}_std'] = out[f'{n}_mae'] = float('nan')
    return out


def scaffold_of(smiles: str) -> typing.Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        return None
    return scaf or None


def infill_metrics(
    outputs: typing.Sequence[str],
    fragment_smiles: str,
    source_smiles: typing.Optional[str] = None,
) -> dict:
    """Constraint satisfaction of the molecules generated around a fixed fragment.

    retained : valid and the fragment is a substructure of the molecule (atoms/bonds match, substituents allowed)
    strict   : valid and the Murcko scaffold of the molecule equals the canonical fragment (only side chains were generated)
    """
    query = Chem.MolFromSmiles(fragment_smiles)
    frag_can = Chem.MolToSmiles(query) if query is not None else None
    src_fp = None
    if source_smiles:
        sm = Chem.MolFromSmiles(source_smiles)
        if sm is not None:
            src_fp = _fp(sm)
    n = len(outputs)
    n_frag = query.GetNumHeavyAtoms() if query is not None else 0
    valid = retained = strict = same_as_source = decorated = strict_dec = 0
    dec_set = set()
    sims = []
    uniq = set()
    for s in outputs:
        mol = parse(s)
        if mol is None:
            continue
        valid += 1
        can = Chem.MolToSmiles(mol)
        if query is not None and mol.HasSubstructMatch(query):
            retained += 1
            uniq.add(can)
            is_strict = scaffold_of(can) == frag_can
            if is_strict:
                strict += 1
            if mol.GetNumHeavyAtoms() > n_frag:        # the model added atoms: returning the bare fragment does not count
                decorated += 1
                dec_set.add(can)
                strict_dec += int(is_strict)
        if source_smiles and can == canonical(source_smiles):
            same_as_source += 1
        if src_fp is not None:
            sims.append(DataStructs.TanimotoSimilarity(src_fp, _fp(mol)))
    return {
        'n': n,
        'validity': valid / max(n, 1),
        'retained': retained / max(n, 1),                    # unconditional on validity: the fraction of ALL samples that satisfy the constraint
        'strict': strict / max(n, 1),
        'unique_retained': len(uniq) / max(retained, 1),
        'decorated': decorated / max(n, 1),                  # constraint satisfied AND atoms were added (the meaningful success rate)
        'strict_decorated': strict_dec / max(n, 1),
        'unique_decorated': len(dec_set) / max(decorated, 1),
        'same_as_source': same_as_source / max(n, 1),
        'sim_to_source': float(np.mean(sims)) if sims else float('nan'),
    }


# ------------------------------------------------------------------------------------------------------ summaries
def _rank_corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan'), float('nan')
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(x, y)[0, 1]), float(np.corrcoef(rx, ry)[0, 1])


def summarize_cfg(df):
    """Per (condition, scale): mean metrics over targets plus MAE / Pearson / Spearman of requested vs achieved mean (eval_cfg.py)."""
    import pandas as pd
    out = []
    for (cond, w), g in df[df.condition != 'none'].groupby(['condition', 'scale']):
        row = {'condition': cond, 'scale': w, 'validity': g.validity.mean(), 'uniqueness': g.uniqueness.mean(), 'intdiv1': g.intdiv1.mean()}
        if 'novelty' in g:
            row['novelty'] = g.novelty.mean()
        for n in cond.split(','):
            row[f'{n}_mae'] = g[f'{n}_mae'].mean()
            row[f'{n}_pearson'], row[f'{n}_spearman'] = _rank_corr(g[f'{n}_target'].values, g[f'{n}_mean'].values)
        out.append(row)
    return pd.DataFrame(out)


def summarize_guidance(df, prop):
    import pandas as pd
    summ = df.groupby('scale')[['validity', 'uniqueness', 'intdiv1', f'{prop}_mae']].mean().reset_index()
    summ['pearson'] = [_rank_corr(g['target'].values, g[f'{prop}_mean'].values)[0] for _, g in df.groupby('scale')]
    return summ
