"""RDKit property utilities used for property-conditional generation and its evaluation.

Properties are computed from the SMILES string with RDKit; invalid SMILES give NaN.
    logp : Crippen logP        (rdkit.Chem.Crippen.MolLogP)
    qed  : QED                 (rdkit.Chem.QED.qed)
    mw   : molecular weight    (rdkit.Chem.Descriptors.MolWt)
"""
import json
import typing
from multiprocessing import Pool

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, QED

RDLogger.DisableLog('rdApp.*')

PROPERTY_FUNCS = {
    'logp': Crippen.MolLogP,
    'qed': QED.qed,
    'mw': Descriptors.MolWt,
}


def _one(smiles: str, names: typing.Sequence[str]) -> typing.List[float]:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return [float('nan')] * len(names)
    out = []
    for n in names:
        try:
            out.append(float(PROPERTY_FUNCS[n](mol)))
        except Exception:
            out.append(float('nan'))
    return out


def _chunk(args):
    smiles, names = args
    return [_one(s, names) for s in smiles]


def compute_properties(
    smiles: typing.Sequence[str],
    names: typing.Sequence[str],
    n_jobs: int = 1,
    chunk_size: int = 2000,
) -> np.ndarray:
    """Returns an array of shape (len(smiles), len(names)); NaN for invalid SMILES."""
    for n in names:
        if n not in PROPERTY_FUNCS:
            raise ValueError(f'unknown property {n!r}; available: {sorted(PROPERTY_FUNCS)}')
    smiles = list(smiles)
    if n_jobs <= 1 or len(smiles) < 2 * chunk_size:
        return np.asarray(_chunk((smiles, names)), dtype=np.float64).reshape(len(smiles), len(names))
    chunks = [(smiles[i:i + chunk_size], names) for i in range(0, len(smiles), chunk_size)]
    with Pool(n_jobs) as pool:
        parts = pool.map(_chunk, chunks)
    return np.asarray([row for part in parts for row in part], dtype=np.float64).reshape(len(smiles), len(names))


class PropertyScaler:
    """Per-property z-score normalisation, fitted on the training properties and stored next to the checkpoint."""

    def __init__(self, names: typing.Sequence[str], mean: typing.Sequence[float], std: typing.Sequence[float]):
        self.names = list(names)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)

    @classmethod
    def fit(cls, names, values: np.ndarray) -> 'PropertyScaler':
        ok = np.isfinite(values).all(axis=1)
        return cls(names, values[ok].mean(axis=0), values[ok].std(axis=0) + 1e-8)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - self.mean) / self.std

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=np.float64) * self.std + self.mean

    def to_dict(self) -> dict:
        return {'names': self.names, 'mean': self.mean.tolist(), 'std': self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> 'PropertyScaler':
        return cls(d['names'], d['mean'], d['std'])

    def save(self, path: str) -> None:
        with open(path, 'w') as fp:
            json.dump(self.to_dict(), fp, indent=2)

    @classmethod
    def load(cls, path: str) -> 'PropertyScaler':
        with open(path) as fp:
            return cls.from_dict(json.load(fp))


def target_grid(values: np.ndarray, quantiles=(0.1, 0.3, 0.5, 0.7, 0.9)) -> np.ndarray:
    """Target values at the given quantiles of the (finite) training distribution, one column per property."""
    ok = np.isfinite(values).all(axis=1)
    return np.quantile(values[ok], quantiles, axis=0)
