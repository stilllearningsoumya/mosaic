"""Input validation, provenance, and output-folder isolation."""
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform

import pandas as pd


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def implementation_fingerprint():
    """Identify the source version used to produce or reuse a run."""
    root = Path(__file__).resolve().parent
    files = {str(p.relative_to(root)):sha256(p) for p in sorted(root.rglob('*.py'))}
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def environment():
    names = ('numpy', 'pandas', 'scipy', 'scikit-learn', 'ruptures',
             'umap-learn', 'numba', 'llvmlite', 'pynndescent', 'matplotlib', 'joblib',
             'threadpoolctl', 'densratio')
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'machine': platform.machine(),
            'packages': {name: importlib.metadata.version(name) for name in names},
            'numerical_threads': 1}


def safe_output(path, data=None):
    path = Path(path).expanduser().resolve()
    repository = Path(__file__).resolve().parents[1]
    if path == repository or repository in path.parents:
        raise ValueError('Choose an output directory outside the code repository.')
    if data is not None:
        data = Path(data).expanduser().resolve()
        if path == data or data in path.parents or path in data.parents:
            raise ValueError('Input data and output directories must not overlap.')
    return path


@contextmanager
def working_directory(path):
    before = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(before)


def ticks(values):
    return pd.to_datetime(values, format='%Y-%m-%d %H:%M:%S.%f').astype('int64').to_numpy()

