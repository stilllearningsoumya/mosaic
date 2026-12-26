"""Published reduction and temporal aggregation protocols."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.random_projection import GaussianRandomProjection

from .io import ticks
from .settings import MAGNITUDES


def umap_parameters(seed=42, training=False):
    """Fixed source-protocol settings for the pinned UMAP 0.6.0 release."""
    return dict(n_components=2, n_neighbors=15 if training else 2,
                min_dist=0.1, spread=1.0, metric='euclidean',
                init='spectral', n_epochs=None, learning_rate=1.0,
                random_state=seed, transform_seed=42, n_jobs=1,
                compatibility_layout=True)


def transform(values, method='grp', seed=42, training=False):
    if method not in ('none','grp','pca','umap'):
        raise ValueError(f'Unknown reduction method: {method}')
    values = np.ascontiguousarray(values)
    if method == 'none':
        return values.copy()
    if method == 'grp':
        return GaussianRandomProjection(n_components=2, random_state=seed).fit_transform(values)
    if not training and len(values) < 4:
        return values[:, :2].copy()
    if method == 'pca':
        return PCA(n_components=2, random_state=seed).fit_transform(values)
    if method == 'umap':
        import umap
        return umap.UMAP(**umap_parameters(seed, training)).fit_transform(values)
    raise ValueError(f'Unknown reduction method: {method}')


def training_windows(frame):
    """Original aggregation boundaries, including omission of the trailing buffer."""
    times = ticks(frame.time)
    labels = frame.Class.to_numpy()
    start = 0
    windows = []
    for i in range(len(frame)):
        if times[i] - times[start] >= 500_000_000 or labels[i] != labels[start]:
            windows.append((start, i))
            start = i
    return windows


def training_features(raw_path, output, method='grp', seed=42):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(raw_path)
    values = raw[list(MAGNITUDES)].to_numpy()
    labels = raw.Class.to_numpy()
    starts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1]
    ends = np.r_[starts[1:], len(raw)]
    dimension = 5 if method == 'none' else 2
    # Pinned UMAP 0.6.0 returns the floating input dtype (float64 here),
    # matching the original functions in this environment.
    reduced = np.empty((len(raw), dimension), dtype=np.float64)
    for a, b in zip(starts, ends):
        reduced[a:b] = transform(values[a:b], method, seed, training=True)
    feature_columns = [f'val{i+1}' for i in range(dimension)]
    columns = feature_columns + raw.columns[5:].tolist()
    # Preserve the research implementation's CSV round trip before averaging.
    with (output / 'reduced_samples.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(columns)
        for row, metadata in zip(reduced, raw.iloc[:, 5:].itertuples(index=False, name=None)):
            writer.writerow([*row, *metadata])
    samples = pd.read_csv(output / 'reduced_samples.csv')
    windows = training_windows(samples)
    reduced = samples[feature_columns].to_numpy()
    with (output / 'training.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(columns)
        for a, b in windows:
            mean = np.mean(np.asarray(reduced[a:b].tolist()), axis=0)
            attributes = samples.iloc[a:b, dimension+2:].to_numpy().any(0).astype(int)
            writer.writerow([*mean, samples.time.iloc[a], samples.Class.iloc[a], *attributes])
    return pd.read_csv(output / 'training.csv')

