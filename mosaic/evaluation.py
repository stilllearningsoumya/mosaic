"""LARa sample-level semantic scoring and one-to-one boundary matching."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from .io import ticks
from .settings import ATTRIBUTES


def match_counts(truth, predicted, tolerance):
    if len(truth) == 0 or len(predicted) == 0:
        tp = 0
    else:
        graph = csr_matrix(np.abs(np.asarray(truth)[:, None] - np.asarray(predicted)[None, :]) <= tolerance)
        tp = int(np.sum(maximum_bipartite_matching(graph, perm_type='column') >= 0))
    return dict(tp=tp, fp=len(predicted)-tp, fn=len(truth)-tp)


def evaluate(reference, predicted, sample_ticks, ends):
    labels = predicted[list(ATTRIBUTES)].to_numpy(dtype=int)
    sample_predictions = np.repeat(labels, np.diff([0]+list(ends)), axis=0)
    if len(sample_predictions) != len(sample_ticks):
        raise ValueError('Predicted intervals do not partition the complete activity.')
    scores = []
    for i, (start, end) in enumerate(zip(ticks(reference.start), ticks(reference.end))):
        a = np.searchsorted(sample_ticks, start, side='left')
        b = np.searchsorted(sample_ticks, end, side='right')
        target = reference.iloc[i][list(ATTRIBUTES)].to_numpy(dtype=int)
        # Equal to sklearn f1_score(target, predicted, average='micro') for
        # the original one-dimensional binary attribute vectors. Includes zeros.
        scores.extend((sample_predictions[a:b] == target).mean(axis=1).tolist())
    if not scores:
        raise ValueError('No reference-covered samples.')
    reference_ends = (ticks(reference.end) - sample_ticks[0]) / 1e9
    predicted_ends = (sample_ticks[np.asarray(ends)-1] - sample_ticks[0]) / 1e9
    return dict(semantic_f1=float(np.mean(scores)), semantic_f1_std=float(np.std(scores)),
                evaluated_sample_reference_pairs=len(scores),
                n_reference_intervals=len(reference), n_predicted_segments=len(ends),
                ae=abs(len(reference)-len(ends)),
                legacy_mae_seconds=float(np.abs(reference_ends[:,None]-predicted_ends[None,:]).min(axis=1).mean()),
                boundary={str(t): match_counts(reference_ends[:-1], predicted_ends[:-1], t)
                          for t in (.5, 1., 2.)})

