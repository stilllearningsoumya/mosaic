"""Summaries of fresh experiment outputs; no stored paper scores are embedded."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .io import safe_output, save_json


def interval(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return np.quantile(finite, [.025, .975]).tolist() if len(finite) else [None, None]


def ratio(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=b != 0)


def summarize_penalties(runs, output, resamples=10000, seed=20261224):
    """Paired subject-cluster resampling with fixed trained models."""
    output = safe_output(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for folder in runs:
        folder = Path(folder)
        if not (folder/'completion.json').is_file():
            raise ValueError(f'Incomplete run: {folder}')
        config = json.loads((folder/'configuration.json').read_text())
        for path in sorted((folder/'activities').glob('*/*/metrics.json')):
            row = json.loads(path.read_text())
            boundary = row.pop('boundary')
            row.update(detector=config['detector'], penalty=config['penalty'])
            for tolerance, counts in boundary.items():
                row.update({f'{key}_{tolerance}s':value for key,value in counts.items()})
            rows.append(row)
    frame = pd.DataFrame(rows)
    subjects = sorted(frame.subject.unique())
    draws = np.random.default_rng(seed).integers(0, len(subjects), size=(resamples, len(subjects)))
    weights = np.asarray([np.bincount(d, minlength=len(subjects)) for d in draws])
    summaries = []; boundaries = []; bootstraps = {}
    expected = None
    for (detector, penalty), group in frame.groupby(['detector','penalty'], sort=True):
        keys = set(zip(group.subject, group.activity))
        if len(keys) != len(group) or (expected is not None and keys != expected):
            raise ValueError('Penalty runs must contain the same activities exactly once.')
        expected = keys
        grouped = group.groupby('subject').agg(n=('semantic_f1','size'), total=('semantic_f1','sum')).reindex(subjects)
        estimates = (weights @ grouped.total.to_numpy()) / (weights @ grouped.n.to_numpy())
        bootstraps[(detector, penalty)] = estimates
        row = dict(detector=detector, penalty=float(penalty), activities=len(group),
                   mean_semantic_f1=float(group.semantic_f1.mean()),
                   semantic_f1_ci95=interval(estimates),
                   predicted_segments=int(group.n_predicted_segments.sum()),
                   reference_intervals=int(group.n_reference_intervals.sum()),
                   mean_ae=float(group.ae.mean()),
                   mean_legacy_mae_seconds=float(group.legacy_mae_seconds.mean()),
                   detector_seconds=float(group.detector_seconds.sum()),
                   inference_seconds=float(group.inference_seconds.sum()))
        summaries.append(row)
        for tolerance in ('0.5','1.0','2.0'):
            columns = [f'{k}_{tolerance}s' for k in ('tp','fp','fn')]
            tp, fp, fn = [int(group[c].sum()) for c in columns]
            per_subject = group.groupby('subject')[columns].sum().reindex(subjects)
            bt,bf,bn = [weights @ per_subject[c].to_numpy() for c in columns]
            boundaries.append(dict(detector=detector, penalty=float(penalty),
                                   tolerance_seconds=float(tolerance), tp=tp, fp=fp, fn=fn,
                                   precision=tp/(tp+fp) if tp+fp else None,
                                   recall=tp/(tp+fn) if tp+fn else None,
                                   precision_ci95=interval(ratio(bt,bt+bf)),
                                   recall_ci95=interval(ratio(bt,bt+bn))))
    comparisons = []
    if ('kernelcpd',50) in bootstraps:
        baseline = bootstraps[('kernelcpd',50)]
        for (detector,penalty), values in bootstraps.items():
            comparisons.append(dict(detector=detector,penalty=float(penalty),
                                    difference_ci95=interval(values-baseline)))
    result = dict(summary=summaries,boundaries=boundaries,paired_comparisons=comparisons,
                  bootstrap=dict(resamples=resamples,seed=seed,unit='subject',subjects=subjects))
    frame.to_csv(output/'activity_results.csv',index=False)
    save_json(output/'summary.json',result)
    return result


def summarize_seeds(runs, output):
    output = safe_output(output)
    output.mkdir(parents=True,exist_ok=True)
    summaries = [json.loads((Path(run)/'summary.json').read_text()) for run in runs]
    rows = [dict(projection_seed=r['projection_seed'],forest_seed=r['forest_seed'],
                 activities=r['activities'],mean_activity_micro_f1=r['mean_activity_micro_f1']) for r in summaries]
    values = [r['mean_activity_micro_f1'] for r in rows]
    result = dict(runs=rows,mean=float(np.mean(values)),
                  sample_standard_deviation=float(np.std(values,ddof=1)) if len(values)>1 else None)
    save_json(output/'summary.json',result)
    return result
