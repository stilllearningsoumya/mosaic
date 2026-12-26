"""The archival density-ratio segmentation baseline, evaluated separately."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import load_prepared
from .io import safe_output, save_json, working_directory, ticks, environment, sha256, implementation_fingerprint


def run_rulsif(prepared, output):
    from .legacy import rulsif
    prepared = Path(prepared).resolve()
    output = safe_output(output,prepared)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Output is not empty: {output}')
    manifest = load_prepared(prepared)
    output.mkdir(parents=True,exist_ok=True)
    config = dict(method='rulsif', threshold_seconds=manifest['threshold_seconds'],
                  prepared_manifest_sha256=sha256(prepared/'prepared.json'),
                  implementation_sha256=implementation_fingerprint(),
                  **rulsif.configuration())
    order = {subject:[p.name for p in sorted((prepared/'lara_compute'/subject).glob('macro_*.csv'))]
             for subject in sorted(manifest['subjects'])}
    config['activity_order'] = order
    save_json(output/'configuration.json',config)
    save_json(output/'environment.json',environment())
    np.random.seed(config['seed'])
    rows = [];omitted = [];coverage = []
    with threadpool_limits(limits=1):
        for subject in order:
            folder = output/'lara_compute'/subject
            folder.mkdir(parents=True)
            for path in sorted((prepared/'lara_compute'/subject).glob('macro_*.csv')):
                (folder/path.name).symlink_to(path)
            print(f'RuLSIF: {subject}',flush=True)
            with working_directory(output):
                rulsif.calculate_imu_changes(subject,window_size=config['window_samples'])
                rulsif.check_micro_presence(subject)
            gates = pd.read_csv(folder/'change_score_log.csv').set_index('label')
            for source in sorted(folder.glob('macro_*.csv')):
                activity = source.stem.removeprefix('macro_')
                predicted = folder/f'{activity}_changedwindowed_rulsif.csv'
                pvalue = float(gates.loc[activity,'pvalue'])
                passes = bool(np.isfinite(pvalue) and pvalue < config['welch_threshold'])
                if predicted.is_file() != passes:
                    raise RuntimeError(f'Interval output disagrees with significance test: {activity}')
                coverage.append(dict(subject=subject,activity=activity,
                                     welch_pvalue=pvalue if np.isfinite(pvalue) else None,
                                     emitted_intervals=passes))
                if not predicted.is_file():
                    omitted.append(dict(subject=subject,activity=activity,
                                        reason='nonfinite_welch_pvalue' if not np.isfinite(pvalue) else 'welch_pvalue_not_below_0.05',
                                        welch_pvalue=pvalue if np.isfinite(pvalue) else None))
                    continue
                prediction = pd.read_csv(predicted)
                reference = pd.read_csv(prepared/'grnd_truth'/subject/f'{activity}.csv')
                p = ticks(prediction.end);r = ticks(reference.end)
                rows.append(dict(subject=subject,activity=activity,
                                 n_predicted_segments=len(p),n_reference_intervals=len(r),
                                 ae=abs(len(r)-len(p)),
                                 legacy_mae_seconds=float(np.abs(r[:,None]-p[None,:]).min(axis=1).mean()/1e9)))
    frame = pd.DataFrame(rows)
    frame.to_csv(output/'activity_scores.csv',index=False)
    pd.DataFrame(coverage).to_csv(output/'coverage.csv',index=False)
    result = dict(evaluated_activities=len(rows),input_activities=len(coverage),
                  omitted_activities=omitted,threshold_seconds=manifest['threshold_seconds'],
                  seed=42,window_samples=50,alpha=.01,environment=environment(),
                  by_subject={subject:dict(input_activities=len(names),
                              evaluated_activities=int((frame.subject==subject).sum())) for subject,names in order.items()},
                  note='Archival baseline: a significant Welch test gates interval emission; adjacent intervals share endpoints and the final interval ends at the last scoring window. It is evaluated separately from full-coverage KernelCPD/PELT runs.')
    save_json(output/'summary.json',result)
    artifacts = {str(p.relative_to(output)):sha256(p) for p in sorted(output.rglob('*')) if p.is_file() and not p.is_symlink()}
    save_json(output/'completion.json',dict(complete=True,input_activities=len(coverage),
                                          evaluated_activities=len(rows),artifacts=artifacts))
    print(f'Completed RuLSIF: {len(rows)}/{len(coverage)} activities emitted intervals.',flush=True)
    return result
