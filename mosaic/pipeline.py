"""Run the LARa pipeline using external prepared inputs and fresh models."""
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
import ruptures as rpt
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .data import load_prepared
from .evaluation import evaluate
from .features import training_features, transform, umap_parameters
from .io import safe_output, save_json, sha256, environment, ticks, implementation_fingerprint
from .settings import SENSOR_COLUMNS, ATTRIBUTES, MAGNITUDES


def fit_models(training, forest_seed=10):
    feature_columns = [c for c in training.columns if c.startswith('val')]
    x = training[feature_columns].to_numpy()
    models = []
    for attribute in ATTRIBUTES:
        y = training[attribute].to_numpy()
        if len(np.unique(y)) == 1:
            model = RandomForestClassifier(max_depth=100, random_state=forest_seed,
                                           n_estimators=1000, n_jobs=1, oob_score=True)
        else:
            model = make_pipeline(StandardScaler(), SVC(C=1, gamma='auto', kernel='rbf'))
        model.fit(x, y)
        models.append(model)
    return models


def segment(signal, detector='kernelcpd', penalty=50):
    if detector == 'kernelcpd':
        estimator = rpt.KernelCPD(kernel='linear', min_size=2, jump=1)
    elif detector == 'pelt':
        estimator = rpt.Pelt(model='rbf', min_size=2, jump=5)
    else:
        raise ValueError(f'Unknown detector: {detector}')
    return estimator.fit(signal).predict(pen=penalty)


def run(prepared, output, method='grp', detector='kernelcpd', penalty=50,
        projection_seed=42, forest_seed=10, models_from=None):
    if method not in ('none', 'grp', 'pca', 'umap'):
        raise ValueError(f'Unknown reduction method: {method}')
    if detector not in ('kernelcpd', 'pelt') or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError('Choose kernelcpd or pelt and a finite positive penalty.')
    # Retain the global NumPy seed used by the original research scripts,
    # in addition to the explicit estimator random_state values.
    np.random.seed(projection_seed)
    prepared = Path(prepared).resolve()
    output = safe_output(output, prepared)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Output is not empty: {output}; use a new directory.')
    manifest = load_prepared(prepared)
    output.mkdir(parents=True, exist_ok=True)
    config = dict(threshold_seconds=manifest['threshold_seconds'], method=method,
                  detector=detector, penalty=penalty, projection_seed=projection_seed,
                  forest_seed=forest_seed, prepared_manifest_sha256=sha256(prepared/'prepared.json'),
                  implementation_sha256=implementation_fingerprint())
    if method == 'umap':
        config['umap'] = dict(training=umap_parameters(projection_seed, training=True),
                             inference=umap_parameters(projection_seed),
                             reduced_training_csv_dtype='float64',
                             inference_feature_csv_roundtrip=True,
                             small_sample_fallback='first_two_magnitudes_when_fewer_than_four_segments')
    if models_from is not None:
        models_from = Path(models_from).resolve()
        source_config = json.loads((models_from/'configuration.json').read_text())
        for key in ('method','projection_seed','forest_seed','prepared_manifest_sha256'):
            if source_config[key] != config[key]:
                raise ValueError(f'Fixed-model source has different {key}.')
        if not (models_from/'completion.json').is_file():
            raise ValueError('Fixed-model source is not a completed run.')
        config['fixed_models_from'] = str(models_from)
    save_json(output/'configuration.json', config)
    save_json(output/'environment.json', environment())
    rows = []
    with threadpool_limits(limits=1):
        for entry in manifest['recordings']:
            subject, recording = entry['subject'], entry['recording']
            print(f'{recording}: {method}, {detector}, penalty={penalty}', flush=True)
            source = prepared/'lara_compute'/subject
            if models_from is None:
                training = training_features(source/f'final_training_{recording}.csv',
                                             output/'training'/subject/recording,
                                             method, projection_seed)
                if not len(training):
                    raise ValueError(f'No emitted CAU training windows for {recording}.')
                models = fit_models(training, forest_seed)
                model_file = output/'training'/subject/recording/'models.joblib'
                joblib.dump(models, model_file)
            else:
                model_file = models_from/'training'/subject/recording/'models.joblib'
                # Only load models generated locally by this pipeline, never untrusted files.
                models = joblib.load(model_file)
            for macro in sorted(source.glob(f'macro_{recording}_*.csv')):
                activity = macro.stem.removeprefix('macro_')
                target = output/'activities'/subject/activity
                target.mkdir(parents=True)
                raw = pd.read_csv(macro)
                signal = raw[list(SENSOR_COLUMNS)].to_numpy()
                started = time.perf_counter()
                ends = segment(signal, detector, penalty)
                detector_seconds = time.perf_counter()-started
                starts = [0]+ends[:-1]
                windows = pd.DataFrame(dict(start=[raw.Time.iloc[i] for i in starts],
                                            end=[raw.Time.iloc[i-1] for i in ends]))
                started = time.perf_counter()
                magnitudes = np.column_stack([(signal[:,3*j]**2+signal[:,3*j+1]**2+
                                               signal[:,3*j+2]**2)**.5 for j in range(5)])
                x = np.asarray([np.mean(magnitudes[a:b],axis=0) for a,b in zip(starts,ends)])
                feature_seconds = time.perf_counter()-started
                features = pd.concat([windows,pd.DataFrame(x,columns=MAGNITUDES)],axis=1)
                features.to_csv(target/'segment_features.csv',index=False)
                if method == 'umap':
                    # The original inference script reads *_final_test.csv.
                    # Preserve this serialization boundary before UMAP.
                    x = pd.read_csv(target/'segment_features.csv')[list(MAGNITUDES)].to_numpy()
                started = time.perf_counter()
                z = transform(x, method, projection_seed)
                y = np.column_stack([model.predict(z) for model in models]).astype(int)
                inference_seconds = feature_seconds+time.perf_counter()-started
                prediction = pd.concat([windows,pd.DataFrame(y,columns=ATTRIBUTES)],axis=1)
                prediction.to_csv(target/'predictions.csv',index=False)
                pd.DataFrame(z).to_csv(target/'reduced_features.csv',index=False)
                reference = pd.read_csv(prepared/'grnd_truth'/subject/f'{activity}.csv')
                metrics = evaluate(reference,prediction,ticks(raw.Time),ends)
                metrics.update(subject=subject,recording=recording,activity=activity,
                               detector_seconds=detector_seconds,inference_seconds=inference_seconds,
                               model_sha256=sha256(model_file))
                save_json(target/'metrics.json',metrics)
                rows.append(metrics)
    frame = pd.DataFrame([{k:v for k,v in r.items() if k!='boundary'} for r in rows])
    frame.to_csv(output/'activity_scores.csv',index=False)
    summary = dict(config, activities=len(rows), recordings=len(manifest['recordings']),
                   mean_activity_micro_f1=float(frame.semantic_f1.mean()),
                   median_activity_micro_f1=float(frame.semantic_f1.median()),
                   by_subject={s:dict(activities=len(g),mean=float(g.semantic_f1.mean()),
                                      median=float(g.semantic_f1.median()))
                               for s,g in frame.groupby('subject')})
    save_json(output/'summary.json',summary)
    artifacts = {str(p.relative_to(output)):sha256(p) for p in sorted(output.rglob('*')) if p.is_file()}
    save_json(output/'completion.json',dict(complete=True,activities=len(rows),artifacts=artifacts))
    print(f'Completed {len(rows)} activities; mean micro-F1={summary["mean_activity_micro_f1"]:.12f}',flush=True)
    return summary

