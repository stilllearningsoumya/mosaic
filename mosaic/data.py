"""Prepare the paper's within-recording LARa train/test partitions.

Original timestamp comparisons, final-record handling and CSV serialization
are retained by the preprocessing modules; the raw dataset is never modified.
"""
from pathlib import Path
import json

import pandas as pd

from .io import safe_output, save_json, sha256, working_directory
from .settings import SUBJECTS, SCENARIOS, SENSOR_COLUMNS, ATTRIBUTES, PAPER_RECORDINGS
from .legacy import detect_long_activities as split
from .legacy import create_grnd_truth as references
from .legacy import generate_train_test_magnitude as magnitudes


def select_recordings(data, subjects=SUBJECTS):
    data = Path(data).expanduser().resolve()
    if not data.is_dir():
        raise ValueError(f'Dataset directory not found: {data}')
    selected = []
    for subject in subjects:
        for scenario in SCENARIOS:
            expected = [r for r in PAPER_RECORDINGS if r.startswith(f'{scenario}_{subject}_')]
            if not expected:
                continue
            candidates = sorted(p for p in data.rglob(f'{scenario}_{subject}_R*.csv')
                                if not p.stem.endswith('_labels'))
            if not candidates:
                raise ValueError(f'Missing paper recording: {expected[0]}')
            names = [p.name for p in candidates]
            if len(names) != len(set(names)):
                raise ValueError(f'Duplicate recordings under {data}: {scenario}/{subject}')
            lengths = [len(pd.read_csv(p, usecols=['Time'])) for p in candidates]
            maximum = max(lengths)
            longest = [p for p, n in zip(candidates, lengths) if n == maximum]
            chosen = [p for p in longest if p.stem == expected[0]]
            if len(chosen) != 1:
                raise ValueError(f'Paper recording {expected[0]} is absent or is not a longest recording in this dataset version.')
            sensor = chosen[0]
            labels = sensor.with_name(sensor.stem + '_labels.csv')
            if not labels.is_file():
                raise ValueError(f'Missing dataset-supplied labels: {labels}')
            header = pd.read_csv(sensor, nrows=0).columns
            if not set(SENSOR_COLUMNS).issubset(header):
                raise ValueError(f'Missing accelerometer columns: {sensor}')
            annotation = pd.read_csv(labels)
            if len(annotation) != maximum or not {'Class', *ATTRIBUTES}.issubset(annotation.columns):
                raise ValueError(f'Label shape or columns do not match: {labels}')
            selected.append(dict(subject=subject, scenario=scenario, recording=sensor.stem,
                                 samples=maximum, sensor=str(sensor), labels=str(labels),
                                 sensor_sha256=sha256(sensor), labels_sha256=sha256(labels)))
    missing = set(subjects) - {r['subject'] for r in selected}
    if missing:
        raise ValueError(f'No recordings found for subjects: {sorted(missing)}')
    return selected


def prepare(data, output, threshold=5.0, subjects=SUBJECTS):
    if threshold <= 0 or not float('-inf') < threshold < float('inf'):
        raise ValueError('Threshold must be a finite positive duration in seconds.')
    output = safe_output(output, data)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Output is not empty: {output}; use a new directory.')
    selected = select_recordings(data, subjects)
    output.mkdir(parents=True, exist_ok=True)
    for subject in subjects:
        for folder in ('lara', 'lara_compute', 'grnd_truth'):
            (output / folder / subject).mkdir(parents=True)
    # Links point to the external public dataset, never into the code repository.
    for entry in selected:
        for key in ('sensor', 'labels'):
            source = Path(entry[key])
            (output / 'lara' / entry['subject'] / source.name).symlink_to(source)
    with working_directory(output):
        for subject in subjects:
            print(f'Preparing {subject}, T={threshold:g}s', flush=True)
            split.detect_long_activities(subject, threshold=threshold)
            references.create_grnd_truth(subject)
            magnitudes.generate_train_file(subject)
    files = {}
    for directory in ('lara_compute', 'grnd_truth'):
        for path in sorted((output / directory).rglob('*.csv')):
            files[str(path.relative_to(output))] = sha256(path)
    report = dict(threshold_seconds=threshold, subjects=list(subjects), recordings=selected,
                  activities=sum(1 for _ in (output / 'lara_compute').rglob('macro_*.csv')),
                  files=files)
    save_json(output / 'prepared.json', report)
    return output


def load_prepared(path):
    path = Path(path).resolve()
    manifest = json.loads((path / 'prepared.json').read_text())
    if not manifest['files'] or not manifest['recordings']:
        raise ValueError('The prepared manifest contains no input files or recordings.')
    for relative, digest in manifest['files'].items():
        if not (path / relative).resolve().is_relative_to(path):
            raise ValueError(f'Prepared manifest path escapes its directory: {relative}')
        if sha256(path / relative) != digest:
            raise ValueError(f'Prepared input changed: {relative}')
    return manifest

