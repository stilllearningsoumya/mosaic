"""Run explicitly configured experiments without editing research scripts."""
import json
from pathlib import Path
import tomllib

from .data import prepare, load_prepared
from .io import safe_output, save_json, sha256, implementation_fingerprint
from .pipeline import run


def verify_completed(folder, expected):
    folder = Path(folder)
    config = json.loads((folder/'configuration.json').read_text())
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'Existing run {folder} has different {key}; use a new suite directory.')
    completion = json.loads((folder/'completion.json').read_text())
    if not completion.get('complete') or not completion.get('artifacts'):
        raise ValueError(f'Existing run lacks a complete artifact manifest: {folder}')
    for relative, digest in completion['artifacts'].items():
        path = (folder/relative).resolve()
        if not path.is_relative_to(folder.resolve()) or sha256(path) != digest:
            raise ValueError(f'Existing run artifact changed: {folder}/{relative}')


def verify_arm_completed(folder, runs, resamples, seed):
    """Reject stale diagnostic implementations as well as changed outputs."""
    from .probe import PROTOCOL
    folder=Path(folder)
    completion=json.loads((folder/'completion.json').read_text())
    required={'summary.json','predictions.csv'}
    if not completion.get('complete') or set(completion.get('files',{}))!=required:
        raise ValueError('Existing arm analysis lacks a complete artifact manifest.')
    for name,digest in completion['files'].items():
        if sha256(folder/name)!=digest:
            raise ValueError('Existing arm analysis artifact changed.')
    summary=json.loads((folder/'summary.json').read_text())
    expected={m:sha256(Path(run)/'completion.json') for m,run in runs.items()}
    if (summary.get('input_manifests')!=expected or summary.get('resamples')!=resamples
            or summary.get('bootstrap_seed')!=seed or summary.get('protocol')!=PROTOCOL
            or summary.get('implementation_sha256')!=implementation_fingerprint()):
        raise ValueError('Existing arm analysis used different inputs, settings or code; use a new suite directory.')


def run_suite(data, output, config, experiments):
    data = Path(data).expanduser().resolve()
    output = safe_output(output, data)
    config = Path(config).resolve()
    settings = tomllib.loads(config.read_text())
    output.mkdir(parents=True,exist_ok=True)
    configuration = output/'suite_configuration.json'
    if configuration.exists() and json.loads(configuration.read_text()) != settings:
        raise ValueError('This suite directory uses a different configuration; choose a new directory.')
    save_json(configuration,settings)
    wanted = set(experiments)
    if 'all' in wanted:
        wanted = {'main','thresholds','seeds','penalties','representations','arm'}
    prepared = {}

    def inputs(threshold):
        if threshold not in prepared:
            folder = output/f'prepared_t{threshold:g}'
            if (folder/'prepared.json').is_file():
                manifest = load_prepared(folder)
                if manifest['threshold_seconds'] != threshold:
                    raise ValueError(f'Existing split has a different threshold: {folder}')
                # Check that reuse refers to the same external dataset files.
                for row in manifest['recordings']:
                    for key in ('sensor','labels'):
                        path = Path(row[key]).resolve()
                        if not path.is_relative_to(data) or sha256(path) != row[key+'_sha256']:
                            raise ValueError(f'Existing split uses different source data: {path}')
            else:
                prepare(data,folder,threshold)
            prepared[threshold] = folder
        return prepared[threshold]

    def experiment(name, threshold=None, method=None, detector=None, penalty=None,
                   projection_seed=None, forest_seed=None, models_from=None):
        threshold = settings['main_threshold'] if threshold is None else threshold
        source = inputs(threshold)
        method = settings['main_method'] if method is None else method
        detector = settings['main_detector'] if detector is None else detector
        penalty = settings['main_penalty'] if penalty is None else penalty
        projection_seed = settings['projection_seed'] if projection_seed is None else projection_seed
        forest_seed = settings['forest_seed'] if forest_seed is None else forest_seed
        folder = output/name
        expected = dict(threshold_seconds=threshold,method=method,detector=detector,
                        penalty=penalty,projection_seed=projection_seed,forest_seed=forest_seed,
                        prepared_manifest_sha256=sha256(source/'prepared.json'),
                        implementation_sha256=implementation_fingerprint())
        if models_from is not None:
            expected['fixed_models_from'] = str(models_from.resolve())
        if (folder/'completion.json').is_file():
            verify_completed(folder,expected)
            print(f'Reusing verified run: {name}',flush=True)
        else:
            run(source,folder,method,detector,penalty,projection_seed,forest_seed,models_from)
        return folder

    main = experiment('main')
    completed = {'main':str(main)}
    if 'thresholds' in wanted:
        completed['thresholds'] = []
        for threshold in settings['thresholds']:
            folder = main if threshold==settings['main_threshold'] else experiment(f'thresholds/t{threshold:g}',threshold=threshold)
            completed['thresholds'].append(str(folder))
    if 'seeds' in wanted:
        from .analysis import summarize_seeds
        folders = [experiment(f'seeds/seed_{seed}',projection_seed=seed,forest_seed=seed)
                   for seed in settings['seed_runs']]
        summarize_seeds(folders,output/'analysis/seeds')
        completed['seeds'] = list(map(str,folders))
    if 'penalties' in wanted:
        from .analysis import summarize_penalties
        folders = []
        for detector in settings['detectors']:
            for penalty in settings['penalties']:
                folder = main if (detector,penalty)==(settings['main_detector'],settings['main_penalty']) else experiment(
                    f'penalties/{detector}_{penalty:g}',detector=detector,penalty=penalty,models_from=main)
                folders.append(folder)
        summarize_penalties(folders,output/'analysis/penalties',settings['bootstrap_resamples'],settings['penalty_bootstrap_seed'])
        completed['penalties'] = list(map(str,folders))
    if wanted & {'representations','arm'}:
        representations = {method:main if method==settings['main_method'] else experiment(f'representations/{method}',method=method)
                           for method in settings['reductions']}
        completed['representations'] = {k:str(v) for k,v in representations.items()}
        if 'arm' in wanted:
            from .probe import run_probe
            probe_output = output/'analysis/arm'
            if (probe_output/'completion.json').is_file():
                verify_arm_completed(probe_output,representations,settings['bootstrap_resamples'],
                                     settings['arm_bootstrap_seed'])
                print('Reusing verified arm analysis',flush=True)
            else:
                run_probe(inputs(settings['main_threshold']),representations,probe_output,
                          settings['bootstrap_resamples'],settings['arm_bootstrap_seed'])
            completed['arm'] = str(probe_output)
    index = output/'suite_index.json'
    previous = json.loads(index.read_text()) if index.exists() else {}
    previous.update(completed)
    save_json(index,previous)
    print(f'Suite outputs: {output}',flush=True)
    return previous
