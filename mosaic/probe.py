"""Diagnostic linear decoding of exclusive left/right arm involvement."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import load_prepared
from .features import training_windows, umap_parameters
from .io import safe_output, save_json, ticks, sha256, environment, implementation_fingerprint
from .settings import MAGNITUDES

METHODS=('none','grp','pca','umap')
PROTOCOL='arm-diagnostic-isolated-v2'


def diagnostic_reduction(values, method, training=False):
    """Reproduce the diagnostic's direct, in-memory PCA/UMAP fits.

    This analysis averages reduced samples directly, whereas the semantic
    pipeline saves and reloads them. Preserve the source array layout and
    aggregation order used for the diagnostic in Fig. 12.
    """
    if not training and len(values)<4:
        return values[:,:2]
    if method=='pca':
        return PCA(n_components=2,random_state=42).fit_transform(values)
    if method=='umap':
        import umap
        return umap.UMAP(**umap_parameters(42,training)).fit_transform(values)
    raise ValueError(f'Unsupported diagnostic reduction: {method}')


def states(frame):
    return frame['III-B_Left'].to_numpy(int)+2*frame['III-A_Right'].to_numpy(int)


def summarize(rows):
    truth=[r['truth'] for r in rows]
    result={'windows':len(rows),'left':truth.count(0),'right':truth.count(1)}
    for method in METHODS:
        matrix=confusion_matrix(truth,[r[method] for r in rows],labels=[0,1])
        denominators=matrix.sum(axis=1)
        recalls=np.divide(matrix.diagonal(),denominators,
                          out=np.full(2,np.nan),where=denominators!=0)
        result[method]={'balanced_accuracy':float(recalls.mean()) if np.isfinite(recalls).all() else None,
                        'confusion_matrix':matrix.tolist()}
    return result


def run_probe(prepared, runs, output, resamples=10000, seed=20261205):
    """Run the standalone diagnostic independently of earlier suite fits."""
    command=[sys.executable,'-m','mosaic','probe','--prepared',str(Path(prepared).resolve()),
             '--output',str(Path(output).resolve()),'--resamples',str(resamples),
             '--bootstrap-seed',str(seed)]
    for method in METHODS:
        command.extend(['--'+method,str(Path(runs[method]).resolve())])
    subprocess.run(command,cwd=Path(__file__).resolve().parents[1],check=True)
    return json.loads((Path(output)/'summary.json').read_text())


def _compute_probe(prepared, runs, output, resamples=10000, seed=20261205):
    """Standalone CLI worker. The suite calls run_probe for process isolation."""
    from .suite import verify_completed
    prepared=Path(prepared).resolve()
    output=safe_output(output,prepared)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Output is not empty: {output}')
    manifest=load_prepared(prepared)
    if resamples < 1:
        raise ValueError('Bootstrap resamples must be positive.')
    runs={k:Path(v).resolve() for k,v in runs.items()}
    for method in METHODS:
        if not (runs[method]/'completion.json').is_file():
            raise ValueError(f'Incomplete {method} source run.')
        config=json.loads((runs[method]/'configuration.json').read_text())
        if config['method']!=method or config['prepared_manifest_sha256']!=sha256(prepared/'prepared.json'):
            raise ValueError(f'{method} uses different prepared inputs or representation.')
        if (config['detector'],config['penalty'],config['projection_seed']) != ('kernelcpd',50,42):
            raise ValueError('Arm diagnostic requires KernelCPD penalty 50 and projection seed 42.')
        verify_completed(runs[method],config)
    rows=[];excluded=[];eligible=[]
    fallback_windows=0;training_blocks=0;evaluated_activities=0;fallback_activities=0
    with threadpool_limits(limits=1):
        for entry in manifest['recordings']:
            subject,recording=entry['subject'],entry['recording']
            source=prepared/'lara_compute'/subject
            raw=pd.read_csv(source/f'final_training_{recording}.csv')
            windows=training_windows(raw)
            training=pd.read_csv(runs['grp']/'training'/subject/recording/'training.csv')
            if len(training)!=len(windows):
                raise ValueError('Representation training windows do not align.')
            features={method:[] for method in METHODS}
            y=[];selected=[]
            for index,(a,b) in enumerate(windows):
                sample=raw.iloc[a:b]
                state=np.unique(states(sample))
                if len(state)!=1 or state[0] not in (1,2):
                    continue
                if sample['III-C_NoArms'].any():
                    raise ValueError('Exclusive arm labels conflict with NoArms.')
                features['none'].append(sample[list(MAGNITUDES)].mean().to_numpy())
                features['grp'].append(training.iloc[index][['val1','val2']].to_numpy(float))
                selected.append(list(range(a,b)))
                y.append(0 if state[0]==1 else 1)
            if len(set(y))<2:
                excluded.append(recording)
                continue
            # Fig. 12 fits PCA/UMAP on contiguous CAU blocks, then averages
            # directly in memory. Do not substitute cached semantic features.
            values=raw[list(MAGNITUDES)].to_numpy()
            labels=raw.Class.to_numpy()
            bounds=np.r_[0,np.flatnonzero(labels[1:]!=labels[:-1])+1,len(raw)]
            reduced={method:np.empty((len(raw),2)) for method in ('pca','umap')}
            for a,b in zip(bounds[:-1],bounds[1:]):
                for method in reduced:
                    reduced[method][a:b]=diagnostic_reduction(values[a:b],method,training=True)
                training_blocks+=1
            for group in selected:
                for method in reduced:
                    features[method].append(reduced[method][group].mean(axis=0))
            models={}
            for method in METHODS:
                model=make_pipeline(StandardScaler(),LogisticRegression(
                    C=1,class_weight='balanced',solver='lbfgs',max_iter=2000,random_state=42))
                model.fit(features[method],y)
                if model[-1].n_iter_.max()>=2000:
                    raise RuntimeError('Arm probe failed to converge.')
                models[method]=model
            eligible.append(dict(recording=recording,subject=subject,
                                 training_left=y.count(0),training_right=y.count(1)))
            for macro in sorted(source.glob(f'macro_{recording}_*.csv')):
                activity=macro.stem.removeprefix('macro_')
                sensor=pd.read_csv(macro)
                sample_ticks=ticks(sensor.Time)
                base=runs['grp']/'activities'/subject/activity
                segment_features=pd.read_csv(base/'segment_features.csv')
                reduced={'grp':pd.read_csv(base/'reduced_features.csv').to_numpy()}
                for method in ('pca','umap'):
                    other=pd.read_csv(runs[method]/'activities'/subject/activity/'segment_features.csv')
                    pd.testing.assert_frame_equal(segment_features,other,check_exact=True)
                selected_segments=[]
                for i,segment in segment_features.iterrows():
                    start=pd.Timestamp(segment.start).value;end=pd.Timestamp(segment.end).value
                    a=np.searchsorted(sample_ticks,start,'left');b=np.searchsorted(sample_ticks,end,'right')
                    state=np.unique(states(sensor.iloc[a:b]))
                    if len(state)!=1 or state[0] not in (1,2):
                        continue
                    selected_segments.append((i,segment,int(state[0])))
                if not selected_segments:
                    continue
                values=segment_features[list(MAGNITUDES)].to_numpy()
                for method in ('pca','umap'):
                    reduced[method]=diagnostic_reduction(values,method)
                evaluated_activities+=1
                fallback_activities+=int(len(values)<4)
                for i,segment,state in selected_segments:
                    row=dict(subject=subject,recording=recording,activity=activity,
                             start=segment.start,end=segment.end,truth=0 if state==1 else 1)
                    x=segment[list(MAGNITUDES)].to_numpy(float).reshape(1,-1)
                    row['none']=int(models['none'].predict(x)[0])
                    for method in ('grp','pca','umap'):
                        row[method]=int(models[method].predict(reduced[method][i:i+1])[0])
                    row['pca_umap_fallback']=len(segment_features)<4
                    fallback_windows+=int(row['pca_umap_fallback'])
                    rows.append(row)
            print(f'Arm probe: {recording}',flush=True)
    subjects=sorted({r['subject'] for r in rows})
    overall=summarize(rows)
    by_subject={s:summarize([r for r in rows if r['subject']==s]) for s in subjects}
    draws=np.random.default_rng(seed).integers(0,len(subjects),size=(resamples,len(subjects)))
    intervals={}
    for method in METHODS:
        matrices=np.asarray([by_subject[s][method]['confusion_matrix'] for s in subjects])
        sampled=matrices[draws].sum(axis=1)
        values=.5*(sampled[:,0,0]/sampled[:,0,:].sum(axis=1)+sampled[:,1,1]/sampled[:,1,:].sum(axis=1))
        intervals[method]={'balanced_accuracy':overall[method]['balanced_accuracy'],
                           'ci95_percentile':np.quantile(values,[.025,.975]).tolist()}
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(output/'predictions.csv',index=False)
    report=dict(overall=overall,by_subject=by_subject,bootstrap=intervals,
                resamples=resamples,bootstrap_seed=seed,eligible_recordings=eligible,
                excluded_recordings=excluded,fallback_diagnostic_windows=fallback_windows,
                training_blocks=training_blocks,evaluated_activities=evaluated_activities,
                fallback_activities=fallback_activities,protocol=PROTOCOL,
                execution='standalone_python_process',
                implementation_sha256=implementation_fingerprint(),environment=environment(),
                reduction_settings=dict(pca=dict(n_components=2,random_state=42),
                                        umap_training=umap_parameters(42,True),
                                        umap_inference=umap_parameters(42)),
                classifier_settings=dict(C=1,class_weight='balanced',solver='lbfgs',
                                         max_iter=2000,random_state=42,standardize=True),
                interpretation='Recording-specific linear diagnostic on exclusive-arm windows; fixed-model paired subject bootstrap, not sensor selection or unseen-subject validation.')
    report['input_manifests']={m:sha256(runs[m]/'completion.json') for m in METHODS}
    save_json(output/'summary.json',report)
    save_json(output/'completion.json',dict(complete=True,files={
        name:sha256(output/name) for name in ('summary.json','predictions.csv')}))
    return report

