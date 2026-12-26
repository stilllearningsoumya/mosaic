"""Draw figures exclusively from completed local runs."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .io import safe_output

COLORS = ['#0072B2','#009E73','#E69F00','#CC79A7']


def plot_arm(report, output):
    """Fig. 12, drawn from newly computed diagnostic estimates and intervals."""
    output=Path(output)
    methods=['none','grp','pca','umap']
    values=np.array([report['bootstrap'][m]['balanced_accuracy'] for m in methods])*100
    ci=np.array([report['bootstrap'][m]['ci95_percentile'] for m in methods])*100
    # Keep this figure's manuscript template independent of other suite plots.
    with plt.rc_context(rc=plt.rcParamsDefault):
        plt.rcParams.update({'font.size':12,'axes.labelweight':'bold','axes.labelsize':14,
                             'pdf.fonttype':42,'ps.fonttype':42})
        fig,ax=plt.subplots(figsize=(7.2,4.5));x=np.arange(4)
        ax.bar(x,values,color=['#E69F00','#56B4E9','#009E73','#F0E442'],edgecolor='black',width=.63)
        ax.errorbar(x,values,yerr=[values-ci[:,0],ci[:,1]-values],fmt='none',
                    ecolor='black',capsize=5,linewidth=1.5)
        ax.axhline(50,color='#555555',linestyle='--',linewidth=1.3,label='50% reference')
        ax.set_xticks(x,['Unreduced\n(5 features)','GRP\n(2 features)',
                        'PCA\n(2 features)','UMAP\n(2 features)'])
        ax.set_ylabel('Balanced accuracy (%)');ax.set_ylim(0,100)
        ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
        for i,value in enumerate(values):
            ax.text(i,ci[i,1]+2,f'{value:.1f}%',ha='center',fontsize=11)
        ax.legend(loc='upper right',frameon=False);fig.tight_layout()
        fig.savefig(output/'arm_information.png',dpi=300)
        fig.savefig(output/'arm_information.pdf');plt.close(fig)


def plot_suite(suite, output):
    suite = Path(suite).resolve()
    output = safe_output(output)
    output.mkdir(parents=True,exist_ok=True)
    index = json.loads((suite/'suite_index.json').read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':15,
                         'axes.labelweight':'bold','pdf.fonttype':42,'axes.axisbelow':True})

    def save(fig,name):
        fig.tight_layout()
        for extension in ('pdf','png'):
            fig.savefig(output/f'{name}.{extension}',dpi=220,bbox_inches='tight')
        plt.close(fig)

    def grouped_subject_plot(runs, labels, name):
        frames = [pd.read_csv(Path(run)/'activity_scores.csv') for run in runs]
        subjects = sorted(frames[0].subject.unique())
        x = np.arange(len(subjects));width=.8/len(frames)
        fig,ax = plt.subplots(figsize=(12,5))
        for i,(frame,label) in enumerate(zip(frames,labels)):
            values = [frame.loc[frame.subject==s,'semantic_f1'].to_numpy() for s in subjects]
            ax.bar(x-.4+width*(i+.5),[v.mean() for v in values],width,
                   yerr=[v.std(ddof=0) for v in values],label=label,
                   color=COLORS[i%len(COLORS)],edgecolor='black',linewidth=.6,capsize=2)
        ax.set(xlabel='Subject',ylabel='Semantic-attribute micro-F1',xticks=x,xticklabels=subjects,ylim=(0,1))
        ax.grid(axis='y',alpha=.25)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,1.2),ncol=len(frames),frameon=False)
        save(fig,name)

    if 'thresholds' in index:
        runs=index['thresholds']
        labels=[f"T = {json.loads((Path(r)/'configuration.json').read_text())['threshold_seconds']:g} s" for r in runs]
        grouped_subject_plot(runs,labels,'threshold_comparison')
    if 'representations' in index:
        methods=index['representations']
        labels={'none':'No reduction (5 features)','grp':'GRP (2 features)','pca':'PCA (2 features)','umap':'UMAP (2 features)'}
        grouped_subject_plot(list(methods.values()),[labels[k] for k in methods],'representation_comparison')
    penalty=suite/'analysis/penalties/summary.json'
    if penalty.exists():
        report=json.loads(penalty.read_text())
        for metric in ('semantic_f1','precision','recall'):
            fig,ax=plt.subplots(figsize=(7,4.5))
            for i,detector in enumerate(('kernelcpd','pelt')):
                rows=[r for r in report['summary' if metric=='semantic_f1' else 'boundaries'] if r['detector']==detector and (metric=='semantic_f1' or r['tolerance_seconds']==1.)]
                rows.sort(key=lambda r:r['penalty'])
                if not rows:continue
                key='mean_semantic_f1' if metric=='semantic_f1' else metric
                ci='semantic_f1_ci95' if metric=='semantic_f1' else metric+'_ci95'
                values=np.array([r[key] for r in rows])*100
                bounds=np.array([r[ci] for r in rows])*100
                # Draw percentile interval endpoints directly; no assumption that
                # a finite-sample percentile interval contains the point estimate.
                positions=[r['penalty'] for r in rows]
                ax.plot(positions,values,marker='o' if i==0 else 's',color=COLORS[i],label='KernelCPD' if i==0 else 'PELT')
                ax.vlines(positions,bounds[:,0],bounds[:,1],color=COLORS[i])
                ax.plot(positions,bounds[:,0],'_',color=COLORS[i]);ax.plot(positions,bounds[:,1],'_',color=COLORS[i])
            ax.set(xlabel='Segmentation penalty',ylabel='Semantic-attribute micro-F1 (%)' if metric=='semantic_f1' else f'Boundary {metric} (%)',ylim=(0,100),xticks=[25,50,100])
            ax.grid(alpha=.25);ax.legend(title=None if metric=='semantic_f1' else 'Matching tolerance: 1 s')
            save(fig,'penalty_'+metric)
    arm=suite/'analysis/arm/summary.json'
    if arm.exists():
        plot_arm(json.loads(arm.read_text()),output)
    print(f'Figures saved to {output}',flush=True)
