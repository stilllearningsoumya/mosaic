"""Command-line entry point. All data and generated artifacts stay outside Git."""
import argparse
import os
from pathlib import Path

# Set before importing numerical libraries; reproducible serial calculations.
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('MPLBACKEND','Agg')


def main():
    parser = argparse.ArgumentParser(prog='python -m mosaic')
    commands = parser.add_subparsers(dest='command',required=True)
    prepare = commands.add_parser('prepare',help='Select public recordings and construct training/evaluation inputs.')
    prepare.add_argument('--data',type=Path,required=True)
    prepare.add_argument('--output',type=Path,required=True)
    prepare.add_argument('--threshold',type=float,default=5)
    run = commands.add_parser('run',help='Train and evaluate one configuration from prepared inputs.')
    run.add_argument('--prepared',type=Path,required=True)
    run.add_argument('--output',type=Path,required=True)
    run.add_argument('--method',choices=['grp','pca','umap','none'],default='grp')
    run.add_argument('--detector',choices=['kernelcpd','pelt'],default='kernelcpd')
    run.add_argument('--penalty',type=float,default=50)
    run.add_argument('--projection-seed',type=int,default=42)
    run.add_argument('--forest-seed',type=int,default=10)
    run.add_argument('--models-from',type=Path,help='Reuse a completed run\'s fixed models for a penalty sweep.')
    suite = commands.add_parser('suite',help='Run configured experiments and reuse verified completed runs.')
    suite.add_argument('--data',type=Path,required=True)
    suite.add_argument('--output',type=Path,required=True)
    suite.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'configs/paper.toml')
    suite.add_argument('--experiments',nargs='+',choices=['main','thresholds','seeds','penalties','representations','arm','all'],default=['main'])
    plot = commands.add_parser('plot',help='Plot completed suite results.')
    plot.add_argument('--suite',type=Path,required=True)
    plot.add_argument('--output',type=Path,required=True)
    probe = commands.add_parser('probe',help='Run the arm-involvement diagnostic from four completed runs.')
    probe.add_argument('--prepared',type=Path,required=True)
    probe.add_argument('--output',type=Path,required=True)
    probe.add_argument('--resamples',type=int,default=10000)
    probe.add_argument('--bootstrap-seed',type=int,default=20261205)
    for method in ('none','grp','pca','umap'):
        probe.add_argument('--'+method,type=Path,required=True)
    rulsif = commands.add_parser('rulsif',help='Run the archival RuLSIF segmentation baseline separately.')
    rulsif.add_argument('--prepared',type=Path,required=True)
    rulsif.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='prepare':
        from .data import prepare
        prepare(args.data,args.output,args.threshold)
    elif args.command=='run':
        from .pipeline import run
        run(args.prepared,args.output,args.method,args.detector,args.penalty,
            args.projection_seed,args.forest_seed,args.models_from)
    elif args.command=='suite':
        from .suite import run_suite
        run_suite(args.data,args.output,args.config,args.experiments)
    elif args.command=='plot':
        from .plots import plot_suite
        plot_suite(args.suite,args.output)
    elif args.command=='probe':
        from .probe import _compute_probe
        _compute_probe(args.prepared,{m:getattr(args,m) for m in ('none','grp','pca','umap')},
                       args.output,args.resamples,args.bootstrap_seed)
    elif args.command=='rulsif':
        from .rulsif import run_rulsif
        run_rulsif(args.prepared,args.output)


if __name__=='__main__':
    main()
