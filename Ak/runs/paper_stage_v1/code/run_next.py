"""Run the four paper-stage additions without modifying the completed baseline."""
import argparse
import fcntl
import sys
from pathlib import Path
from bootstrap import PROJECT,STAGE
from stage_common import *

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,default=PROJECT/'runs/benchmarks/baseline_v1')
    p.add_argument('--manifest',type=Path,default=PROJECT/'data/processed/v1/manifest.csv')
    p.add_argument('--out',type=Path,default=STAGE/'results')
    p.add_argument('--steps',nargs='+',choices=['preflight','audit','transfer','efficiency','ablation','report'],
                   default=['audit','transfer','efficiency','ablation','report'])
    p.add_argument('--device',default='cuda');p.add_argument('--top-errors',type=int,default=12)
    p.add_argument('--count-sizes',type=int,nargs='+',default=[640,512])
    p.add_argument('--precisions',nargs='+',choices=['fp32','bf16'],default=['fp32','bf16'])
    p.add_argument('--throughput-batch',type=int,default=4)
    p.add_argument('--warmup',type=int,default=30);p.add_argument('--repeats',type=int,default=100);p.add_argument('--trials',type=int,default=3)
    a=p.parse_args()
    if min(a.top_errors,a.throughput_batch,a.warmup,a.repeats,a.trials)<1 or any(s<64 or s%32 for s in a.count_sizes):
        p.error('Positive counts and count sizes >=64 divisible by 32 are required.')
    a.baseline=a.baseline.resolve();a.manifest=a.manifest.resolve();a.out=a.out.resolve()
    if a.out==a.baseline or a.out.is_relative_to(a.baseline):
        p.error('New outputs must be outside the frozen baseline directory.')
    if not a.out.is_relative_to(PROJECT/'runs'):
        p.error('Keep new outputs/configurations under this project runs/ directory.')
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'RUN.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another runner is using this output directory.')
        guard(a.out/'protocol.json',dict(baseline=str(a.baseline),manifest_sha256=digest(a.manifest),
            extension_sha256=extension_hash(),top_errors=a.top_errors,count_sizes=a.count_sizes,
            precisions=a.precisions,throughput_batch=a.throughput_batch,warmup=a.warmup,repeats=a.repeats,trials=a.trials))
        from preflight import preflight
        manifest,configs,inventory=preflight(a.baseline,a.manifest,a.out)
        for stage in ['audit','transfer','efficiency','ablation','report']:
            if stage not in a.steps:continue
            print(f'\n=== {stage.upper()} ===',flush=True)
            if stage=='audit':
                from audit_errors import run_audit
                run_audit(a.baseline,manifest,a.manifest,a.out/'audit',a.device,a.top_errors)
            elif stage=='transfer':
                from transfer import run_transfer
                run_transfer(a.baseline,manifest,a.manifest,a.out/'transfer',a.device)
            elif stage=='efficiency':
                from efficiency import run_efficiency
                run_efficiency(a.baseline,a.manifest,a.out/'efficiency',a.device,a.count_sizes,a.precisions,
                               a.throughput_batch,a.warmup,a.repeats,a.trials)
            elif stage=='ablation':
                from ablation import run_ablation
                run_ablation(a.baseline,manifest,a.manifest,configs,a.out/'ablation',a.device)
            elif stage=='report':
                from paper_report import make_report
                make_report(a.baseline,manifest,a.out)
            write_json(a.out/f'{stage}_complete.json',dict(stage=stage,extension_sha256=extension_hash()))
        print(f'\nRequested stages complete. Results: {a.out}',flush=True)

if __name__=='__main__':main()
