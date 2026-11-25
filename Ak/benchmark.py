"""Sequential GPU benchmark with fixed manifests. Test evaluation requires an explicit flag."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from akseverity.common import ROOT, digest, write_json
from akseverity.models import MODELS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=ROOT / 'data/processed/v1/manifest.csv')
    p.add_argument('--config', type=Path, default=ROOT / 'configs/default.yaml')
    p.add_argument('--tag', default='baseline_v1')
    p.add_argument('--datasets', nargs='+', choices=['pds', 'rice'], default=['pds', 'rice'])
    p.add_argument('--models', nargs='+', choices=MODELS,
                   default=['unet_r34', 'deeplabv3plus_r34', 'linknet_r18', 'segformer_b2', 'regressor_r34'])
    p.add_argument('--folds', nargs='+', type=int, default=list(range(5)))
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 2024])
    p.add_argument('--losses', nargs='+', choices=['ce_dice', 'ce_dice_severity'], default=['ce_dice'])
    p.add_argument('--evaluate-test', action='store_true', help='Use after the protocol is frozen.')
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    if Path(a.tag).name != a.tag or a.tag in ['.', '..']:
        p.error('tag must be a single directory name.')
    root = ROOT / 'runs/benchmarks' / a.tag
    root.mkdir(parents=True, exist_ok=True)
    count = 0
    for dataset in a.datasets:
        for model in a.models:
            for loss in a.losses:
                if model == 'regressor_r34' and loss != 'ce_dice':
                    continue
                for fold in a.folds:
                    for seed in a.seeds:
                        run = root / dataset / model / loss / f'fold{fold}_seed{seed}'
                        command = [sys.executable, str(ROOT / 'train.py'), '--manifest', str(a.manifest),
                            '--config', str(a.config), '--model', model, '--dataset', dataset, '--loss', loss,
                            '--fold', str(fold), '--seed', str(seed), '--run-dir', str(run), '--device', a.device]
                        if run.exists():
                            command.append('--resume')
                        subprocess.run(command, check=True, cwd=ROOT)
                        if a.evaluate_test and not (run / 'test/metrics.json').exists():
                            subprocess.run([sys.executable, str(ROOT / 'evaluate.py'), '--checkpoint', str(run / 'best.pt'),
                                '--manifest', str(a.manifest), '--device', a.device], check=True, cwd=ROOT)
                        count += 1
        if a.evaluate_test:
            for fold in a.folds:
                out = root / dataset / 'constant_baselines' / f'fold{fold}'
                if not (out / 'metrics.json').exists():
                    subprocess.run([sys.executable, str(ROOT / 'baselines.py'), '--manifest', str(a.manifest),
                        '--dataset', dataset, '--fold', str(fold), '--split', 'test', '--out', str(out)], check=True, cwd=ROOT)
    print(f'{count} model/fold/seed configurations completed. Results: {root}')


if __name__ == '__main__':
    main()
