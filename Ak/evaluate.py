"""Explicit final evaluation on a fold test set, or a different held-out dataset."""
import argparse
import json
from pathlib import Path
import pandas as pd
import torch
from akseverity.common import ROOT, digest, write_json
from akseverity.data import read_manifest, split_frame, make_loader
from akseverity.models import build_model
from akseverity.evaluation import evaluate_model
from akseverity.metrics import cluster_mae_ci


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--manifest', type=Path, default=ROOT / 'data/processed/v1/manifest.csv')
    p.add_argument('--external-dataset', choices=['pds', 'rice'], help='Evaluate all images of an entirely unseen dataset.')
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--out', type=Path)
    p.add_argument('--save-masks', action='store_true')
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int)
    a = p.parse_args()
    ckpt = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    df = read_manifest(a.manifest, verify_files=True)
    # Same audited dataset universe; a new manifest requires a separately audited transfer workflow.
    if digest(a.manifest) != ckpt['manifest_sha256']:
        raise ValueError('Manifest differs from training. Use the exact saved manifest.')
    train, val, test = split_frame(df, ckpt['dataset'], ckpt['fold'])
    if a.external_dataset:
        selected = df[df.dataset == a.external_dataset]
        used = pd.concat([train, val])
        if selected.empty or set(selected.group) & set(used.group):
            raise ValueError('External data absent or contains groups used for training/validation.')
        if set(selected.pixel_sha256) & set(used.pixel_sha256):
            raise ValueError('External evaluation contains duplicate training/validation images.')
        label = 'external_' + a.external_dataset
    else:
        selected = test if a.split == 'test' else val
        label = a.split
    out = a.out or a.checkpoint.parent / label
    if (out / 'metrics.json').exists():
        raise FileExistsError(f'{out} already evaluated. Choose another --out to preserve results.')
    cfg = dict(ckpt['config'])
    if a.workers is not None:
        cfg['workers'] = a.workers
    device = torch.device(a.device)
    model = build_model(ckpt['model_name'], False, ckpt['architecture']).to(device)
    model.load_state_dict(ckpt['model_state'])
    loader = make_loader(selected, cfg, seed=ckpt['seed'])
    metrics, frame = evaluate_model(model, loader, device, cfg['amp'],
        ckpt['model_name'] == 'regressor_r34', out / 'masks' if a.save_masks else None)
    out.mkdir(parents=True, exist_ok=True)
    for key, value in [('model', ckpt['model_name']), ('seed', ckpt['seed']),
                       ('test_fold', ckpt['fold']), ('loss', ckpt.get('actual_loss', cfg['loss'])),
                       ('experiment_id', ckpt['experiment_id']), ('evaluation_split', label),
                       ('manifest_sha256', ckpt['manifest_sha256']), ('n_folds_total', int(df.fold.max()) + 1)]:
        frame[key] = value
    frame.to_csv(out / 'predictions.csv', index=False)
    metrics['conditional_cluster_bootstrap_penalized_mae_ci95'] = cluster_mae_ci(frame)
    metrics.update(experiment_id=ckpt['experiment_id'], checkpoint_sha256=digest(a.checkpoint),
                   manifest_sha256=ckpt['manifest_sha256'], split=label,
                   confidence_interval_note='Resamples source/image groups for fixed predictions; does not include retraining variability.')
    write_json(out / 'metrics.json', metrics)
    print(json.dumps({k: v for k, v in metrics.items() if not isinstance(v, dict)}, indent=2))
    print(f'Per-image predictions: {out / "predictions.csv"}')


if __name__ == '__main__':
    main()
