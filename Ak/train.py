"""Train one model/fold/seed. Validation selects checkpoints; this script never evaluates test."""
import argparse
import csv
import json
import math
import time
from pathlib import Path
from akseverity.common import ROOT, load_config, digest, object_digest, write_json, seed_everything, provenance
import numpy as np
import torch
from akseverity.data import read_manifest, split_frame, make_loader
from akseverity.models import MODELS, build_model, architecture_config
from akseverity.losses import SegmentationLoss
from akseverity.evaluation import autocast_context, evaluate_model


def atomic_torch_save(obj, path):
    path = Path(path); temporary = path.with_suffix('.pt.tmp')
    torch.save(obj, temporary); temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=ROOT / 'data/processed/v1/manifest.csv')
    p.add_argument('--config', type=Path, default=ROOT / 'configs/default.yaml')
    p.add_argument('--model', choices=MODELS, default='unet_r34')
    p.add_argument('--dataset', choices=['pds', 'rice', 'all'], default='pds')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--loss', choices=['ce_dice', 'ce_dice_severity'])
    p.add_argument('--epochs', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--workers', type=int)
    p.add_argument('--image-size', type=int)
    p.add_argument('--device', default='cuda')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--no-pretrained', action='store_true', help='Diagnostic runs only; not the pretrained benchmark.')
    a = p.parse_args()
    cfg = load_config(a.config)
    for key in ['epochs', 'batch_size', 'workers', 'image_size', 'loss']:
        value = getattr(a, key)
        if value is not None:
            cfg[key] = value
    if a.no_pretrained:
        cfg['pretrained'] = False
    if cfg['image_size'] % 32 or cfg['image_size'] < 64:
        p.error('image_size must be a multiple of 32 and at least 64.')
    if min(cfg['epochs'], cfg['batch_size'], cfg['accumulation_steps']) < 1:
        p.error('epochs, batch_size and accumulation_steps must be positive.')
    regression = a.model == 'regressor_r34'
    if regression and cfg['select_metric'] != 'penalized_mae_pp':
        p.error('The regression baseline requires severity checkpoint selection.')
    device = torch.device(a.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Run doctor.py or explicitly use --device cpu for a smoke test.')
    seed_everything(a.seed, cfg['deterministic'])
    df = read_manifest(a.manifest, verify_files=True)
    train, val, test = split_frame(df, a.dataset, a.fold)
    if cfg['folds'] != int(df.fold.max()) + 1:
        raise ValueError('Config folds does not match manifest.')
    environment = provenance()
    spec = dict(config=cfg, actual_loss='smooth_l1_beta_0.05' if regression else cfg['loss'],
                model=a.model, dataset=a.dataset, fold=a.fold, seed=a.seed,
                manifest_sha256=digest(a.manifest), code_sha256=environment['code_sha256'])
    identity = object_digest(spec)
    run = a.run_dir or ROOT / 'runs' / a.dataset / a.model / cfg['loss'] / f'fold{a.fold}_seed{a.seed}'
    if run.exists() and not a.resume:
        raise FileExistsError(f'{run} exists. Use --resume or a new --run-dir; no results are overwritten.')
    if a.resume and not (run / 'last.pt').exists():
        raise FileNotFoundError(f'No last.pt in {run}')
    run.mkdir(parents=True, exist_ok=True)
    if (run / 'config.json').exists():
        saved = json.loads((run / 'config.json').read_text())
        if saved['experiment_id'] != identity:
            raise ValueError('Resume blocked: configuration, manifest, or source code changed. Use a new run directory.')
    else:
        write_json(run / 'config.json', dict(**spec, experiment_id=identity,
                   manifest_path=str(a.manifest.resolve()), train_n=len(train), val_n=len(val), test_n=len(test)))
        write_json(run / 'environment.json', environment)
        partition = df.copy(); partition['partition'] = 'unused'
        for name, frame in [('train', train), ('val', val), ('test', test)]:
            partition.loc[frame.index, 'partition'] = name
        partition.to_csv(run / 'partitions.csv', index=False)
    if (run / 'DONE.json').exists():
        print(f'Already complete: {run}'); return
    checkpoint = torch.load(run / 'last.pt', map_location='cpu', weights_only=True) if a.resume else None
    model = build_model(a.model, cfg['pretrained'] if checkpoint is None else False,
                        checkpoint.get('architecture') if checkpoint else None).to(device)
    initial_lr = cfg['segformer_lr'] if a.model == 'segformer_b2' else cfg['lr']
    optimizer = torch.optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'], eta_min=initial_lr * .01)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and cfg['amp'] == 'fp16')
    criterion = (torch.nn.SmoothL1Loss(beta=.05) if regression else
        SegmentationLoss(cfg['class_weights'], cfg['severity_weight'] if cfg['loss'] == 'ce_dice_severity' else 0)).to(device)
    best = -math.inf if cfg['select_metric'] == 'lesion_iou' else math.inf
    wait = 0; first_epoch = 0; history = []
    if checkpoint:
        if checkpoint['experiment_id'] != identity:
            raise ValueError('Checkpoint identity mismatch.')
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        scheduler.load_state_dict(checkpoint['scheduler_state'])
        scaler.load_state_dict(checkpoint['scaler_state'])
        first_epoch = checkpoint['epoch'] + 1; best = checkpoint['best']; wait = checkpoint['wait']
        history = checkpoint['history']
        torch.set_rng_state(checkpoint['torch_rng'])
        if device.type == 'cuda' and checkpoint['cuda_rng']:
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    train_loader = make_loader(train, cfg, training=True, seed=a.seed)
    val_loader = make_loader(val, cfg, seed=a.seed)
    start = time.perf_counter()
    for epoch in range(first_epoch, cfg['epochs']):
        if wait >= cfg['patience']:
            break
        model.train(); train_loader.dataset.epoch = epoch
        train_loader.generator.manual_seed(a.seed + epoch)
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.; count = 0
        for step, (images, masks, metadata) in enumerate(train_loader):
            images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            with autocast_context(device, cfg['amp']):
                output = model(images)
                target = torch.tensor([m['gt_severity'] / 100 for m in metadata], device=device) if regression else masks
                loss = criterion(output.float(), target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training loss at epoch {epoch + 1}, batch {step}.')
            group_start = (step // cfg['accumulation_steps']) * cfg['accumulation_steps']
            divisor = min(cfg['accumulation_steps'], len(train_loader) - group_start)
            scaler.scale(loss / divisor).backward()
            if (step + 1) % cfg['accumulation_steps'] == 0 or step + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.detach()) * images.size(0); count += images.size(0)
        metrics, _ = evaluate_model(model, val_loader, device, cfg['amp'], regression)
        score = metrics[cfg['select_metric']]
        if not np.isfinite(score):
            raise FloatingPointError('Nonfinite validation selection metric.')
        improved = score > best if cfg['select_metric'] == 'lesion_iou' else score < best
        if improved:
            best, wait = score, 0
        else:
            wait += 1
        history.append(dict(epoch=epoch + 1, train_loss=total_loss / count,
                            lr=optimizer.param_groups[0]['lr'], val_mae_pp=metrics['mae_pp'],
                            val_penalized_mae_pp=metrics['penalized_mae_pp'],
                            val_lesion_iou=metrics.get('lesion_iou'), val_coverage=metrics['coverage']))
        scheduler.step()
        state = dict(model_state=model.state_dict(), architecture=architecture_config(model, a.model),
            optimizer_state=optimizer.state_dict(), scheduler_state=scheduler.state_dict(),
            scaler_state=scaler.state_dict(), epoch=epoch, best=best, wait=wait, history=history,
            config=cfg, actual_loss=spec['actual_loss'], model_name=a.model, experiment_id=identity, seed=a.seed, fold=a.fold,
            dataset=a.dataset, manifest_sha256=spec['manifest_sha256'],
            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])
        if improved:
            atomic_torch_save(state, run / 'best.pt')
            write_json(run / 'best_validation.json', metrics)
        atomic_torch_save(state, run / 'last.pt')
        with (run / 'history.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
        print(f'{a.model} {a.dataset} fold={a.fold} seed={a.seed} epoch={epoch+1:03d} '
              f'loss={total_loss/count:.4f} val_MAE={metrics["mae_pp"]:.3f} '
              f'coverage={metrics["coverage"]:.3f} val_lesIoU={metrics.get("lesion_iou", float("nan")):.3f}'
              + (' *' if improved else ''), flush=True)
    write_json(run / 'DONE.json', dict(experiment_id=identity, epochs_completed=len(history),
        elapsed_this_invocation_seconds=time.perf_counter() - start, best_validation_score=best,
        checkpoint=str(run / 'best.pt')))
    print(f'Saved {run / "best.pt"}. Test set has not been evaluated.')


if __name__ == '__main__':
    main()
