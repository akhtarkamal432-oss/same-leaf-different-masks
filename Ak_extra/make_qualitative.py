"""Qualitative figures with examples chosen by a fixed rule, not by hand (GPU, a minute or two).

Writes into --out:
  fig_qual_indomain.pdf   One typical image per disease: annotation and held-out prediction.
                          Typical = image whose seed-averaged absolute error is closest to the
                          disease median. The prediction comes from the checkpoint whose test fold
                          contains the image, so it is a genuine held-out prediction.
  fig_qual_repeat.pdf     Repeat-annotated rice images (largest and median disagreement between the
                          two masks): both annotations and a prediction from a rice checkpoint.
  fig_qual_transfer.pdf   PDS-trained U-Net and SegFormer on rice field (D1) and white-background
                          (D3) images; image chosen with median U-Net transfer error per collection.
  fig_qual_worst.pdf      As fig_qual_indomain, but the image with the largest seed-averaged error per
                          disease (for the supplementary material).
  selection.csv           Every shown image, the rule that chose it, checkpoint and severities.

Run from Ak_extra with Ak's environment:
  /home/salim/Ak/.venv/bin/python make_qualitative.py --out /home/salim/Ak/runs/paper_extra_v1/figures

Keep this file OUTSIDE Ak/: Ak's run identity hashes every .py file under Ak/.
"""
import argparse
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from paper_analysis import load_baseline, penalized_ae, source_labels

SINGLE, DOUBLE = 3.25, 6.875
HEALTHY, LESION = np.array([0.15, 0.75, 0.25]), np.array([0.90, 0.10, 0.10])
SHORT = {'soybean_bacterial_blight': 'Soybean bact. blight', 'wheat_stripe_rust': 'Wheat stripe rust',
         'cedar_apple_rust': 'Cedar apple rust', 'rice_bacterial_blight': 'Rice bact. blight',
         'rice_blast': 'Rice blast', 'rice_brown_spot': 'Rice brown spot'}
NAMES = {'unet_r34': 'U-Net-R34', 'segformer_b2': 'SegFormer-B2', 'deeplabv3plus_r34': 'DeepLabV3+-R34',
         'linknet_r18': 'LinkNet-R18'}


# ----------------------------------------------------------------------------- I/O and inference

def read_rgb(root, path):
    p = Path(path)
    with Image.open(p if p.is_absolute() else root / p) as im:
        return np.asarray(im.convert('RGB'))


def read_mask(root, path):
    p = Path(path)
    with Image.open(p if p.is_absolute() else root / p) as im:
        return np.asarray(im)


def severity(mask):
    leaf = (mask == 1) | (mask == 2)
    return 100 * (mask == 2).sum() / leaf.sum() if leaf.any() else float('nan')


def predict_masks(root, ckpt_path, frame, device, workers):
    """Predicted label masks (0/1/2, native resolution) for every row of frame, via Ak's own code."""
    sys.path.insert(0, str(root))
    import torch
    from akseverity.data import make_loader
    from akseverity.evaluation import evaluate_model
    from akseverity.models import build_model
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    cfg = dict(ckpt['config']); cfg['workers'] = workers
    model = build_model(ckpt['model_name'], False, ckpt['architecture']).to(device)
    model.load_state_dict(ckpt['model_state'])
    with tempfile.TemporaryDirectory() as tmp:
        evaluate_model(model, make_loader(frame, cfg, seed=ckpt['seed']), torch.device(device), cfg['amp'], False, tmp)
        masks = {sid: np.asarray(Image.open(Path(tmp) / f'{sid}.png')) for sid in frame.sample_id}
    del model
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return masks


def checkpoint(runs, dataset, model, fold, seed):
    path = runs / dataset / model / 'ce_dice' / f'fold{fold}_seed{seed}' / 'best.pt'
    if not path.exists():
        raise SystemExit(f'Missing checkpoint {path}')
    return path


# ----------------------------------------------------------------------------- drawing

def overlay(rgb, mask, alpha=0.45):
    out = rgb.astype(float) / 255
    for cls, colour in [(1, HEALTHY), (2, LESION)]:
        m = mask == cls
        out[m] = (1 - alpha) * out[m] + alpha * colour
    return out


def crop_box(masks, shape, margin=0.08):
    leaf = np.zeros(shape, bool)
    for m in masks:
        leaf |= (m == 1) | (m == 2)
    if not leaf.any():
        return 0, shape[0], 0, shape[1]
    ys, xs = np.where(leaf)
    h, w = shape
    dy, dx = int(margin * h), int(margin * w)
    return max(0, ys.min() - dy), min(h, ys.max() + dy + 1), max(0, xs.min() - dx), min(w, xs.max() + dx + 1)


def square_box(box, shape):
    """Grow a crop box to a square inside the image where possible (the rest is padded in tile)."""
    y0, y1, x0, x1 = box
    side = max(y1 - y0, x1 - x0)

    def grow(a0, a1, n):
        a0 = max(0, a0 - (side - (a1 - a0)) // 2)
        a1 = min(n, a0 + side)
        return max(0, a1 - side), a1
    (y0, y1), (x0, x1) = grow(y0, y1, shape[0]), grow(x0, x1, shape[1])
    return y0, y1, x0, x1


def tile(ax, rgb, mask, box, title, square=False):
    y0, y1, x0, x1 = box
    img = overlay(rgb, mask)[y0:y1, x0:x1] if mask is not None else rgb[y0:y1, x0:x1] / 255
    if square:                                   # pad to a square with white so every tile has the same size
        h, w = img.shape[:2]
        side = max(h, w)
        canvas = np.ones((side, side, 3))
        canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = img
        img = canvas
    ax.imshow(img)
    ax.set_title(title, fontsize=6, pad=2)
    ax.axis('off')


def style():
    plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'pdf.fonttype': 42, 'savefig.dpi': 400,
                         'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})


def legend(fig, y=0.0, loc='lower center'):
    from matplotlib.patches import Patch
    fig.legend([Patch(color=HEALTHY), Patch(color=LESION)], ['Healthy tissue', 'Lesion'], loc=loc,
               ncol=2, frameon=False, fontsize=6, bbox_to_anchor=(.5, y))


# ----------------------------------------------------------------------------- figures

def per_disease(a, base, manifest, log, pick='median'):
    d = base[base.model == a.model].copy()
    d['ae'] = penalized_ae(d.gt_severity, d.pred_severity)
    img = d.groupby(['sample_id', 'disease'], as_index=False).ae.mean()
    order = [k for k in SHORT if k in set(img.disease)]
    picks = []
    for dis in order:
        x = img[img.disease == dis].sort_values('sample_id')
        target = x.ae.median() if pick == 'median' else x.ae.max()
        picks.append(x.iloc[(x.ae - target).abs().argsort(kind='stable').iloc[0]].sample_id)
    rows = manifest.set_index('sample_id').loc[picks].reset_index()
    fig, axes = plt.subplots(2, 6, figsize=(DOUBLE, 3.05))
    for i, r in rows.iterrows():
        ds = r.dataset
        masks = predict_masks(a.ak_root, checkpoint(a.runs, ds, a.model, int(r.fold), a.seed), rows.iloc[[i]], a.device, a.workers)
        rgb, gt, pr = read_rgb(a.ak_root, r.image), read_mask(a.ak_root, r['mask']), masks[r.sample_id]
        box = square_box(crop_box([gt, pr], gt.shape), gt.shape)
        ax_gt, ax_pr = axes[i // 3, 2 * (i % 3)], axes[i // 3, 2 * (i % 3) + 1]
        tile(ax_gt, rgb, gt, box, f'{SHORT[r.disease]}\nannotated {severity(gt):.1f}%', square=True)
        tile(ax_pr, rgb, pr, box, f'{NAMES.get(a.model, a.model)}\npredicted {severity(pr):.1f}%', square=True)
        log.append(dict(figure='indomain' if pick == 'median' else 'worst', sample_id=r.sample_id,
                        rule=f'{"median" if pick == "median" else "largest"} seed-averaged error of disease',
                        checkpoint=f'{ds}/{a.model}/fold{int(r.fold)}_seed{a.seed}', annotated=severity(gt),
                        predicted=severity(pr)))
    fig.subplots_adjust(left=.005, right=.995, top=.9, bottom=.07, wspace=.04, hspace=.3)
    legend(fig, -0.005)
    fig.savefig(a.out / ('fig_qual_indomain.pdf' if pick == 'median' else 'fig_qual_worst.pdf')); plt.close(fig)


def repeat(a, conflicts, log):
    pairs = []
    for h, g in conflicts.groupby('pixel_sha256'):
        g = g.sort_values('sample_id')
        pairs.append(dict(a=g.iloc[0], b=g.iloc[1], diff=abs(g.iloc[0].gt_severity - g.iloc[1].gt_severity)))
    pairs = sorted(pairs, key=lambda p: p['diff'])
    med = np.median([p['diff'] for p in pairs])
    chosen = [('largest disagreement', pairs[-1]),
              ('median disagreement', min(pairs, key=lambda p: (abs(p['diff'] - med), p['a'].sample_id)))]
    frame = pd.DataFrame([p['a'] for _, p in chosen])
    frame['group'], frame['fold'] = frame['pixel_sha256'], -1
    masks = predict_masks(a.ak_root, checkpoint(a.runs, 'rice', a.model, 0, a.seed), frame, a.device, a.workers)
    shown = []
    for rule, p in chosen:
        rgb = read_rgb(a.ak_root, p['a'].image)
        ma, mb, pr = read_mask(a.ak_root, p['a']['mask']), read_mask(a.ak_root, p['b']['mask']), masks[p['a'].sample_id]
        y0, y1, x0, x1 = crop_box([ma, mb, pr], ma.shape)
        crops = [c[y0:y1, x0:x1] for c in (rgb, ma, mb, pr)]
        if crops[0].shape[1] > crops[0].shape[0]:          # show long leaves upright
            crops = [np.rot90(c) for c in crops]
        shown.append((rule, p, crops, (ma, mb, pr)))
    aspect = max(c[2][0].shape[0] / c[2][0].shape[1] for c in shown)   # height / width of the tallest crop
    tile_w = SINGLE / 8
    fig, axes = plt.subplots(1, 8, figsize=(SINGLE, min(4.0, tile_w * aspect + 0.75)))
    for k, (rule, p, (rgb_c, ma_c, mb_c, pr_c), (ma, mb, pr)) in enumerate(shown):
        full = (0, rgb_c.shape[0], 0, rgb_c.shape[1])
        tile(axes[4 * k], rgb_c, None, full, 'Image\n')
        tile(axes[4 * k + 1], rgb_c, ma_c, full, f'A\n{severity(ma):.1f}%')
        tile(axes[4 * k + 2], rgb_c, mb_c, full, f'B\n{severity(mb):.1f}%')
        tile(axes[4 * k + 3], rgb_c, pr_c, full, f'Pred.\n{severity(pr):.1f}%')
        log.append(dict(figure='repeat', sample_id=p['a'].sample_id + ' | ' + p['b'].sample_id, rule=rule,
                        checkpoint=f'rice/{a.model}/fold0_seed{a.seed}', annotated=f'{severity(ma):.2f} / {severity(mb):.2f}',
                        predicted=severity(pr)))
    fig.tight_layout(w_pad=.15)
    for k, (rule, _) in enumerate(chosen):
        left, right = axes[4 * k].get_position(), axes[4 * k + 3].get_position()
        fig.text((left.x0 + right.x1) / 2, max(left.y1, right.y1) + .075, rule.capitalize(),
                 ha='center', va='bottom', fontsize=6.5, style='italic')
    fig.canvas.draw()                                  # image boxes are final only after drawing
    legend(fig, min(ax.get_position().y0 for ax in axes) - .015, loc='upper center')
    fig.savefig(a.out / 'fig_qual_repeat.pdf'); plt.close(fig)


def transfer(a, transfer_pred, manifest, labels, log):
    t = transfer_pred[(transfer_pred.source_dataset == 'pds') & (transfer_pred.model == 'unet_r34')
                      & (transfer_pred.seed == a.seed) & (transfer_pred.source_fold == 0)].copy()
    if t.empty:
        raise SystemExit('No PDS-trained U-Net predictions (seed, source fold 0) in the transfer file.')
    t['ae'] = penalized_ae(t.gt_severity, t.pred_severity)
    t['collection'] = t.sample_id.map(labels)
    picks = []
    for col, name in [('D1_field_300px', 'D1 (field)'), ('D3_whitebg_other', 'D3 (white bg.)')]:
        x = t[t.collection == col].sort_values('sample_id')
        picks.append((name, x.iloc[(x.ae - x.ae.median()).abs().argsort(kind='stable').iloc[0]].sample_id))
    rows = manifest.set_index('sample_id').loc[[s for _, s in picks]].reset_index()
    preds = {m: predict_masks(a.ak_root, checkpoint(a.runs, 'pds', m, 0, a.seed), rows, a.device, a.workers)
             for m in ['unet_r34', 'segformer_b2']}
    fig, axes = plt.subplots(2, 3, figsize=(SINGLE, 2.9))
    for i, (name, sid) in enumerate(picks):
        r = rows.set_index('sample_id').loc[sid]
        rgb, gt = read_rgb(a.ak_root, r.image), read_mask(a.ak_root, r['mask'])
        box = (0, gt.shape[0], 0, gt.shape[1])           # full image: failures may lie outside the leaf
        tile(axes[i, 0], rgb, gt, box, f'{name}\nannotated {severity(gt):.1f}%')
        for j, m in enumerate(['unet_r34', 'segformer_b2'], start=1):
            pm = preds[m][sid]
            tile(axes[i, j], rgb, pm, box, f'{NAMES[m]} (PDS)\npredicted {severity(pm):.1f}%')
            log.append(dict(figure='transfer', sample_id=sid, rule=f'median U-Net transfer error in {name}',
                            checkpoint=f'pds/{m}/fold0_seed{a.seed}', annotated=severity(gt), predicted=severity(pm)))
    legend(fig, -0.04)
    fig.tight_layout(h_pad=1.2, w_pad=.3)
    fig.savefig(a.out / 'fig_qual_transfer.pdf'); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ak-root', type=Path, default=Path('/home/salim/Ak'))
    p.add_argument('--runs', type=Path, help='Default: <ak-root>/runs/benchmarks/baseline_v1')
    p.add_argument('--transfer', type=Path,
                   help='Default: <ak-root>/runs/paper_stage_v1/results/transfer/all_predictions.csv')
    p.add_argument('--model', default='segformer_b2', help='Model shown in the in-domain and repeat figures')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.ak_root = a.ak_root.resolve()
    a.runs = a.runs or a.ak_root / 'runs/benchmarks/baseline_v1'
    a.out.mkdir(parents=True, exist_ok=True)
    style()
    manifest = pd.read_csv(a.ak_root / 'data/processed/v1/manifest.csv', dtype={'phash': str})
    conflicts = pd.read_csv(a.ak_root / 'data/processed/v1/annotation_conflicts.csv', dtype={'phash': str})
    base = load_baseline(a.runs, 'ce_dice')
    log = []
    per_disease(a, base, manifest, log, 'median');             print('wrote fig_qual_indomain.pdf')
    per_disease(a, base, manifest, log, 'max');                print('wrote fig_qual_worst.pdf')
    repeat(a, conflicts[conflicts.dataset == 'rice'], log);    print('wrote fig_qual_repeat.pdf')
    tr = pd.read_csv(a.transfer or a.ak_root / 'runs/paper_stage_v1/results/transfer/all_predictions.csv')
    transfer(a, tr, manifest, source_labels(manifest), log);  print('wrote fig_qual_transfer.pdf')
    pd.DataFrame(log).to_csv(a.out / 'selection.csv', index=False)
    print(pd.DataFrame(log).to_string(index=False))


if __name__ == '__main__':
    main()
