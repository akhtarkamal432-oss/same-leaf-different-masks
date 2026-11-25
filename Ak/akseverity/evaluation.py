from contextlib import nullcontext
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.nn import functional as F
from akseverity.common import resolve_path
from akseverity.metrics import confusion, severity, segmentation_metrics, regression_metrics


def autocast_context(device, precision):
    if device.type != 'cuda' or precision == 'off':
        return nullcontext()
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}[precision]
    return torch.autocast(device_type='cuda', dtype=dtype)


def original_logits(logits, meta):
    top, left, h, w = meta['box']
    cropped = logits[:, top:top + h, left:left + w]
    return F.interpolate(cropped[None].float(), size=meta['original_shape'],
                         mode='bilinear', align_corners=False)[0]


def summarize_predictions(frame):
    result = regression_metrics(frame.gt_severity, frame.pred_severity)
    if 'cm_0' in frame:
        cm = frame[[f'cm_{i}' for i in range(9)]].sum().to_numpy().reshape(3, 3)
        result.update(segmentation_metrics(cm))
        result['macro_image_lesion_iou'] = float(frame.lesion_iou.mean())
    result['by_disease'] = {}
    for name, group in frame.groupby('disease'):
        sub = regression_metrics(group.gt_severity, group.pred_severity)
        if 'cm_0' in group:
            cm = group[[f'cm_{i}' for i in range(9)]].sum().to_numpy().reshape(3, 3)
            sub.update(segmentation_metrics(cm))
        result['by_disease'][name] = sub
    result['macro_disease_mae_pp'] = float(np.mean([v['penalized_mae_pp'] for v in result['by_disease'].values()]))
    # Prespecified descriptive bins; not agronomic grades.
    result['by_severity_range'] = {}
    for low, high in [(0, 5), (5, 20), (20, 50), (50, 101)]:
        group = frame[(frame.gt_severity >= low) & (frame.gt_severity < high)]
        if len(group):
            result['by_severity_range'][f'{low}-{min(high,100)}'] = regression_metrics(group.gt_severity, group.pred_severity)
    return result


@torch.inference_mode()
def evaluate_model(model, loader, device, precision='bf16', regression=False, mask_dir=None):
    model.eval(); records = []
    if mask_dir:
        Path(mask_dir).mkdir(parents=True, exist_ok=True)
    for images, _, metadata in loader:
        with autocast_context(device, precision):
            outputs = model(images.to(device, non_blocking=True))
        for output, meta in zip(outputs, metadata):
            row = {k: meta[k] for k in ['sample_id', 'dataset', 'disease', 'group', 'fold', 'gt_severity', 'image', 'mask']}
            if regression:
                row['pred_severity'] = float(output.float().cpu()) * 100
            else:
                logits = original_logits(output, meta)
                pred = logits.argmax(0).cpu().numpy().astype(np.uint8)
                with Image.open(resolve_path(meta['mask'])) as im:
                    target = np.asarray(im)
                valid = target != 255
                cm = confusion(target, pred)
                row.update({f'cm_{i}': int(v) for i, v in enumerate(cm.ravel())})
                row['lesion_iou'] = segmentation_metrics(cm)['lesion_iou']
                row['pred_severity'] = severity(pred, valid)
                row['pred_leaf_pixels'] = int(np.sum(valid & (pred > 0)))
                row['pred_lesion_pixels'] = int(np.sum(valid & (pred == 2)))
                # Probability-area estimator is diagnostic; no test-time tuning.
                probs = logits.softmax(0).cpu().numpy()
                den = probs[1:, valid].sum()
                row['soft_severity'] = float(100 * probs[2, valid].sum() / den) if den > 0 else float('nan')
                if mask_dir:
                    Image.fromarray(pred).save(Path(mask_dir) / (meta['sample_id'] + '.png'))
            records.append(row)
    if not records:
        raise ValueError('No evaluation images.')
    frame = pd.DataFrame(records)
    return summarize_predictions(frame), frame
