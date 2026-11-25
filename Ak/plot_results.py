"""Diagnostic plots from saved per-image predictions; no model fitting or threshold tuning."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from akseverity.common import resolve_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--masks', type=Path, help='Optional directory produced by evaluate.py --save-masks')
    a = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f = pd.read_csv(a.predictions)
    a.out.mkdir(parents=True, exist_ok=True)
    valid = f[np.isfinite(f.pred_severity)].copy()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, group in valid.groupby('disease'):
        axes[0].scatter(group.gt_severity, group.pred_severity, s=24, alpha=.75, label=name)
        axes[1].scatter(group.gt_severity, group.pred_severity-group.gt_severity, s=24, alpha=.75)
        if 'lesion_iou' in group:
            axes[2].scatter(group.lesion_iou, abs(group.pred_severity-group.gt_severity), s=24, alpha=.75)
    axes[0].plot([0, 100], [0, 100], 'k--', lw=1)
    axes[0].set(xlabel='Ground truth severity (%)', ylabel='Predicted severity (%)')
    axes[0].legend(fontsize=6)
    axes[1].axhline(0, color='black', linestyle='--', lw=1)
    axes[1].set(xlabel='Ground truth severity (%)', ylabel='Signed error (percentage points)')
    if 'lesion_iou' in valid:
        axes[2].set(xlabel='Per-image lesion IoU', ylabel='Absolute severity error (pp)')
    else:
        axes[2].hist(abs(valid.pred_severity-valid.gt_severity), bins=15)
        axes[2].set(xlabel='Absolute severity error (pp)', ylabel='Images')
    fig.suptitle(f'{len(f)} images; {len(valid)} valid predictions. Invalid predictions excluded from scatter only.')
    fig.tight_layout(); fig.savefig(a.out / 'severity_diagnostics.png', dpi=200); plt.close(fig)
    f['absolute_error_pp'] = np.where(np.isfinite(f.pred_severity), abs(f.pred_severity-f.gt_severity),
                                     np.maximum(f.gt_severity, 100-f.gt_severity))
    worst = f.sort_values('absolute_error_pp', ascending=False).head(8)
    worst.to_csv(a.out / 'worst_cases.csv', index=False)
    if a.masks:
        palette = np.array([[25, 25, 35], [45, 180, 70], [235, 45, 45]], np.uint8)
        fig, axes = plt.subplots(len(worst), 3, figsize=(10, 3 * len(worst)), squeeze=False)
        for i, (_, row) in enumerate(worst.iterrows()):
            image = Image.open(resolve_path(row.image)).convert('RGB')
            gt = np.asarray(Image.open(resolve_path(row['mask'])))
            pred = np.asarray(Image.open(a.masks / (row.sample_id + '.png')))
            for ax, pic, title in zip(axes[i], [image, palette[gt], palette[pred]],
                                      [row.disease, f'GT {row.gt_severity:.2f}%', f'Pred {row.pred_severity:.2f}%']):
                ax.imshow(pic); ax.set_title(title, fontsize=9); ax.axis('off')
        fig.tight_layout(); fig.savefig(a.out / 'worst_case_masks.png', dpi=160); plt.close(fig)
    print(a.out)


if __name__ == '__main__':
    main()
