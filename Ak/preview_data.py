"""Inspect annotation mapping visually before training."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from akseverity.common import ROOT, resolve_path
from akseverity.data import read_manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=ROOT / 'data/processed/v1/manifest.csv')
    p.add_argument('--out', type=Path, default=ROOT / 'data/processed/v1/annotation_preview.png')
    a = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df = read_manifest(a.manifest)
    rows = [g.sort_values('gt_severity').iloc[len(g) // 2] for _, g in df.groupby(['dataset', 'disease'])]
    fig, axes = plt.subplots(len(rows), 3, figsize=(11, 3 * len(rows)), squeeze=False)
    palette = np.array([[25, 25, 35], [40, 180, 70], [235, 55, 45]], np.uint8)
    for i, row in enumerate(rows):
        image = np.asarray(Image.open(resolve_path(row.image)).convert('RGB'))
        mask = np.asarray(Image.open(resolve_path(row['mask'])))
        overlay = image.copy(); foreground = mask > 0
        overlay[foreground] = (.6 * image[foreground] + .4 * palette[mask[foreground]]).astype(np.uint8)
        for ax, pic, title in zip(axes[i], [image, palette[mask], overlay],
                                  [row.disease, 'green: healthy; red: lesion', f'Severity {row.gt_severity:.2f}%']):
            ax.imshow(pic); ax.set_title(title, fontsize=9); ax.axis('off')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(a.out, dpi=130); plt.close(fig)
    print(a.out)


if __name__ == '__main__':
    main()
