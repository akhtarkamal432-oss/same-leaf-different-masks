"""Dataset facts reported in the paper's Data section (CPU, a few seconds; reads Ak/data only).

Writes into --out:
  collections.csv         Images and severity (mean, min, max) per dataset, disease and rice source
                          collection (Table 1 and the rice-source paragraph of the Results).
  grade_folders.csv       Rice: grade folders of the release (Severity_1 ... Severity_5) against
                          the area grade computed from our masks, per disease.
  segmentationclass2.csv  Rice: whether SegmentationClass2 duplicates SegmentationClass.
  transfer_constants.csv  MAE of a constant equal to the source dataset's mean severity, per target
                          (the reference row of the transfer table).
  DATASET_CHECKS.md       All of the above in readable form.

Run from Ak_extra with Ak's environment:
  /home/salim/Ak/.venv/bin/python dataset_checks.py --out /home/salim/Ak/runs/paper_extra_v1/dataset_checks

Keep this file OUTSIDE Ak/: Ak's run identity hashes every .py file under Ak/.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from paper_analysis import source_labels

RICE_FOLDERS = {'b150': 'rice_blast', 'bb150': 'rice_bacterial_blight', 'bs150': 'rice_brown_spot'}


def area_grade(s):
    s = np.asarray(s, float)
    return np.select([s <= 10, s <= 25, s <= 45, s <= 65], [1, 2, 3, 4], 5)


def collections(manifest):
    m = manifest.assign(collection=manifest.sample_id.map(source_labels(manifest)))
    rows = []
    for keys, g in [(('ALL', 'ALL', 'ALL'), m)] + \
                   [((ds, 'ALL', 'ALL'), g) for ds, g in m.groupby('dataset')] + \
                   [((ds, dis, 'ALL'), g) for (ds, dis), g in m.groupby(['dataset', 'disease'])] + \
                   [((ds, 'ALL', col), g) for (ds, col), g in m[m.dataset == 'rice'].groupby(['dataset', 'collection'])] + \
                   [((ds, dis, col), g) for (ds, dis, col), g in m[m.dataset == 'rice'].groupby(['dataset', 'disease', 'collection'])]:
        rows.append(dict(dataset=keys[0], disease=keys[1], collection=keys[2], images=len(g),
                         groups=g.group.nunique(), severity_mean=g.gt_severity.mean(),
                         severity_min=g.gt_severity.min(), severity_max=g.gt_severity.max(),
                         widths=','.join(str(w) for w in sorted(g.width.unique()))))
    return pd.DataFrame(rows)


def grade_folders(ak, source_manifest):
    root = ak / 'data/raw/rice/RiceLeafDisease'
    rows = []
    for folder, disease in RICE_FOLDERS.items():
        for f in sorted(root.glob(f'{folder}/Severity_*/JPEGImages/*.jpg')):
            rows.append(dict(sample_id=f'rice__{disease}__{f.stem}', disease=disease,
                             folder_grade=int(f.parts[-3].split('_')[1])))
    if not rows:
        raise SystemExit(f'No Severity_* folders under {root}')
    g = pd.DataFrame(rows).merge(source_manifest[['sample_id', 'gt_severity']], on='sample_id', how='left')
    if g.gt_severity.isna().any():
        raise SystemExit(f'{int(g.gt_severity.isna().sum())} folder images have no record in source_manifest.csv')
    g['area_grade'] = area_grade(g.gt_severity)
    return g


def segmentationclass2(ak):
    root = ak / 'data/raw/rice/RiceLeafDisease'
    rows = []
    for folder in RICE_FOLDERS:
        a, b = root / folder / 'SegmentationClass', root / folder / 'SegmentationClass2'
        fa, fb = {f.name for f in a.glob('*.png')}, {f.name for f in b.glob('*.png')}
        same = 0
        for n in sorted(fa & fb):
            x, y = np.asarray(Image.open(a / n)), np.asarray(Image.open(b / n))
            same += int(x.shape == y.shape and np.array_equal(x, y))
        rows.append(dict(folder=folder, masks=len(fa), masks_in_segmentationclass2=len(fb),
                         shared_names=len(fa & fb), pixel_identical=same))
    return pd.DataFrame(rows)


def transfer_constants(manifest):
    m = manifest.assign(collection=manifest.sample_id.map(source_labels(manifest)))
    rows = []
    for src, tgt in [('pds', 'rice'), ('rice', 'pds')]:
        const = m[m.dataset == src].gt_severity.mean()
        t = m[m.dataset == tgt]
        parts = [('ALL', t)] + (list(t.groupby('collection')) if tgt == 'rice' else [])
        for col, g in parts:
            rows.append(dict(source=src, target=tgt, collection=col, constant=const, images=len(g),
                             mae=float(np.abs(g.gt_severity - const).mean())))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ak-root', type=Path, default=Path('/home/salim/Ak'))
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    ak = a.ak_root.resolve()
    manifest = pd.read_csv(ak / 'data/processed/v1/manifest.csv', dtype={'phash': str})
    source = pd.read_csv(ak / 'data/processed/v1/source_manifest.csv', dtype={'phash': str})
    a.out.mkdir(parents=True, exist_ok=True)

    col = collections(manifest);             col.to_csv(a.out / 'collections.csv', index=False)
    grades = grade_folders(ak, source);      grades.to_csv(a.out / 'grade_folders.csv', index=False)
    seg2 = segmentationclass2(ak);           seg2.to_csv(a.out / 'segmentationclass2.csv', index=False)
    tc = transfer_constants(manifest);       tc.to_csv(a.out / 'transfer_constants.csv', index=False)

    lines = ['# Dataset checks', '', '## Images and severity', '',
             '| dataset | disease | collection | images | groups | severity mean (min to max), % | widths |',
             '|---|---|---|---|---|---|---|']
    for _, r in col.iterrows():
        lines.append(f'| {r.dataset} | {r.disease} | {r.collection} | {r.images} | {r.groups} | '
                     f'{r.severity_mean:.1f} ({r.severity_min:.2f} to {r.severity_max:.1f}) | {r.widths} |')
    lines += ['', '## Rice grade folders against area grades from the masks', '',
              f'{len(grades)} images in Severity_* folders (all 450 rice records, including the 44 excluded ones).', '']
    for dis, g in grades.groupby('disease'):
        agree = (g.folder_grade == g.area_grade).mean()
        higher = (g.folder_grade > g.area_grade).sum()
        lower = (g.folder_grade < g.area_grade).sum()
        lines += [f'**{dis}**: agreement {100 * agree:.1f}% ({len(g)} images); folder grade higher in {higher}, '
                  f'lower in {lower}.', '', '```', pd.crosstab(g.folder_grade, g.area_grade).to_string(), '```', '']
    lines += ['## SegmentationClass2', '', seg2.to_string(index=False), '',
              '## Transfer reference: constant equal to the source dataset mean severity', '',
              tc.round(2).to_string(index=False), '']
    (a.out / 'DATASET_CHECKS.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
