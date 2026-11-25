"""Strict import of original PDS and rice masks; shared folds, provenance and duplicate audit."""
import argparse
import hashlib
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold
from akseverity.common import ROOT, digest, write_json
from akseverity.metrics import severity

PDS = ['soybean_bacterial_blight', 'wheat_stripe_rust', 'cedar_apple_rust']
RICE = {'b150': ('rice_blast', 3), 'bb150': ('rice_bacterial_blight', 4),
        'bs150': ('rice_brown_spot', 2)}


def phash(rgb):
    gray = np.asarray(Image.fromarray(rgb).convert('L').resize((32, 32)), dtype=float)
    v = dctn(gray, norm='ortho')[:8, :8]
    bits = v > np.median(v)
    return int.from_bytes(np.packbits(bits.ravel()).tobytes(), 'big')


def candidates(raw_root, dataset):
    if dataset == 'pds':
        roots = [p for p in (raw_root / 'pds').rglob('soybean_bacterial_blight')
                 if p.parent.name == 'Dataset' and list(p.glob('*_label.png'))]
        if len(roots) != 1:
            raise ValueError(f'Expected one PDS dataset root; found {roots}')
        base = roots[0].parent
        for disease in PDS:
            labels = sorted((base / disease).glob('*_label.png'))
            if len(labels) != 80:
                raise ValueError(f'Expected 80 PDS masks for {disease}; found {len(labels)}. Dataset version/layout changed.')
            for mask in labels:
                yield disease, mask.with_name(mask.name[:-10] + '.jpg'), mask, {0: 0, 127: 1, 255: 2}
    else:
        roots = list((raw_root / 'rice').rglob('RiceLeafDisease'))
        if len(roots) != 1:
            raise ValueError(f'Expected one RiceLeafDisease root; found {roots}')
        for folder, (disease, lesion_id) in RICE.items():
            # Deliberately avoid SegmentationClass2, Severity_* and duplicated nested copies.
            base = roots[0] / folder
            labels = sorted((base / 'SegmentationClass').glob('*.png'))
            if len(labels) != 150:
                raise ValueError(f'Expected 150 original rice masks for {disease}; found {len(labels)}.')
            for mask in labels:
                yield disease, base / 'JPEGImages' / (mask.stem + '.jpg'), mask, {0: 0, 1: 1, lesion_id: 2}


def portable(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def prepare(raw_root, out, datasets, seed=42, folds=5, threshold=8, group_csv=None, conflict_policy='exclude'):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'{out} already exists. Use a new output directory; existing manifests are immutable.')
    out.mkdir(parents=True)
    records = []
    for dataset in datasets:
        mask_dir = out / 'masks' / dataset; mask_dir.mkdir(parents=True)
        for disease, image_path, mask_path, mapping in candidates(Path(raw_root), dataset):
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            with Image.open(image_path) as im:
                rgb = np.asarray(im.convert('RGB'))
            with Image.open(mask_path) as im:
                raw = np.asarray(im)  # retain palette indices; NEVER convert rice P-mode to grayscale
            if raw.ndim != 2 or raw.shape != rgb.shape[:2]:
                raise ValueError(f'Image/mask shape mismatch: {image_path} {rgb.shape} {raw.shape}')
            unknown = set(np.unique(raw).tolist()) - set(mapping)
            if unknown:
                raise ValueError(f'Unexpected mask values in {mask_path}: {unknown}')
            mask = np.zeros(raw.shape, np.uint8)
            for value, cls in mapping.items():
                mask[raw == value] = cls
            s = severity(mask)
            if not np.isfinite(s):
                raise ValueError(f'Mask has no leaf: {mask_path}')
            sample_id = f'{dataset}__{disease}__{mask_path.stem.removesuffix("_label")}'
            canonical = mask_dir / f'{sample_id}.png'
            Image.fromarray(mask).save(canonical)
            records.append(dict(sample_id=sample_id, dataset=dataset, disease=disease,
                image=portable(image_path), mask=portable(canonical), source_mask=portable(mask_path),
                image_sha256=digest(image_path), mask_sha256=digest(canonical),
                pixel_sha256=hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest(),
                phash=f'{phash(rgb):016x}', width=rgb.shape[1], height=rgb.shape[0],
                gt_severity=float(s), leaf_pixels=int((mask > 0).sum()), lesion_pixels=int((mask == 2).sum())))
    df = pd.DataFrame(records).sort_values('sample_id').reset_index(drop=True)
    if df.sample_id.duplicated().any():
        raise ValueError('Duplicate sample IDs')
    # Preserve every imported record, but do not silently pick among contradictory GT masks.
    mask_variants = df.groupby('pixel_sha256').mask_sha256.nunique()
    conflict_hashes = set(mask_variants[mask_variants > 1].index)
    conflicts = df[df.pixel_sha256.isin(conflict_hashes)].copy()
    conflicts.to_csv(out / 'annotation_conflicts.csv', index=False)
    df.to_csv(out / 'source_manifest.csv', index=False)
    imported_n = len(df)
    if conflict_policy == 'exclude':
        df = df[~df.pixel_sha256.isin(conflict_hashes)].copy()
    # Repeated identical image AND mask pairs supply no extra evidence.
    repeats = df[df.duplicated(['pixel_sha256', 'mask_sha256'], keep='first')].copy()
    repeats.to_csv(out / 'exact_duplicate_pairs_removed.csv', index=False)
    df = df.drop_duplicates(['pixel_sha256', 'mask_sha256']).reset_index(drop=True)
    parents = list(range(len(df)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]; i = parents[i]
        return i
    def union(a, b):
        a, b = find(a), find(b)
        parents[max(a, b)] = min(a, b)
    for _, g in df.groupby('pixel_sha256'):
        ids = g.index.tolist()
        for i in ids[1:]:
            union(ids[0], i)
    audit = []
    for _, g in df.groupby(['dataset', 'disease']):
        for a, b in itertools.combinations(g.index, 2):
            distance = (int(df.at[a, 'phash'], 16) ^ int(df.at[b, 'phash'], 16)).bit_count()
            if distance <= max(threshold, 12):
                audit.append(dict(sample_a=df.at[a, 'sample_id'], sample_b=df.at[b, 'sample_id'],
                                  phash_distance=distance, grouped=distance <= threshold))
            if distance <= threshold:
                union(a, b)
    if group_csv:
        manual = pd.read_csv(group_csv, dtype=str)
        if not {'sample_id', 'group'}.issubset(manual.columns) or manual.sample_id.duplicated().any():
            raise ValueError('Manual groups CSV needs unique sample_id,group columns.')
        unknown = set(manual.sample_id) - set(df.sample_id)
        if unknown:
            raise ValueError(f'Unknown manual group IDs: {sorted(unknown)[:5]}')
        index = dict(zip(df.sample_id, df.index))
        for _, g in manual.groupby('group'):
            ids = [index[x] for x in g.sample_id]
            for i in ids[1:]:
                union(ids[0], i)
    df['group'] = [df.at[find(i), 'sample_id'] for i in df.index]
    strata = df.dataset + '/' + df.disease
    for label, g in df.groupby(['dataset', 'disease']):
        if g.group.nunique() < folds:
            raise ValueError(f'Not enough independent groups for {folds} folds: {label}')
    sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    df['fold'] = -1
    for fold, (_, idx) in enumerate(sgkf.split(df, strata, df.group)):
        df.loc[idx, 'fold'] = fold
    assert (df.groupby('group').fold.nunique() == 1).all()
    # Each disease must appear in each test fold. Stop rather than hide a bad split.
    if (pd.crosstab(strata, df.fold) == 0).any().any():
        raise ValueError('A disease is absent from a fold. Inspect groups and choose a split seed before training.')
    df.to_csv(out / 'manifest.csv', index=False)
    pd.DataFrame(audit, columns=['sample_a', 'sample_b', 'phash_distance', 'grouped']).to_csv(out / 'duplicate_candidates.csv', index=False)
    counts = pd.crosstab([df.dataset, df.disease], df.fold)
    counts.to_csv(out / 'fold_counts.csv')
    write_json(out / 'audit.json', dict(imported_samples=imported_n, samples=len(df), groups=df.group.nunique(),
        annotation_conflict_groups=len(conflict_hashes), annotation_conflict_images=len(conflicts),
        conflict_policy=conflict_policy, identical_pairs_removed=len(repeats),
        datasets=datasets, split_seed=seed, folds=folds, phash_grouping_threshold=threshold,
        manual_groups_sha256=digest(group_csv) if group_csv else None,
        manifest_sha256=digest(out / 'manifest.csv'),
        warning='Hash groups are duplicate-control heuristics, not verified plant/session IDs.',
        protocol='test=f; val=(f+1)%K; train=other folds. Separate per-dataset reporting.'))
    print(counts.to_string())
    print(f'Imported {imported_n}; contradictory-mask groups={len(conflict_hashes)} '
          f'({len(conflicts)} images), policy={conflict_policy}.')
    print(f'Saved {len(df)} images in {df.group.nunique()} groups: {out / "manifest.csv"}')
    print('Review duplicate_candidates.csv and representative masks before training.')
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-root', type=Path, default=ROOT / 'data/raw')
    p.add_argument('--out', type=Path, default=ROOT / 'data/processed/v1')
    p.add_argument('--datasets', nargs='+', choices=['pds', 'rice'], default=['pds', 'rice'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--near-duplicate-threshold', type=int, default=8)
    p.add_argument('--groups-csv', type=Path)
    p.add_argument('--conflict-policy', choices=['exclude', 'group'], default='exclude',
                   help='Exclude contradictory labels for identical images by default; group retains them together for sensitivity analysis.')
    a = p.parse_args()
    if a.folds < 3 or not 0 <= a.near_duplicate_threshold <= 16:
        p.error('Use at least 3 folds and a duplicate threshold between 0 and 16.')
    prepare(a.raw_root, a.out, a.datasets, a.seed, a.folds, a.near_duplicate_threshold, a.groups_csv, a.conflict_policy)


if __name__ == '__main__':
    main()
