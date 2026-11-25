"""Annotation noise floor from the 22 rice images that the source dataset annotated twice.

prepare_data.py found 22 pairs of pixel-identical rice images whose two masks differ and
excluded all 44 records from the benchmark, so no trained model has seen them. Each pair
is therefore a repeat annotation of one image. This script asks one question:

    Does a trained model disagree with an annotation more than the two annotations
    disagree with each other?

If a model behaved like one more annotator of the same quality, its average distance to
each annotation would match the average distance between the two annotations.

Stage 1, GPU, Ak's own environment (writes one CSV per checkpoint; reruns skip finished ones):
    /home/salim/Ak/.venv/bin/python noise_floor.py predict --out <dir>
Stage 2, CPU:
    /home/salim/Ak/.venv/bin/python noise_floor.py analyse --out <dir>

The paper used --phash-threshold 0 for stage 2. Outputs: pairs.csv, near_duplicates.csv,
per_checkpoint.csv, summary.csv (averages), per_pair.csv and per_pair_summary.csv (per-image
comparison), mask_choice.csv (scores if one of the two masks were chosen as the reference for
each image), NOISE_FLOOR.md.

Keep this file OUTSIDE Ak/: Ak's run identity hashes every .py file under Ak/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def ak_paths(a):
    root = a.ak_root.resolve()
    return dict(root=root,
                manifest=a.manifest or root / 'data/processed/v1/manifest.csv',
                conflicts=a.conflicts or root / 'data/processed/v1/annotation_conflicts.csv',
                runs=a.runs or root / 'runs/benchmarks/baseline_v1')


def mask_choice(pr):
    """Held-out MAE of the fixed checkpoints if one of the two masks of every pair were the reference.

    pr: one row per checkpoint and image copy, with model, seed, test_fold, pair, side ('a' or 'b')
    and abs_err (error of that copy's prediction against its own mask). For each model and pair the
    errors against mask A and mask B are averaged over checkpoints; choosing the closer mask for every
    image gives the lower bound, the farther mask the upper bound, and the mean of the two equals the
    equal-weighting score of summary.csv. The *_per_checkpoint columns make the choice separately for
    each checkpoint and then average, which can only widen the range.
    """
    rows = []
    for model, g in pr.groupby('model'):
        side = g.groupby(['pair', 'side']).abs_err.mean().unstack().dropna()
        fit = g.pivot_table(index=['seed', 'test_fold', 'pair'], columns='side', values='abs_err').dropna()
        per_fit = pd.DataFrame({'lo': np.minimum(fit.a, fit.b), 'hi': np.maximum(fit.a, fit.b)}) \
            .groupby(level=['seed', 'test_fold']).mean()
        rows.append(dict(model=model, n_pairs=len(side), n_checkpoints=len(per_fit),
                         equal_weight=((side.a + side.b) / 2).mean(),
                         closer_mask=np.minimum(side.a, side.b).mean(),
                         farther_mask=np.maximum(side.a, side.b).mean(),
                         closer_mask_per_checkpoint=per_fit.lo.mean(),
                         farther_mask_per_checkpoint=per_fit.hi.mean(),
                         mask_a_only=side.a.mean(), mask_b_only=side.b.mean()))
    return pd.DataFrame(rows)


def load_conflicts(path):
    c = pd.read_csv(path, dtype={'phash': str})
    c = c[c.dataset == 'rice'].copy()
    sizes = c.groupby('pixel_sha256').size()
    if len(c) == 0 or not (sizes == 2).all():
        raise ValueError(f'Expected pairs of identical rice images in {path}; group sizes: {sizes.value_counts().to_dict()}')
    return c.sort_values(['pixel_sha256', 'sample_id']).reset_index(drop=True)


# ----------------------------------------------------------------------------- stage 1

def predict(a):
    p = ak_paths(a)
    sys.path.insert(0, str(p['root']))
    import torch
    from akseverity.common import digest
    from akseverity.data import make_loader
    from akseverity.evaluation import evaluate_model
    from akseverity.models import build_model

    frame = load_conflicts(p['conflicts'])
    frame['group'] = frame['pixel_sha256']        # the two copies form one group
    frame['fold'] = -1                            # never part of any benchmark fold
    manifest_hash = digest(p['manifest'])
    ckpts = sorted(p['runs'].glob(f'rice/*/{a.loss}/fold*_seed*/best.pt'))
    if a.models:
        ckpts = [c for c in ckpts if c.parts[-4] in a.models]
    if not ckpts:
        raise SystemExit(f'No rice checkpoints under {p["runs"]}/rice/*/{a.loss}/')
    device = torch.device(a.device)
    for path in ckpts:
        model_name, run = path.parts[-4], path.parts[-2]
        out = a.out / 'predictions' / model_name / f'{run}.csv'
        if out.exists():
            print(f'skip (done): {out}')
            continue
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        if ckpt['dataset'] != 'rice' or ckpt['manifest_sha256'] != manifest_hash:
            raise ValueError(f'{path}: not a rice checkpoint trained on {p["manifest"]}')
        cfg = dict(ckpt['config'])
        cfg['workers'] = a.workers
        model = build_model(ckpt['model_name'], False, ckpt['architecture']).to(device)
        model.load_state_dict(ckpt['model_state'])
        loader = make_loader(frame, cfg, seed=ckpt['seed'])
        _, pred = evaluate_model(model, loader, device, cfg['amp'], ckpt['model_name'] == 'regressor_r34', None)
        pred['model'], pred['seed'], pred['test_fold'] = ckpt['model_name'], ckpt['seed'], ckpt['fold']
        out.parent.mkdir(parents=True, exist_ok=True)
        pred.to_csv(out, index=False)
        print(f'{model_name} {run}: {len(pred)} images -> {out}')
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- stage 2

def mask_agreement(path_a, path_b, root):
    from PIL import Image
    ma = np.asarray(Image.open(root / path_a if not Path(path_a).is_absolute() else path_a))
    mb = np.asarray(Image.open(root / path_b if not Path(path_b).is_absolute() else path_b))
    if ma.shape != mb.shape:
        raise ValueError(f'Mask shapes differ: {path_a} {path_b}')
    def iou(x, y):
        u = np.logical_or(x, y).sum()
        return np.logical_and(x, y).sum() / u if u else np.nan
    return dict(leaf_iou_ab=iou(ma > 0, mb > 0), lesion_iou_ab=iou(ma == 2, mb == 2))


def hamming(h1, h2):
    return bin(int(h1, 16) ^ int(h2, 16)).count('1')


def analyse(a):
    p = ak_paths(a)
    conf = load_conflicts(p['conflicts'])
    manifest = pd.read_csv(p['manifest'], dtype={'phash': str})
    rice = manifest[manifest.dataset == 'rice']

    # Pairs and annotator-vs-annotator agreement.
    pairs = []
    for i, (h, g) in enumerate(conf.groupby('pixel_sha256', sort=True)):
        ra, rb = g.iloc[0], g.iloc[1]
        row = dict(pair=i, pixel_sha256=h, sample_a=ra.sample_id, sample_b=rb.sample_id, disease=ra.disease,
                   sev_a=ra.gt_severity, sev_b=rb.gt_severity, abs_diff_ab=abs(ra.gt_severity - rb.gt_severity))
        row.update(mask_agreement(ra['mask'], rb['mask'], p['root']))
        pairs.append(row)
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(a.out / 'pairs.csv', index=False)

    # Near-duplicate check against the images each checkpoint used (all folds except its test fold).
    # Default scope matches prepare_data.py, which groups near-duplicates within one disease only.
    # Across diseases, thin leaves on a plain white sheet give similar pHashes without being the same leaf.
    near = []
    for _, r in conf.iterrows():
        pool = rice if a.near_dup_scope == 'all' else rice[rice.disease == r.disease]
        d = pool.phash.map(lambda h: hamming(h, r.phash))
        for f in sorted(rice.fold.unique()):
            used = d[pool.fold != f]
            near.append(dict(sample_id=r.sample_id, test_fold=f, min_phash_distance_to_training=int(used.min()),
                             nearest=pool.sample_id[used.idxmin()], scope=a.near_dup_scope))
    near = pd.DataFrame(near)
    near.to_csv(a.out / 'near_duplicates.csv', index=False)

    preds = sorted((a.out / 'predictions').glob('*/*.csv'))
    if not preds:
        raise SystemExit(f'No predictions in {a.out}/predictions; run the predict stage first.')
    pr = pd.concat([pd.read_csv(x) for x in preds], ignore_index=True)
    pr = pr.merge(near[['sample_id', 'test_fold', 'min_phash_distance_to_training']], on=['sample_id', 'test_fold'])
    excluded = pr[pr.min_phash_distance_to_training <= a.phash_threshold]
    pr = pr[pr.min_phash_distance_to_training > a.phash_threshold]
    sample_pair = {}
    for _, r in pairs.iterrows():
        sample_pair[r.sample_a], sample_pair[r.sample_b] = (r.pair, 'a'), (r.pair, 'b')
    pr['pair'] = pr.sample_id.map(lambda s: sample_pair[s][0])
    pr['side'] = pr.sample_id.map(lambda s: sample_pair[s][1])
    pr['abs_err'] = np.where(np.isfinite(pr.pred_severity), (pr.pred_severity - pr.gt_severity).abs(),
                             np.maximum(pr.gt_severity, 100 - pr.gt_severity))

    # Per checkpoint: model-vs-annotation distance over pairs where both copies were scored.
    fits = []
    for (model, seed, fold), g in pr.groupby(['model', 'seed', 'test_fold']):
        w = g.pivot_table(index='pair', columns='side', values=['abs_err', 'pred_severity', 'lesion_iou']
                          if 'lesion_iou' in g else ['abs_err', 'pred_severity'])
        w = w.dropna(subset=[('abs_err', 'a'), ('abs_err', 'b')])
        pp = pairs.set_index('pair').loc[w.index]
        lo, hi = np.minimum(pp.sev_a, pp.sev_b), np.maximum(pp.sev_a, pp.sev_b)
        p_mean = w[('pred_severity', 'a')].combine(w[('pred_severity', 'b')], lambda x, y: np.nanmean([x, y]))
        row = dict(model=model, seed=seed, test_fold=fold, n_pairs=len(w),
                   annotator_mad=pp.abs_diff_ab.mean(),
                   model_mad=((w[('abs_err', 'a')] + w[('abs_err', 'b')]) / 2).mean(),
                   share_between_annotations=((p_mean >= lo) & (p_mean <= hi)).mean(),
                   copies_max_pred_gap=(w[('pred_severity', 'a')] - w[('pred_severity', 'b')]).abs().max())
        row['ratio'] = row['model_mad'] / row['annotator_mad'] if row['annotator_mad'] > 0 else np.nan
        if ('lesion_iou', 'a') in w:
            row['model_lesion_iou'] = ((w[('lesion_iou', 'a')] + w[('lesion_iou', 'b')]) / 2).mean()
            row['annotator_lesion_iou'] = pp.lesion_iou_ab.mean()
        fits.append(row)
    fits = pd.DataFrame(fits)
    fits.to_csv(a.out / 'per_checkpoint.csv', index=False)

    # Per model: mean/SD over checkpoints, plus a pair bootstrap of (model - annotator) distance
    # using per-pair errors averaged over checkpoints (conditional on the fitted models).
    rng = np.random.default_rng(42)
    summary = []
    for model, g in pr.groupby('model'):
        per_pair = g.groupby(['pair', 'side']).abs_err.mean().unstack().dropna()
        d_model = (per_pair['a'] + per_pair['b']) / 2
        d_annot = pairs.set_index('pair').loc[per_pair.index].abs_diff_ab
        diff = (d_model - d_annot).to_numpy()
        boots = diff[rng.integers(0, len(diff), (5000, len(diff)))].mean(1)
        f = fits[fits.model == model]
        row = dict(model=model, n_checkpoints=len(f), n_pairs=len(per_pair),
                   annotator_mad=d_annot.mean(),
                   model_mad_mean=f.model_mad.mean(), model_mad_sd=f.model_mad.std(ddof=1),
                   ratio_mean=f.ratio.mean(), ratio_sd=f.ratio.std(ddof=1),
                   diff_model_minus_annot=diff.mean(),
                   diff_ci_low=np.quantile(boots, .025), diff_ci_high=np.quantile(boots, .975),
                   share_between_annotations=f.share_between_annotations.mean(),
                   max_gap_between_identical_copies=f.copies_max_pred_gap.max())
        if 'lesion_iou' in g and g.lesion_iou.notna().any():
            li = g.groupby(['pair', 'side']).lesion_iou.mean().unstack().loc[per_pair.index]
            row.update(model_lesion_iou=((li['a'] + li['b']) / 2).mean(),
                       annotator_lesion_iou=pairs.set_index('pair').loc[per_pair.index].lesion_iou_ab.mean())
        summary.append(row)
    summary = pd.DataFrame(summary).sort_values('model_mad_mean')
    summary.to_csv(a.out / 'summary.csv', index=False)

    # Per pair: model disagreement (absolute error averaged over checkpoints, then over the two
    # copies) against the disagreement between the two annotations. 'Close' pairs are those with
    # annotation disagreement at or below the median.
    per_sample = pr.groupby(['model', 'sample_id']).abs_err.mean()
    pp = pairs[['pair', 'sample_a', 'sample_b', 'disease', 'abs_diff_ab']].copy()
    med_ab = pp.abs_diff_ab.median()
    pp['close_pair'] = pp.abs_diff_ab <= med_ab
    per_model = []
    for model in sorted(pr.model.unique()):
        e = per_sample.loc[model]
        y = (pp.sample_a.map(e) + pp.sample_b.map(e)) / 2
        pp[f'disagreement_{model}'] = y
        per_model.append(dict(model=model, pairs_scored=int(y.notna().sum()),
                              above_equal_line=int((y > pp.abs_diff_ab).sum()),
                              median_close=y[pp.close_pair].median(), median_disputed=y[~pp.close_pair].median()))
    pp.to_csv(a.out / 'per_pair.csv', index=False)
    per_model = pd.DataFrame(per_model)
    per_model.to_csv(a.out / 'per_pair_summary.csv', index=False)

    choice = mask_choice(pr)
    choice.to_csv(a.out / 'mask_choice.csv', index=False)

    lines = ['# Annotation noise floor (rice, repeat-annotated images)', '',
             f'{len(pairs)} pixel-identical image pairs with two different masks '
             f'({", ".join(f"{k}: {v}" for k, v in pairs.disease.value_counts().items())}).', '',
             f'Annotator vs annotator: mean |A-B| = {pairs.abs_diff_ab.mean():.2f} pp, '
             f'median {pairs.abs_diff_ab.median():.2f} pp, max {pairs.abs_diff_ab.max():.2f} pp; '
             f'mean lesion IoU between the two masks = {pairs.lesion_iou_ab.mean():.3f}, '
             f'leaf IoU = {pairs.leaf_iou_ab.mean():.3f}.', '',
             f'Predictions dropped by the near-duplicate check (pHash distance <= {a.phash_threshold} '
             f'to a {"same-disease " if a.near_dup_scope == "same_disease" else ""}image the checkpoint trained or '
             f'validated on): {len(excluded)} of {len(excluded) + len(pr)}.', '',
             '| model | checkpoints | pairs | model-vs-annotation (pp) | annotation-vs-annotation (pp) | ratio | difference, 95% CI | lesion IoU model / annotators |',
             '|---|---|---|---|---|---|---|---|']
    for _, r in summary.iterrows():
        li = (f"{r.model_lesion_iou:.3f} / {r.annotator_lesion_iou:.3f}"
              if 'model_lesion_iou' in r and np.isfinite(r.get('model_lesion_iou', np.nan)) else '')
        lines.append(f'| {r.model} | {r.n_checkpoints} | {r.n_pairs} | {r.model_mad_mean:.2f} ± {r.model_mad_sd:.2f} | '
                     f'{r.annotator_mad:.2f} | {r.ratio_mean:.2f} | {r.diff_model_minus_annot:.2f} '
                     f'({r.diff_ci_low:.2f} to {r.diff_ci_high:.2f}) | {li} |')
    lines += ['', '## Per pair', '',
              f'Median disagreement between the two annotations: {med_ab:.2f} pp; '
              f'{int(pp.close_pair.sum())} close pairs (at or below the median, their median {pp.abs_diff_ab[pp.close_pair].median():.2f} pp) '
              f'and {int((~pp.close_pair).sum())} disputed pairs (median {pp.abs_diff_ab[~pp.close_pair].median():.2f} pp). '
              f'Missing predictions: {int(pr.pred_severity.isna().sum())}.', '',
              '| model | pairs | above the equal-disagreement line | model disagreement, median on close pairs (pp) | on disputed pairs (pp) |',
              '|---|---|---|---|---|']
    for _, r in per_model.iterrows():
        lines.append(f'| {r.model} | {r.pairs_scored} | {r.above_equal_line} | {r.median_close:.2f} | {r.median_disputed:.2f} |')
    lines += ['', '## Choice of reference mask (fixed checkpoints)', '',
              'Held-out MAE on the 22 images if, for every image, the mask closer to (or farther from) the',
              'checkpoint-averaged prediction were the reference. These are bounds for diagnosis, not',
              'annotation policies.', '',
              '| model | equal weighting (pp) | closer mask (pp) | farther mask (pp) | per-checkpoint choice (pp) | mask A only / mask B only (pp) |',
              '|---|---|---|---|---|---|']
    for _, r in choice.iterrows():
        lines.append(f'| {r.model} | {r.equal_weight:.2f} | {r.closer_mask:.2f} | {r.farther_mask:.2f} | '
                     f'{r.closer_mask_per_checkpoint:.2f} to {r.farther_mask_per_checkpoint:.2f} | '
                     f'{r.mask_a_only:.2f} / {r.mask_b_only:.2f} |')
    lines += ['', 'Ratio near 1: the model disagrees with an annotation about as much as the two annotations',
              'disagree with each other. The CI resamples pairs with errors averaged over checkpoints, so it',
              'does not include retraining variability. Provenance of the two annotations is not documented',
              'by the dataset; describe them as repeat annotations, not as two named annotators.']
    (a.out / 'NOISE_FLOOR.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='stage', required=True)
    for name in ['predict', 'analyse']:
        s = sub.add_parser(name)
        s.add_argument('--ak-root', type=Path, default=Path('/home/salim/Ak'))
        s.add_argument('--manifest', type=Path)
        s.add_argument('--conflicts', type=Path)
        s.add_argument('--runs', type=Path, help='Default: <ak-root>/runs/benchmarks/baseline_v1')
        s.add_argument('--loss', default='ce_dice')
        s.add_argument('--out', type=Path, required=True)
        if name == 'predict':
            s.add_argument('--models', nargs='+')
            s.add_argument('--device', default='cuda')
            s.add_argument('--workers', type=int, default=2)
        else:
            s.add_argument('--phash-threshold', type=int, default=8)
            s.add_argument('--near-dup-scope', choices=['same_disease', 'all'], default='same_disease',
                           help='Compare with images of the same disease (as prepare_data.py does) or with all rice images.')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    predict(a) if a.stage == 'predict' else analyse(a)


if __name__ == '__main__':
    main()
