"""CPU-only analyses of saved per-image predictions. Nothing is trained or re-evaluated.

Produces, in --out:
  agreement.csv            MAE, RMSE, bias, Bland-Altman limits, Lin's CCC, Pearson r, Cb, R2
                           per dataset / model / disease (and pooled); mean and SD over seeds
  zhao2025_format.csv      PDS in the reporting format of Zhao et al. (2025): per-class IoU and F1
                           (background, healthy, spots) averaged over diseases; per-disease R2, RMSE
  li2022_format.csv        Rice in the reporting format of Li et al. (2022): background, leaf and
                           per-disease lesion IoU, 5-class mIoU, area-based severity-grade accuracy
  paired_baseline.csv      Every model pair per dataset: image-paired MAE difference, conditional
                           group-bootstrap CI (plain and Bonferroni), per-seed differences
  rice_by_source.csv       In-dataset rice metrics per inferred source collection
  decomposition.csv        Lesion-side vs leaf-side error, lesion pixel ratio, IoU-error correlation
  transfer_by_source.csv   Cross-dataset results per rice source collection (optional input)
  SUMMARY.md               Compact tables of the above

Place this file OUTSIDE the Ak/ directory: Ak's run identity hashes every .py file under Ak/.
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

CM = [f'cm_{i}' for i in range(9)]
RICE_DISEASES = ['rice_bacterial_blight', 'rice_blast', 'rice_brown_spot']


# ----------------------------------------------------------------------------- loading

def load_baseline(root, loss):
    paths = sorted(root.glob(f'*/*/{loss}/fold*_seed*/test/predictions.csv'))
    if not paths:
        raise SystemExit(f'No test predictions under {root}/*/*/{loss}/fold*_seed*/test/')
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if not df.evaluation_split.eq('test').all():
        raise ValueError('Non-test predictions found in the baseline tree.')
    if df.duplicated(['dataset', 'model', 'loss', 'seed', 'sample_id']).any():
        raise ValueError('Duplicate model/seed/image predictions; point --baseline at one benchmark tag.')
    if df.manifest_sha256.nunique() != 1:
        raise ValueError('Predictions come from more than one manifest.')
    for (ds, model, seed), g in df.groupby(['dataset', 'model', 'seed']):
        nfold = int(g.n_folds_total.iloc[0])
        if set(g.test_fold) != set(range(nfold)):
            print(f'WARNING: {ds}/{model}/seed{seed} lacks some test folds: {sorted(set(g.test_fold))}')
    return df


def load_constants(root):
    paths = sorted(root.glob('*/constant_baselines/fold*/*_predictions.csv'))
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True) if paths else None


def source_labels(manifest):
    """Rice source collection, inferred from image width and file-name prefix.

    Li et al. (2022, Table 1) assembled the rice set from three public collections:
    D1 Sethy et al. 2020 (field, 300x300), D2 Prajapati et al. 2017 (white background,
    'DSC_' camera names) and D3 a Kaggle collection from Indonesia (white background).
    The mapping below is an inference from names and sizes; check it against the raw folders.
    """
    m = manifest[['sample_id', 'dataset', 'width']].copy()
    stem = m.sample_id.str.split('__').str[-1]
    label = np.where(m.dataset != 'rice', 'pds',
             np.where(m.width == 300, 'D1_field_300px',
             np.where(stem.str.startswith('DSC'), 'D2_whitebg_DSC', 'D3_whitebg_other')))
    return dict(zip(m.sample_id, label))


# ----------------------------------------------------------------------------- metrics

def penalized_ae(gt, pr):
    gt, pr = np.asarray(gt, float), np.asarray(pr, float)
    return np.where(np.isfinite(pr), np.abs(pr - gt), np.maximum(gt, 100 - gt))


def agreement(gt, pr):
    gt, pr = np.asarray(gt, float), np.asarray(pr, float)
    ok = np.isfinite(pr)
    out = dict(n=len(gt), coverage=ok.mean() if len(gt) else np.nan,
               penalized_mae=penalized_ae(gt, pr).mean() if len(gt) else np.nan)
    x, y = gt[ok], pr[ok]
    if len(x) < 3:
        return out
    d = y - x
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(), y.var()                     # population moments, as in Lin (1989)
    sxy = np.mean((x - mx) * (y - my))
    ccc = 2 * sxy / (vx + vy + (mx - my) ** 2) if (vx + vy) > 0 else np.nan
    r = sxy / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan
    sst = ((x - mx) ** 2).sum()
    out.update(mae=np.abs(d).mean(), rmse=np.sqrt(np.mean(d ** 2)), bias=d.mean(),
               loa_low=d.mean() - 1.96 * d.std(ddof=1), loa_high=d.mean() + 1.96 * d.std(ddof=1),
               ccc=ccc, pearson_r=r, cb=ccc / r if r and np.isfinite(r) and r != 0 else np.nan,
               r2=1 - (d ** 2).sum() / sst if sst > 0 else np.nan,
               relative_mae=np.abs(d).mean() / mx if mx > 0 else np.nan)
    return out


def class_scores(cm):
    cm = np.asarray(cm, float).reshape(3, 3)       # rows = ground truth, columns = prediction
    tp = np.diag(cm)
    gt_n, pr_n = cm.sum(1), cm.sum(0)
    iou = np.divide(tp, gt_n + pr_n - tp, out=np.full(3, np.nan), where=(gt_n + pr_n - tp) > 0)
    f1 = np.divide(2 * tp, gt_n + pr_n, out=np.full(3, np.nan), where=(gt_n + pr_n) > 0)
    leaf_tp = cm[1:, 1:].sum()
    leaf_union = cm[1:, :].sum() + cm[:, 1:].sum() - leaf_tp
    return dict(iou_bg=iou[0], iou_healthy=iou[1], iou_lesion=iou[2],
                f1_bg=f1[0], f1_healthy=f1[1], f1_lesion=f1[2],
                iou_whole_leaf=leaf_tp / leaf_union if leaf_union > 0 else np.nan)


def li_grade(s):
    """Area-based grade of Li et al. (2022, Sec. 2.1.4); right-closed cut points 10/25/45/65 %."""
    s = np.asarray(s, float)
    g = np.select([s <= 0, s <= 10, s <= 25, s <= 45, s <= 65], [0, 1, 2, 3, 4], 5)
    return np.where(np.isfinite(s), g, -1)


def grade_scores(gt, pr):
    a, b = li_grade(gt), li_grade(pr)
    out = dict(grade_exact=np.mean(a == b), grade_within1=np.mean(np.abs(a - b) <= 1))
    ok = b >= 0
    try:
        out['grade_qwk'] = cohen_kappa_score(a[ok], b[ok], weights='quadratic') if ok.sum() > 1 else np.nan
    except ValueError:
        out['grade_qwk'] = np.nan
    return out


def mean_sd(rows, keys):
    """rows: one dict per seed (or per fit). Returns mean and sample SD of numeric fields."""
    f = pd.DataFrame(rows)
    num = [c for c in f.columns if c not in keys and pd.api.types.is_numeric_dtype(f[c]) and c != 'seed']
    out = {k: f[k].iloc[0] for k in keys}
    out['n_fits'] = len(f)
    for c in num:
        out[c + '_mean'] = f[c].mean()
        out[c + '_sd'] = f[c].std(ddof=1) if len(f) > 1 else np.nan
    return out


def group_bootstrap_diff(frame, a, b, reps=5000, seed=42, alphas=(0.05,)):
    """Paired difference in penalized MAE (model a minus b), resampling source groups.

    Absolute errors are averaged over seeds per image before resampling. Conditional on
    the fitted models: retraining uncertainty is reported separately via per-seed values.
    """
    per = []
    for m in (a, b):
        g = frame[frame.model == m].copy()
        g['ae'] = penalized_ae(g.gt_severity, g.pred_severity)
        per.append(g.groupby(['sample_id', 'group'], as_index=False).ae.mean().set_index(['sample_id', 'group']).ae)
    d = (per[0] - per[1]).dropna().reset_index()
    groups = [x.ae.to_numpy() for _, x in d.groupby('group')]
    sums = np.array([x.sum() for x in groups]); sizes = np.array([len(x) for x in groups])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), (reps, len(groups)))
    boots = sums[idx].sum(1) / sizes[idx].sum(1)
    out = dict(diff=d.ae.mean(), n_images=len(d), n_groups=len(groups))
    for alpha in alphas:
        lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
        out[f'ci_low_{alpha:g}'], out[f'ci_high_{alpha:g}'] = lo, hi
    return out


# ----------------------------------------------------------------------------- analyses

def agreement_table(df):
    rows = []
    for (ds, model, loss), g in df.groupby(['dataset', 'model', 'loss']):
        for disease, sub in [('ALL', g)] + list(g.groupby('disease')):
            per_seed = [dict(seed=s, **agreement(x.gt_severity, x.pred_severity)) for s, x in sub.groupby('seed')]
            rows.append(mean_sd(per_seed, []) | dict(dataset=ds, model=model, loss=loss, disease=disease))
    cols = ['dataset', 'model', 'loss', 'disease']
    out = pd.DataFrame(rows)
    return out[cols + [c for c in out.columns if c not in cols]]


def zhao_table(df):
    seg = df[(df.dataset == 'pds') & df.cm_0.notna()]
    rows = []
    for model, g in seg.groupby('model'):
        per_seed = []
        for s, x in g.groupby('seed'):
            disease_rows = []
            for disease, y in x.groupby('disease'):
                sc = class_scores(y[CM].sum().to_numpy())
                ag = agreement(y.gt_severity, y.pred_severity)
                disease_rows.append(dict(disease=disease, **sc, r2=ag.get('r2'), rmse=ag.get('rmse')))
                per_seed.append(dict(seed=s, disease=disease, **sc, r2=ag.get('r2'), rmse=ag.get('rmse')))
            d = pd.DataFrame(disease_rows)
            mean_row = d.drop(columns='disease').mean().to_dict()
            mean_row['miou_3class'] = np.mean([mean_row['iou_bg'], mean_row['iou_healthy'], mean_row['iou_lesion']])
            mean_row['mf1_3class'] = np.mean([mean_row['f1_bg'], mean_row['f1_healthy'], mean_row['f1_lesion']])
            per_seed.append(dict(seed=s, disease='MEAN_OVER_DISEASES', **mean_row))
        p = pd.DataFrame(per_seed)
        for disease, y in p.groupby('disease'):
            rows.append(mean_sd(y.drop(columns='disease').to_dict('records'), []) | dict(model=model, disease=disease))
    out = pd.DataFrame(rows)
    return out[['model', 'disease'] + [c for c in out.columns if c not in ('model', 'disease')]]


def li_table(df):
    rice = df[df.dataset == 'rice']
    rows = []
    for model, g in rice.groupby('model'):
        seg = g.cm_0.notna().all()
        per_seed = []
        for s, x in g.groupby('seed'):
            row = dict(seed=s)
            if seg:
                allc = class_scores(x[CM].sum().to_numpy())
                row.update(iou_bg=allc['iou_bg'], iou_leaf_healthy=allc['iou_healthy'])
                for disease in RICE_DISEASES:
                    row[f'iou_lesion_{disease}'] = class_scores(x[x.disease == disease][CM].sum().to_numpy())['iou_lesion']
                row['miou_5class'] = np.mean([row['iou_bg'], row['iou_leaf_healthy']] +
                                             [row[f'iou_lesion_{d}'] for d in RICE_DISEASES])
            for disease, y in [('ALL', x)] + list(x.groupby('disease')):
                for k, v in grade_scores(y.gt_severity, y.pred_severity).items():
                    row[f'{k}_{disease}'] = v
            per_seed.append(row)
        rows.append(mean_sd(per_seed, []) | dict(model=model))
    out = pd.DataFrame(rows)
    return out[['model'] + [c for c in out.columns if c != 'model']]


def paired_table(df):
    rows = []
    for ds, g in df.groupby('dataset'):
        models = sorted(g.model.unique())
        n_comp = len(models) * (len(models) - 1) // 2
        for a, b in itertools.combinations(models, 2):
            res = group_bootstrap_diff(g, a, b, alphas=(0.05, 0.05 / n_comp))
            seed_diffs = []
            for s in sorted(set(g[g.model == a].seed) & set(g[g.model == b].seed)):
                ma = penalized_ae(*g[(g.model == a) & (g.seed == s)][['gt_severity', 'pred_severity']].T.to_numpy()).mean()
                mb = penalized_ae(*g[(g.model == b) & (g.seed == s)][['gt_severity', 'pred_severity']].T.to_numpy()).mean()
                seed_diffs.append(ma - mb)
            rows.append(dict(dataset=ds, model_a=a, model_b=b, n_comparisons=n_comp, **res,
                             per_seed_diffs=';'.join(f'{v:.3f}' for v in seed_diffs),
                             same_sign_all_seeds=bool(len(seed_diffs) and (np.all(np.array(seed_diffs) > 0) or np.all(np.array(seed_diffs) < 0)))))
    out = pd.DataFrame(rows)
    a_col, b_col = f'ci_low_{0.05:g}', f'ci_high_{0.05:g}'
    out['ci95_excludes_0'] = (out[a_col] > 0) | (out[b_col] < 0)
    bon_lo = [c for c in out.columns if c.startswith('ci_low_') and c != a_col]
    bon_hi = [c for c in out.columns if c.startswith('ci_high_') and c != b_col]
    # Bonferroni level differs per dataset (number of models); collapse to one pair of columns.
    out['ci_bonf_low'] = out[bon_lo].bfill(axis=1).iloc[:, 0]
    out['ci_bonf_high'] = out[bon_hi].bfill(axis=1).iloc[:, 0]
    out = out.drop(columns=bon_lo + bon_hi)
    out['ci_bonf_excludes_0'] = (out.ci_bonf_low > 0) | (out.ci_bonf_high < 0)
    return out


def by_source_table(df, labels):
    rice = df[df.dataset == 'rice'].copy()
    rice['source'] = rice.sample_id.map(labels)
    rice_all = pd.concat([rice, rice.assign(disease_level='ALL')], ignore_index=True)
    rice_all['disease_level'] = rice_all['disease_level'].fillna(rice_all['disease'])
    rows = []
    for (model, src, level), g in rice_all.groupby(['model', 'source', 'disease_level']):
        per_seed = []
        for s, x in g.groupby('seed'):
            row = dict(seed=s, **agreement(x.gt_severity, x.pred_severity))
            if x.cm_0.notna().all():
                sc = class_scores(x[CM].sum().to_numpy())
                row.update(iou_lesion=sc['iou_lesion'], iou_whole_leaf=sc['iou_whole_leaf'])
            per_seed.append(row)
        rows.append(mean_sd(per_seed, []) | dict(model=model, source=src, disease=level, n_images=g.sample_id.nunique(),
                                                  diseases=','.join(sorted(g.disease.unique()))))
    out = pd.DataFrame(rows)
    lead = ['model', 'source', 'disease', 'n_images', 'diseases']
    return out[lead + [c for c in out.columns if c not in lead]]


def decomposition_table(df):
    seg = df[df.cm_0.notna()].copy()
    cm = seg[CM].to_numpy(float).reshape(-1, 3, 3)
    gt_les, gt_leaf = cm[:, 2, :].sum(1), cm[:, 1:, :].sum((1, 2))
    pr_les, pr_leaf = cm[:, :, 2].sum(1), cm[:, :, 1:].sum((1, 2))
    seg['ae'] = penalized_ae(seg.gt_severity, seg.pred_severity)
    seg['lesion_only_ae'] = np.abs(np.clip(100 * pr_les / gt_leaf, 0, 100) - seg.gt_severity)
    with np.errstate(divide='ignore', invalid='ignore'):
        den = np.where(pr_leaf > 0, np.clip(100 * gt_les / pr_leaf, 0, 100), np.nan)
    seg['leaf_only_ae'] = np.abs(den - seg.gt_severity)
    seg['lesion_pixel_ratio'] = pr_les / np.maximum(gt_les, 1)
    seg['lesion_on_bg_share'] = cm[:, 0, 2] / np.maximum(pr_les, 1)
    rows = []
    for (ds, model, loss), g in seg.groupby(['dataset', 'model', 'loss']):
        for disease, x in [('ALL', g)] + list(g.groupby('disease')):
            img = x.groupby('sample_id')[['ae', 'lesion_iou']].mean()
            rho = spearmanr(img.lesion_iou, img.ae, nan_policy='omit').statistic if len(img) > 3 else np.nan
            rows.append(dict(dataset=ds, model=model, loss=loss, disease=disease,
                             mae=x.ae.mean(), lesion_only_mae=x.lesion_only_ae.mean(),
                             leaf_only_mae=x.leaf_only_ae.mean(), leaf_only_median=x.leaf_only_ae.median(),
                             lesion_pixel_ratio_mean=x.lesion_pixel_ratio.mean(),
                             lesion_pixel_ratio_median=x.lesion_pixel_ratio.median(),
                             lesion_on_bg_share=x.lesion_on_bg_share.mean(),
                             spearman_iou_vs_abs_error=rho, n_images=x.sample_id.nunique()))
    return pd.DataFrame(rows)


def transfer_table(tr, labels, manifest):
    tr = tr.copy()
    tr['source'] = tr.sample_id.map(labels).fillna('pds')
    rows = []
    # Label-free reference for transfer: predict the source dataset's mean severity for every target image.
    target = manifest.assign(source=manifest.sample_id.map(labels))
    for src_ds, tgt in tr[['source_dataset', 'dataset']].drop_duplicates().itertuples(index=False):
        const = manifest[manifest.dataset == src_ds].gt_severity.mean()
        for src, g in target[target.dataset == tgt].groupby('source'):
            ag = agreement(g.gt_severity, np.full(len(g), const))
            rows.append({**{k + '_mean': v for k, v in ag.items()}, **{k + '_sd': np.nan for k in ag},
                         'n_fits': 1, 'source_dataset': src_ds, 'target_dataset': tgt,
                         'model': 'source_mean_constant', 'target_source': src, 'n_images': len(g)})
    fit = ['model', 'seed', 'source_fold']
    for (src_ds, tgt, model, src), g in tr.groupby(['source_dataset', 'dataset', 'model', 'source']):
        per_fit = []
        for k, x in g.groupby(fit):
            row = dict(**agreement(x.gt_severity, x.pred_severity))
            if x.cm_0.notna().all():
                sc = class_scores(x[CM].sum().to_numpy())
                row.update(iou_lesion=sc['iou_lesion'], iou_whole_leaf=sc['iou_whole_leaf'])
                cm = x[CM].to_numpy(float).reshape(-1, 3, 3)
                gt_leaf, pr_leaf = cm[:, 1:, :].sum((1, 2)), cm[:, :, 1:].sum((1, 2))
                # Per-image medians: how much annotated leaf is called background, and vice versa.
                row.update(leaf_missed_median=np.median((cm[:, 1, 0] + cm[:, 2, 0]) / gt_leaf),
                           background_called_leaf_median=np.median((cm[:, 0, 1] + cm[:, 0, 2]) / np.maximum(cm[:, 0, :].sum(1), 1)),
                           leaf_area_ratio_median=np.median(pr_leaf / gt_leaf),
                           no_leaf_share=np.mean(pr_leaf == 0))
            per_fit.append(row)
        rows.append(mean_sd(per_fit, []) | dict(source_dataset=src_ds, target_dataset=tgt, model=model,
                                                 target_source=src, n_images=g.sample_id.nunique()))
    out = pd.DataFrame(rows)
    lead = ['source_dataset', 'target_dataset', 'model', 'target_source', 'n_images']
    return out[lead + [c for c in out.columns if c not in lead]]


# ----------------------------------------------------------------------------- report

def md_table(frame, cols, fmt='{:.3f}'):
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in frame[cols].iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(fmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else
                         ('' if isinstance(v, (float, np.floating)) else str(v)))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def pm(frame, metric, digits=3):
    def one(m, sd):
        if not np.isfinite(m):
            return ''
        return f'{m:.{digits}f}' if not np.isfinite(sd) else f'{m:.{digits}f} ± {sd:.{digits}f}'
    return pd.Series([one(m, sd) for m, sd in zip(frame[f'{metric}_mean'], frame[f'{metric}_sd'])], index=frame.index)


def write_summary(out, agree, zhao, li, paired, by_src, decomp, trans):
    s = ['# Extra paper analyses', '',
         'Means ± SD over seeds (in-dataset) or over the 15 source fits (transfer). CIs are conditional',
         'group bootstraps on fixed predictions; they do not include retraining variability.', '']
    a = agree.copy()
    a['MAE'] = pm(a, 'mae'); a['CCC'] = pm(a, 'ccc'); a['bias'] = pm(a, 'bias')
    a['LoA'] = a.loa_low_mean.map('{:.2f}'.format) + ' to ' + a.loa_high_mean.map('{:.2f}'.format)
    s += ['## Agreement (pooled over diseases)', '',
          md_table(a[a.disease == 'ALL'], ['dataset', 'model', 'MAE', 'CCC', 'bias', 'LoA']), '',
          '## Agreement per disease', '',
          md_table(a[a.disease != 'ALL'], ['dataset', 'disease', 'model', 'MAE', 'CCC', 'bias', 'LoA']), '']
    if zhao is not None and len(zhao):
        z = zhao[zhao.disease == 'MEAN_OVER_DISEASES'].copy()
        for m in ['iou_bg', 'iou_healthy', 'iou_lesion', 'miou_3class', 'mf1_3class']:
            z[m] = (100 * z[f'{m}_mean']).map('{:.2f}'.format)
        s += ['## PDS in the format of Zhao et al. (2025), %', '',
              'Class IoU averaged over the three diseases. Their split was a single random 60/40 per disease.', '',
              md_table(z, ['model', 'iou_bg', 'iou_healthy', 'iou_lesion', 'miou_3class', 'mf1_3class']), '']
        zd = zhao[zhao.disease != 'MEAN_OVER_DISEASES'].copy()
        zd['R2'] = pm(zd, 'r2'); zd['RMSE'] = pm(zd, 'rmse', 2)
        s += [md_table(zd, ['disease', 'model', 'R2', 'RMSE']), '']
    if li is not None and len(li):
        l = li.copy()
        cols = ['model']
        if 'miou_5class_mean' in l:
            l = l.copy()
            for m in ['iou_bg', 'iou_leaf_healthy', 'miou_5class'] + [f'iou_lesion_{d}' for d in RICE_DISEASES]:
                if f'{m}_mean' in l:
                    l[m] = (100 * l[f'{m}_mean']).map(lambda v: f'{v:.2f}' if np.isfinite(v) else '')
                    cols.append(m)
        for d in ['ALL'] + RICE_DISEASES:
            l[f'grade_{d}'] = (100 * l[f'grade_exact_{d}_mean']).map('{:.1f}'.format)
            cols.append(f'grade_{d}')
        s += ['## Rice in the format of Li et al. (2022), %', '',
              'Lesion IoU is computed on each disease\'s images with one merged lesion class, so it cannot be',
              'penalised for confusing disease types; Li et al. used disease-specific classes. Grade = exact',
              'agreement on their area-based scale (their brown-spot rule also counts lesions; not applied here).', '',
              md_table(l, cols), '']
    p = paired.copy()
    p['CI95'] = p['ci_low_0.05'].map('{:.3f}'.format) + ' to ' + p['ci_high_0.05'].map('{:.3f}'.format)
    s += ['## Paired model comparisons (penalized MAE, a minus b, pp)', '',
          md_table(p, ['dataset', 'model_a', 'model_b', 'diff', 'CI95', 'ci_bonf_excludes_0', 'per_seed_diffs', 'same_sign_all_seeds']), '']
    if by_src is not None and len(by_src):
        b = by_src.copy(); b['MAE'] = pm(b, 'mae'); b['CCC'] = pm(b, 'ccc')
        s += ['## Rice by inferred source collection', '', md_table(b[b.disease == 'ALL'], ['model', 'source', 'n_images', 'diseases', 'MAE', 'CCC']), '',
              '## Rice by source collection and disease', '', md_table(b[b.disease != 'ALL'], ['disease', 'source', 'model', 'n_images', 'MAE', 'CCC']), '']
    d = decomp[decomp.disease != 'ALL']
    s += ['## Where the in-dataset error comes from', '',
          md_table(d, ['dataset', 'disease', 'model', 'mae', 'lesion_only_mae', 'leaf_only_median',
                       'lesion_pixel_ratio_median', 'spearman_iou_vs_abs_error']), '']
    if trans is not None and len(trans):
        t = trans.copy(); t['MAE'] = pm(t, 'mae', 2)
        t['leaf_IoU'] = t.get('iou_whole_leaf_mean', pd.Series(np.nan, index=t.index)).map(lambda v: f'{v:.2f}' if np.isfinite(v) else '')
        for c in ['leaf_missed_median', 'background_called_leaf_median', 'leaf_area_ratio_median', 'no_leaf_share']:
            t[c] = t.get(f'{c}_mean', pd.Series(np.nan, index=t.index)).map(lambda v: f'{v:.2f}' if np.isfinite(v) else '')
        s += ['## Transfer by target source collection', '',
              'leaf_missed / background_called_leaf / leaf_area_ratio: per-image medians, averaged over fits.', '',
              md_table(t, ['source_dataset', 'target_dataset', 'model', 'target_source', 'n_images', 'MAE', 'leaf_IoU',
                           'leaf_missed_median', 'background_called_leaf_median', 'leaf_area_ratio_median', 'no_leaf_share']), '']
    (out / 'SUMMARY.md').write_text('\n'.join(s) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ak-root', type=Path, default=Path('/home/salim/Ak'))
    p.add_argument('--baseline', type=Path, help='Default: <ak-root>/runs/benchmarks/baseline_v1')
    p.add_argument('--loss', default='ce_dice')
    p.add_argument('--manifest', type=Path, help='Default: <ak-root>/data/processed/v1/manifest.csv')
    p.add_argument('--transfer', type=Path, help='Optional all_predictions.csv from the transfer stage')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--include-constants', action='store_true', help='Add constant baselines to the agreement table')
    a = p.parse_args()
    baseline = a.baseline or a.ak_root / 'runs/benchmarks/baseline_v1'
    manifest = pd.read_csv(a.manifest or a.ak_root / 'data/processed/v1/manifest.csv', dtype={'phash': str})
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f'{a.out} is not empty; choose a new --out so earlier results are kept.')
    a.out.mkdir(parents=True, exist_ok=True)

    df = load_baseline(baseline, a.loss)
    if df.sample_id.map(dict(zip(manifest.sample_id, manifest.gt_severity))).sub(df.gt_severity).abs().max() > 1e-6:
        raise ValueError('Ground truth in predictions disagrees with the manifest.')
    if 'cm_0' not in df:
        df[CM] = np.nan
    if 'lesion_iou' not in df:
        df['lesion_iou'] = np.nan
    labels = source_labels(manifest)
    print(f'Loaded {len(df)} prediction rows: ' +
          ', '.join(f'{k[0]}/{k[1]}={v}' for k, v in df.groupby(['dataset', 'model']).size().items()))

    agree_in = df
    if a.include_constants:
        const = load_constants(baseline)
        if const is not None:
            agree_in = pd.concat([df, const.assign(loss=a.loss)], ignore_index=True)
    agree = agreement_table(agree_in);           agree.to_csv(a.out / 'agreement.csv', index=False)
    zhao = zhao_table(df);                       zhao.to_csv(a.out / 'zhao2025_format.csv', index=False)
    li = li_table(df);                           li.to_csv(a.out / 'li2022_format.csv', index=False)
    paired = paired_table(df);                   paired.to_csv(a.out / 'paired_baseline.csv', index=False)
    by_src = by_source_table(df, labels);        by_src.to_csv(a.out / 'rice_by_source.csv', index=False)
    decomp = decomposition_table(df);            decomp.to_csv(a.out / 'decomposition.csv', index=False)
    trans = None
    if a.transfer:
        tr = pd.read_csv(a.transfer)
        if 'cm_0' not in tr:
            tr[CM] = np.nan
        trans = transfer_table(tr, labels, manifest);      trans.to_csv(a.out / 'transfer_by_source.csv', index=False)
    write_summary(a.out, agree, zhao, li, paired, by_src, decomp, trans)
    print(f'Wrote tables and SUMMARY.md to {a.out}')


if __name__ == '__main__':
    sys.exit(main())
