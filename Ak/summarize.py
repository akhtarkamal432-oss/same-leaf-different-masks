"""Summarize held-out predictions. Separate datasets; never count seeds as independent images."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from akseverity.common import write_json
from akseverity.evaluation import summarize_predictions
from akseverity.metrics import cluster_mae_ci


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    paths = sorted(a.runs.rglob('test/predictions.csv'))
    paths += sorted(a.runs.rglob('*_predictions.csv'))
    if not paths:
        raise SystemExit('No held-out test predictions found. Train/validation metrics are not substituted.')
    frames = [pd.read_csv(path).assign(source_file=str(path)) for path in paths]
    all_data = pd.concat(frames, ignore_index=True)
    if 'evaluation_split' not in all_data or not all_data.evaluation_split.eq('test').all():
        raise ValueError('Summary accepts only explicitly labeled test predictions; validation/external results require separate reports.')
    if all_data.duplicated(['dataset', 'model', 'loss', 'seed', 'sample_id']).any():
        raise ValueError('Duplicate model/seed/image predictions. Point --runs at one benchmark tag.')
    if 'manifest_sha256' not in all_data or all_data.manifest_sha256.isna().any() or all_data.manifest_sha256.nunique() != 1:
        raise ValueError('All benchmark predictions must use one identical audited manifest.')
    # Constant-baseline and regressor frames acquire empty cm columns on concat.
    rows = []; details = {}
    for keys, group in all_data.groupby(['dataset', 'model', 'loss']):
        dataset, model, loss = keys
        if 'cm_0' in group and group.cm_0.isna().all():
            group = group.drop(columns=[c for c in group if c.startswith('cm_')] +
                               (['lesion_iou'] if 'lesion_iou' in group else []))
        # One pooled out-of-fold estimate per seed, rather than averaging fold R2.
        per_seed = []
        for seed, seed_group in group.groupby('seed'):
            m = summarize_predictions(seed_group)
            per_seed.append(dict(seed=int(seed), **{k: v for k, v in m.items() if not isinstance(v, dict)}))
        seed_metrics = pd.DataFrame(per_seed)
        ci = cluster_mae_ci(group)
        row = dict(dataset=dataset, model=model, loss=loss, n_unique_images=group.sample_id.nunique(),
                   n_seeds=len(per_seed), folds=','.join(map(str, sorted(group.test_fold.unique()))),
                   complete_oof=all(set(g.test_fold) == set(range(int(g.n_folds_total.iloc[0])))
                                    for _, g in group.groupby('seed')),
                   conditional_penalized_mae_ci_low=ci[0], conditional_penalized_mae_ci_high=ci[1])
        for metric in ['mae_pp', 'penalized_mae_pp', 'rmse_pp', 'bias_pp', 'r2', 'coverage',
                       'lesion_iou', 'lesion_dice', 'whole_leaf_iou', 'macro_disease_mae_pp']:
            if metric in seed_metrics:
                row[metric + '_mean'] = seed_metrics[metric].mean()
                row[metric + '_sd_seeds'] = seed_metrics[metric].std(ddof=1) if len(per_seed) > 1 else float('nan')
        rows.append(row)
        details['/'.join(keys)] = dict(per_seed=per_seed,
            per_disease={d: summarize_predictions(g) for d, g in group.groupby('disease')},
            interval_note='Conditional image/source-group bootstrap, averaged absolute errors over seeds. Not full retraining uncertainty.')
    a.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows).sort_values(['dataset', 'penalized_mae_pp_mean'])
    table.to_csv(a.out / 'benchmark_summary.csv', index=False)
    write_json(a.out / 'details.json', details)
    all_data.to_csv(a.out / 'all_predictions.csv', index=False)
    print(table[['dataset', 'model', 'loss', 'n_unique_images', 'n_seeds', 'penalized_mae_pp_mean', 'r2_mean']].to_string(index=False))
    print('Check folds and image counts: partial fold runs are diagnostic, not the full benchmark.')


if __name__ == '__main__':
    main()
