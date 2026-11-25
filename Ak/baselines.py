"""Training-only constant baselines; disease-specific predictors assume a known disease label."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from akseverity.common import ROOT, write_json, digest
from akseverity.data import read_manifest, split_frame
from akseverity.evaluation import summarize_predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=ROOT / 'data/processed/v1/manifest.csv')
    p.add_argument('--dataset', choices=['pds', 'rice', 'all'], default='pds')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    df = read_manifest(a.manifest)
    train, val, test = split_frame(df, a.dataset, a.fold)
    target = test if a.split == 'test' else val
    if (a.out / 'metrics.json').exists():
        raise FileExistsError(a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    result = {}
    for method in ['global_mean', 'global_median', 'disease_mean', 'disease_median']:
        reducer = 'median' if method.endswith('median') else 'mean'
        f = target.copy()
        constant = getattr(train.gt_severity, reducer)()
        if method.startswith('disease'):
            values = train.groupby('disease').gt_severity.agg(reducer)
            f['pred_severity'] = f.disease.map(values).fillna(constant)
        else:
            f['pred_severity'] = constant
        f['model'] = method; f['seed'] = -1; f['test_fold'] = a.fold
        f['evaluation_split'] = a.split
        f['manifest_sha256'] = digest(a.manifest)
        f['n_folds_total'] = int(df.fold.max()) + 1
        f['loss'] = 'none'; f.to_csv(a.out / (method + '_predictions.csv'), index=False)
        result[method] = summarize_predictions(f)
        print(f'{method}: {result[method]["mae_pp"]:.3f} pp MAE')
    write_json(a.out / 'metrics.json', result)


if __name__ == '__main__':
    main()
