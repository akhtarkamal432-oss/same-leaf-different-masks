from __future__ import annotations
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from bootstrap import PROJECT, STAGE
from akseverity.common import digest, object_digest, write_json

MODELS = ['unet_r34', 'deeplabv3plus_r34', 'linknet_r18', 'segformer_b2', 'regressor_r34']
SEEDS = [42, 123, 2024]
DATASETS = ['pds', 'rice']

def read_json(path):
    return json.loads(Path(path).read_text())

def extension_hash():
    return object_digest({p.name: digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))})

def run_path(base, dataset, model, fold, seed, loss='ce_dice'):
    return Path(base) / dataset / model / loss / f'fold{fold}_seed{seed}'

def configurations(base, models=MODELS, loss='ce_dice'):
    for ds in DATASETS:
        for model in models:
            for fold in range(5):
                for seed in SEEDS:
                    yield ds, model, fold, seed, run_path(base, ds, model, fold, seed, loss)

def command(args):
    print('\nRUN:', ' '.join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), check=True, cwd=PROJECT)

def guard(path, spec):
    """Same output location may resume only the exact same recorded protocol."""
    path = Path(path)
    if path.exists():
        if read_json(path) != spec:
            raise ValueError(f'Protocol changed: {path}. Use a new --out directory.')
    else:
        write_json(path, spec)

def verified_checkpoint(run, manifest_hash):
    import torch
    ckpt_path = Path(run) / 'best.pt'
    actual_hash = digest(ckpt_path)
    metrics = read_json(Path(run) / 'test/metrics.json')
    if actual_hash != metrics['checkpoint_sha256']:
        raise ValueError(f'Checkpoint differs from baseline test evaluation: {ckpt_path}')
    c = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    cfg = read_json(Path(run) / 'config.json')
    if c['experiment_id'] != cfg['experiment_id'] or c['manifest_sha256'] != manifest_hash:
        raise ValueError(f'Checkpoint identity/manifest mismatch: {ckpt_path}')
    for key, ck in [('model','model_name'), ('dataset','dataset'), ('seed','seed'), ('fold','fold')]:
        if c[ck] != cfg[key]:
            raise ValueError(f'Checkpoint {ck} mismatch: {ckpt_path}')
    return c, actual_hash

def model_from_checkpoint(c, device):
    from akseverity.models import build_model
    model = build_model(c['model_name'], False, c.get('architecture'))
    model.load_state_dict(c['model_state'], strict=True)
    return model.to(device).eval()

def penalized_errors(frame):
    gt, pr = frame.gt_severity.to_numpy(), frame.pred_severity.to_numpy()
    return np.where(np.isfinite(pr), abs(pr-gt), np.maximum(gt,100-gt))

def paired_interval(a, b, repeats=10000, seed=20261005):
    """Fixed-prediction paired group bootstrap, A minus B; average errors, not predictions."""
    def collapse(f):
        f = f.copy(); f['err'] = penalized_errors(f)
        return f.groupby(['sample_id','group'],as_index=False).err.mean()
    x, y = collapse(a), collapse(b)
    m = x.merge(y,on=['sample_id','group'],suffixes=('_a','_b'),validate='one_to_one')
    if len(m) != len(x) or len(m) != len(y):
        raise ValueError('Paired comparison requires identical images and groups.')
    m['delta'] = m.err_a-m.err_b
    clusters = m.groupby('group').delta.agg(['sum','size'])
    rng=np.random.default_rng(seed); boot=[]
    for start in range(0,repeats,1000):
        idx=rng.integers(0,len(clusters),(min(1000,repeats-start),len(clusters)))
        boot.extend(clusters['sum'].to_numpy()[idx].sum(1)/clusters['size'].to_numpy()[idx].sum(1))
    lo,hi=np.quantile(boot,[.025,.975])
    return dict(difference_pp=float(m.delta.mean()),conditional_ci_low=float(lo),
                conditional_ci_high=float(hi),n_unique_images=len(m),n_groups=len(clusters))

def checked_predictions(path, manifest, dataset, fold=None, experiment_id=None):
    f=pd.read_csv(path)
    expected=manifest[manifest.dataset.eq(dataset)]
    if fold is not None:
        expected=expected[expected.fold.eq(fold)]
    if f.sample_id.duplicated().any() or set(f.sample_id)!=set(expected.sample_id):
        raise ValueError(f'Incomplete or duplicate image coverage: {path}')
    x=f.set_index('sample_id'); y=expected.set_index('sample_id').loc[x.index]
    for col in ['dataset','disease','group','fold']:
        if not x[col].astype(str).eq(y[col].astype(str)).all():
            raise ValueError(f'{col} mismatch: {path}')
    if not np.allclose(x.gt_severity,y.gt_severity,rtol=0,atol=1e-9):
        raise ValueError(f'Ground-truth mismatch: {path}')
    if experiment_id and not f.experiment_id.eq(experiment_id).all():
        raise ValueError(f'Experiment ID mismatch: {path}')
    return f

def numeric_metrics(frame):
    from akseverity.evaluation import summarize_predictions
    if 'cm_0' in frame and frame.cm_0.isna().all():
        frame=frame.drop(columns=[c for c in frame if c.startswith('cm_') or c=='lesion_iou'])
    return {k:v for k,v in summarize_predictions(frame).items() if not isinstance(v,dict)}

def mean_sd(records, keys):
    frame=pd.DataFrame(records); out=[]
    for name,g in frame.groupby(keys,dropna=False):
        name=name if isinstance(name,tuple) else (name,)
        row=dict(zip(keys,name)); row['n_fitted_runs']=len(g)
        for col in ['mae_pp','penalized_mae_pp','rmse_pp','bias_pp','r2','coverage','lesion_iou','lesion_dice','whole_leaf_iou','macro_image_lesion_iou']:
            if col in g:
                row[col+'_mean']=g[col].mean();row[col+'_sd']=g[col].std(ddof=1)
        out.append(row)
    return pd.DataFrame(out)

