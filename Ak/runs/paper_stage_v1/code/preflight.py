"""Read-only audit of the original completed benchmark before new experiments."""
import pandas as pd
from bootstrap import PROJECT
from stage_common import *

def preflight(base, manifest_path, out):
    from akseverity.data import read_manifest
    from akseverity.common import provenance
    df=read_manifest(manifest_path,verify_files=True)
    manifest_hash=digest(manifest_path)
    env=provenance(); rows=[]; configs={}; sources=set()
    for ds,model,fold,seed,run in configurations(base):
        for name in ['best.pt','DONE.json','config.json','environment.json','test/metrics.json','test/predictions.csv']:
            if not (run/name).is_file():
                raise FileNotFoundError(f'Missing completed baseline artifact: {run/name}')
        c=read_json(run/'config.json'); m=read_json(run/'test/metrics.json')
        if (c['dataset'],c['model'],c['fold'],c['seed']) != (ds,model,fold,seed):
            raise ValueError(f'Baseline configuration mismatch: {run}')
        if c['manifest_sha256']!=manifest_hash or m['manifest_sha256']!=manifest_hash:
            raise ValueError(f'Baseline manifest mismatch: {run}')
        if m['split']!='test' or m['experiment_id']!=c['experiment_id']:
            raise ValueError(f'Baseline evaluation identity mismatch: {run}')
        if read_json(run/'DONE.json')['experiment_id']!=c['experiment_id']:
            raise ValueError(f'Training completion identity mismatch: {run}')
        expected_loss='smooth_l1_beta_0.05' if model=='regressor_r34' else 'ce_dice'
        if c.get('actual_loss')!=expected_loss:
            raise ValueError(f'Unexpected baseline loss: {run}')
        f=checked_predictions(run/'test/predictions.csv',df,ds,fold,c['experiment_id'])
        if not f.evaluation_split.eq('test').all() or not f.seed.eq(seed).all() or not f.test_fold.eq(fold).all():
            raise ValueError(f'Unexpected prediction partition: {run}')
        saved_env=read_json(run/'environment.json')
        if saved_env['packages']!=env['packages']:
            raise ValueError(f'Core package versions differ from baseline: {run}. Restore the original environment.')
        sources.add(c['code_sha256'])
        if model in configs and configs[model]!=c['config']:
            raise ValueError(f'Baseline settings differ across datasets/folds/seeds for {model}')
        configs[model]=c['config']
        rows.append(dict(dataset=ds,model=model,fold=fold,seed=seed,run=str(run),
                         experiment_id=c['experiment_id'],checkpoint_sha256=m['checkpoint_sha256'],
                         predictions_sha256=digest(run/'test/predictions.csv')))
    if sources!={env['code_sha256']}:
        raise ValueError('Original training code differs from baseline. Keep all extension .py files under runs/. Restore original source before the controlled ablation.')
    if set(df.dataset)!=set(DATASETS) or set(df.fold)!=set(range(5)):
        raise ValueError('Expected the frozen two-dataset five-fold manifest.')
    out.mkdir(parents=True,exist_ok=True)
    guard(out/'baseline_identity.json',dict(manifest_sha256=manifest_hash,runs=rows))
    pd.DataFrame(rows).to_csv(out/'baseline_inventory.csv',index=False)
    write_json(out/'preflight.json',dict(manifest_sha256=manifest_hash,n_images=len(df),
        counts=df.groupby('dataset').size().to_dict(),n_completed_runs=len(rows),
        original_code_sha256=env['code_sha256'],environment=env,
        extension_sha256=extension_hash(),baseline_configs=configs))
    print(f'Preflight passed: {len(rows)} runs; {len(df)} images; original code and core versions match.',flush=True)
    return df,configs,rows
