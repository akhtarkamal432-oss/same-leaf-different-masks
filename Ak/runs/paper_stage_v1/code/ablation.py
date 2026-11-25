"""Thirty new U-Net fits; reuse all thirty original CE+Dice fits as controls."""
from bootstrap import PROJECT
from stage_common import *

def run_ablation(base, manifest, manifest_path, configs, out, device='cuda'):
    import yaml
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(configs['unet_r34']);cfg['loss']='ce_dice_severity'
    if cfg['severity_weight']!=1.0:
        raise ValueError('Expected prespecified severity weight 1.0 in the baseline configuration.')
    guard(out/'protocol.json',dict(config=cfg,baseline=str(Path(base).resolve()),manifest_sha256=digest(manifest_path),
        extension_sha256=extension_hash(),original_trainer_unchanged=True))
    config_path=out/'ablation.yaml'
    if not config_path.exists():config_path.write_text(yaml.safe_dump(cfg,sort_keys=False))
    if yaml.safe_load(config_path.read_text())!=cfg:raise ValueError('Ablation config was changed.')
    new_base=out/'runs'
    for ds,model,fold,seed,run in configurations(new_base,['unet_r34'],'ce_dice_severity'):
        args=[sys.executable,PROJECT/'train.py','--manifest',manifest_path,'--config',config_path,
              '--model',model,'--dataset',ds,'--fold',fold,'--seed',seed,'--loss','ce_dice_severity',
              '--run-dir',run,'--device',device]
        if run.exists():args.append('--resume')
        command(args)
        if not (run/'test/metrics.json').exists():
            command([sys.executable,PROJECT/'evaluate.py','--checkpoint',run/'best.pt',
                     '--manifest',manifest_path,'--out',run/'test','--device',device])
    summarize_ablation(base,new_base,manifest,out)

def summarize_ablation(base,new_base,manifest,out):
    frames=[]
    for loss,root in [('ce_dice',base),('ce_dice_severity',new_base)]:
        for ds,model,fold,seed,run in configurations(root,['unet_r34'],loss):
            cfg=read_json(run/'config.json')
            m=read_json(run/'test/metrics.json')
            if m['experiment_id']!=cfg['experiment_id'] or m['split']!='test':
                raise ValueError(f'Ablation evaluation mismatch: {run}')
            if m['manifest_sha256']!=cfg['manifest_sha256']:
                raise ValueError(f'Ablation manifest mismatch: {run}')
            if loss=='ce_dice_severity' and digest(run/'best.pt')!=m['checkpoint_sha256']:
                raise ValueError(f'Ablation checkpoint changed: {run}')
            f=checked_predictions(run/'test/predictions.csv',manifest,ds,fold,cfg['experiment_id'])
            if not f.loss.eq(loss).all() or not f.seed.eq(seed).all() or not f.evaluation_split.eq('test').all():
                raise ValueError(f'Ablation prediction metadata mismatch: {run}')
            frames.append(f)
    f=pd.concat(frames,ignore_index=True)
    f.to_csv(out/'all_predictions.csv',index=False)
    seeds=[]
    for (ds,loss,seed),g in f.groupby(['dataset','loss','seed']):
        if set(g.test_fold)!=set(range(5)) or g.sample_id.duplicated().any():
            raise ValueError('Incomplete ablation out-of-fold predictions.')
        seeds.append(dict(dataset=ds,loss=loss,seed=seed,**numeric_metrics(g)))
    pd.DataFrame(seeds).to_csv(out/'per_seed.csv',index=False)
    mean_sd(seeds,['dataset','loss']).rename(columns={'n_fitted_runs':'n_seeds'}).to_csv(out/'ablation_summary.csv',index=False)
    paired=[]
    for ds,g in f.groupby('dataset'):
        paired.append(dict(dataset=ds,comparison='CE+Dice+severity minus CE+Dice',
            **paired_interval(g[g.loss.eq('ce_dice_severity')],g[g.loss.eq('ce_dice')])))
    pd.DataFrame(paired).to_csv(out/'paired_comparisons.csv',index=False)
    write_json(out/'interpretation.json',dict(new_training_runs=30,reused_baseline_runs=30,
        selection='Validation penalized MAE only; test evaluated after each fit.',
        ci='Conditional paired group bootstrap; not a formal full-retraining significance test.',
        claim='The loss was specified in the original project; effectiveness and novelty are hypotheses, not assumptions.'))
