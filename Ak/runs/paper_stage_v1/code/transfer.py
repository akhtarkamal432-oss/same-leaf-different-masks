"""Both source-to-target directions; each saved source fit sees every target image."""
import pandas as pd
from bootstrap import PROJECT
from stage_common import *

def run_transfer(base, manifest, manifest_path, out, device='cuda'):
    out.mkdir(parents=True,exist_ok=True)
    guard(out/'protocol.json',dict(manifest_sha256=digest(manifest_path),models=MODELS,seeds=SEEDS,
        folds=list(range(5)),target_tuning=False,extension_sha256=extension_hash()))
    # Enforce separation against the whole source cohort, stricter than train/val alone.
    source=manifest[manifest.dataset.eq('pds')];target=manifest[manifest.dataset.eq('rice')]
    for field in ['group','pixel_sha256']:
        if set(source[field]) & set(target[field]):
            raise ValueError(f'Cross-dataset overlap in {field}; audit before transfer.')
    summaries=[];all_frames=[];diseases=[]
    for ds,model,fold,seed,run in configurations(base):
        target_ds='rice' if ds=='pds' else 'pds'
        dest=out/f'{ds}_to_{target_ds}'/model/f'fold{fold}_seed{seed}'
        baseline_metrics=read_json(run/'test/metrics.json')
        spec=dict(checkpoint_sha256=baseline_metrics['checkpoint_sha256'],
                  experiment_id=baseline_metrics['experiment_id'],manifest_sha256=digest(manifest_path),target=target_ds)
        guard(dest/'identity.json',spec)
        if not (dest/'metrics.json').exists():
            if digest(run/'best.pt')!=spec['checkpoint_sha256']:
                raise ValueError(f'Checkpoint changed: {run}')
            command([sys.executable,PROJECT/'evaluate.py','--checkpoint',run/'best.pt','--manifest',manifest_path,
                     '--external-dataset',target_ds,'--out',dest,'--device',device])
        m=read_json(dest/'metrics.json')
        if m['checkpoint_sha256']!=spec['checkpoint_sha256'] or m['manifest_sha256']!=spec['manifest_sha256']:
            raise ValueError(f'Existing external evaluation identity differs: {dest}')
        if m['split']!='external_'+target_ds or m['experiment_id']!=spec['experiment_id']:
            raise ValueError(f'Existing external evaluation partition differs: {dest}')
        f=checked_predictions(dest/'predictions.csv',manifest,target_ds,experiment_id=spec['experiment_id'])
        if not f.evaluation_split.eq('external_'+target_ds).all():
            raise ValueError(f'Unexpected transfer prediction label: {dest}')
        f['source_dataset']=ds;f['source_fold']=fold
        all_frames.append(f)
        keys=dict(source_dataset=ds,target_dataset=target_ds,model=model,source_fold=fold,seed=seed)
        summaries.append(dict(**keys,**numeric_metrics(f)))
        for disease,g in f.groupby('disease'):
            diseases.append(dict(**keys,disease=disease,**numeric_metrics(g)))
    all_data=pd.concat(all_frames,ignore_index=True)
    all_data.to_csv(out/'all_predictions.csv',index=False)
    pd.DataFrame(summaries).to_csv(out/'per_source_run.csv',index=False)
    table=mean_sd(summaries,['source_dataset','target_dataset','model'])
    table['n_unique_target_images']=table.target_dataset.map(manifest.groupby('dataset').size())
    table.to_csv(out/'transfer_summary.csv',index=False)
    mean_sd(diseases,['source_dataset','target_dataset','model','disease']).to_csv(out/'disease_summary.csv',index=False)
    paired=[]
    for (src,tgt),g in all_data.groupby(['source_dataset','dataset']):
        for competitor in MODELS:
            if competitor=='segformer_b2':continue
            paired.append(dict(source_dataset=src,target_dataset=tgt,reference='segformer_b2',comparator=competitor,
                **paired_interval(g[g.model.eq('segformer_b2')],g[g.model.eq(competitor)])))
    pd.DataFrame(paired).to_csv(out/'paired_comparisons.csv',index=False)
    write_json(out/'interpretation.json',dict(n_evaluations=len(summaries),n_prediction_rows=len(all_data),
        aggregation='Compute each fitted source model on the full target set, then mean/sample SD across 15 fits. Never pool repeated target images as independent samples.',
        ci='Exploratory paired group bootstrap of image errors averaged across 15 fits; excludes retraining and model-selection uncertainty.',
        scope='Cross-crop/disease/dataset transfer, not a pure acquisition-domain shift. No target fine-tuning, calibration or checkpoint selection.'))

