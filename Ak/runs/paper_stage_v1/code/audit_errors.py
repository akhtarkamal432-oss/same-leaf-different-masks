"""Reconstruct held-out masks for difficult images; never alter annotations."""
import gc
import numpy as np
import pandas as pd
from PIL import Image
import torch
from bootstrap import PROJECT
from stage_common import *

def run_audit(base, manifest, manifest_path, out, device='cuda', top=12):
    from akseverity.data import make_loader
    from akseverity.evaluation import evaluate_model
    from akseverity.common import resolve_path
    from akseverity.metrics import severity
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    guard(out/'protocol.json',dict(model='segformer_b2',top_per_dataset=top,seeds=SEEDS,
        selection='largest mean penalized absolute error over three held-out seeds',
        manifest_sha256=digest(manifest_path),extension_sha256=extension_hash()))
    originals=[]
    for ds,model,fold,seed,run in configurations(base,['segformer_b2']):
        originals.append(pd.read_csv(run/'test/predictions.csv'))
    predictions=pd.concat(originals,ignore_index=True)
    predictions['error_pp']=penalized_errors(predictions)
    ranked=predictions.groupby(['dataset','sample_id','group','disease','fold'],as_index=False).agg(
        mean_error_pp=('error_pp','mean'),gt_severity=('gt_severity','first'))
    selected=ranked.sort_values(['dataset','mean_error_pp','sample_id'],ascending=[True,False,True]).groupby('dataset').head(top)
    selected.to_csv(out/'selected_cases.csv',index=False)
    records=[]
    for ds,model,fold,seed,run in configurations(base,['segformer_b2']):
        ids=selected[selected.dataset.eq(ds)&selected.fold.eq(fold)].sample_id
        if ids.empty: continue
        target=manifest[manifest.sample_id.isin(ids)].copy()
        dest=out/'predictions'/ds/f'fold{fold}_seed{seed}'
        c,chash=verified_checkpoint(run,digest(manifest_path))
        spec=dict(experiment_id=c['experiment_id'],checkpoint_sha256=chash,sample_ids=sorted(ids.tolist()))
        guard(dest/'identity.json',spec)
        done=dest/'DONE.json'
        if done.exists():
            done_info=read_json(done)
            if done_info['predictions_sha256']!=digest(dest/'predictions.csv'):
                raise ValueError(f'Audit predictions changed: {dest}')
            f=checked_predictions_subset(dest/'predictions.csv',set(ids))
        else:
            model_obj=model_from_checkpoint(c,torch.device(device))
            cfg=dict(c['config']);cfg['workers']=0
            _,f=evaluate_model(model_obj,make_loader(target,cfg,seed=seed),torch.device(device),
                               cfg['amp'],False,dest/'masks')
            f['seed']=seed;f['experiment_id']=c['experiment_id']
            f.to_csv(dest/'predictions.csv',index=False)
            write_json(done,dict(predictions_sha256=digest(dest/'predictions.csv')))
            del model_obj;gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        del c
        f['predicted_mask']=f.sample_id.map(lambda s:str(dest/'masks'/(s+'.png')))
        records.append(f)
    rec=pd.concat(records,ignore_index=True)
    ref=predictions[['sample_id','seed','pred_severity']].rename(columns={'pred_severity':'original_pred_severity'})
    rec=rec.merge(ref,on=['sample_id','seed'],validate='one_to_one')
    rec['recomputed_minus_original_pp']=rec.pred_severity-rec.original_pred_severity
    rec.to_csv(out/'recomputed_cases.csv',index=False)
    palette=np.array([[25,25,25],[46,180,80],[240,65,70]],dtype=np.uint8)
    image_rows=manifest.set_index('sample_id'); paneldir=out/'panels';paneldir.mkdir(exist_ok=True)
    for row in selected.itertuples():
        meta=image_rows.loc[row.sample_id]
        raw=np.asarray(Image.open(resolve_path(meta.image)).convert('RGB'))
        gt=np.asarray(Image.open(resolve_path(meta['mask'])))
        fig,axes=plt.subplots(1,5,figsize=(17,4))
        axes[0].imshow(raw);axes[0].set_title('Image')
        axes[1].imshow(palette[np.minimum(gt,2)])
        axes[1].set_title(f'GT severity {severity(gt):.2f}%\nLeaf {(gt>0).sum():,} | lesion {(gt==2).sum():,}')
        cases=rec[rec.sample_id.eq(row.sample_id)].set_index('seed')
        for ax,seed in zip(axes[2:],SEEDS):
            r=cases.loc[seed]; mask=np.asarray(Image.open(r.predicted_mask))
            overlay=(.55*raw+.45*palette[mask]).astype(np.uint8)
            ax.imshow(overlay)
            ax.set_title(f'Seed {seed}: {r.pred_severity:.2f}% | IoU {r.lesion_iou:.3f}\nLeaf {int(r.pred_leaf_pixels):,} | lesion {int(r.pred_lesion_pixels):,}')
        for ax in axes: ax.axis('off')
        fig.suptitle(f'{row.sample_id}\nMean held-out error {row.mean_error_pp:.2f} pp | green: healthy; red: lesion',fontsize=11)
        fig.tight_layout();fig.savefig(paneldir/(row.sample_id+'.png'),dpi=140);plt.close(fig)
    notes=selected.copy()
    for col in ['annotation_issue','leaf_boundary_issue','lesion_issue','background_issue','reviewer_notes']:
        notes[col]=''
    if not (out/'reviewer_notes.csv').exists(): notes.to_csv(out/'reviewer_notes.csv',index=False)
    write_json(out/'summary.json',dict(n_unique_cases=len(selected),n_predictions=len(rec),
        max_abs_recomputed_difference_pp=float(rec.recomputed_minus_original_pp.abs().max()),
        note='Hard-case selection is descriptive, not an unbiased estimate of visual quality. Dataset unchanged.'))

def checked_predictions_subset(path,expected):
    f=pd.read_csv(path)
    if f.sample_id.duplicated().any() or set(f.sample_id)!=expected:
        raise ValueError(f'Incomplete audit cases: {path}')
    return f

