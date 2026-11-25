"""Produce separate measured tables and accuracy/efficiency plots for a paper."""
import shutil
import pandas as pd
import numpy as np
from bootstrap import PROJECT,STAGE
from stage_common import *

def table_files(frame,stem):
    frame.to_csv(stem.with_suffix('.csv'),index=False)
    stem.with_suffix('.tex').write_text(frame.to_latex(index=False,float_format=lambda x:f'{x:.4f}',escape=True))

def pareto_flags(frame,x,y):
    """Minimize both coordinates; tied points remain on the descriptive frontier."""
    v=frame[[x,y]].to_numpy(float)
    return np.array([not np.any(np.all(v<=a,axis=1)&np.any(v<a,axis=1)) for a in v])

def make_report(base,manifest,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=out/'paper';dest.mkdir(parents=True,exist_ok=True)
    per_seed=[]
    for ds in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                parts=[pd.read_csv(run_path(base,ds,model,fold,seed)/'test/predictions.csv') for fold in range(5)]
                f=pd.concat(parts,ignore_index=True)
                if f.sample_id.duplicated().any():raise ValueError('Duplicate baseline OOF images.')
                per_seed.append(dict(dataset=ds,model=model,seed=seed,**numeric_metrics(f)))
    acc=mean_sd(per_seed,['dataset','model']).rename(columns={'n_fitted_runs':'n_seeds'})
    acc['n_unique_images']=acc.dataset.map(manifest.groupby('dataset').size())
    table_files(acc,dest/'baseline_accuracy')
    available=[]
    for name,path in [('transfer',out/'transfer/transfer_summary.csv'),('ablation',out/'ablation/ablation_summary.csv')]:
        if path.exists():
            table_files(pd.read_csv(path),dest/name);available.append(name)
    if (out/'efficiency/complexity.csv').exists():
        comp=pd.read_csv(out/'efficiency/complexity.csv');timing=pd.read_csv(out/'efficiency/gpu_timing.csv')
        table_files(comp,dest/'complexity_by_resolution')
        table_files(timing,dest/'gpu_timing')
        table_files(pd.read_csv(out/'efficiency/pipeline_timing.csv'),dest/'pipeline_timing')
        # Accuracy is only joined to timing/computation at the original 640 input size.
        sizes={read_json(run_path(base,'pds',m,0,42)/'config.json')['config']['image_size'] for m in MODELS}
        if len(sizes)!=1:raise ValueError('Cannot combine models with different accuracy input sizes.')
        size=sizes.pop()
        main=comp[comp.input_size.eq(size)][['model','parameters_m','gmacs_linear_algebra','traced_gflops_fma1','traced_gflops_fma2','count_status']]
        for precision in timing.precision.unique():
            t=timing[timing.input_size.eq(size)&timing.precision.eq(precision)&timing.batch_size.eq(1)&timing.status.eq('ok')]
            merged=acc.merge(main,on='model',validate='many_to_one').merge(t[['model','gpu_median_batch_ms','gpu_p95_batch_ms','peak_allocated_mib']],on='model',validate='many_to_one')
            merged['timing_precision']=precision
            merged['accuracy_precision']='baseline checkpoint config (BF16 in the supplied benchmark)'
            table_files(merged,dest/f'accuracy_efficiency_{precision}')
            # BF16 is the main accuracy-matched precision. FP32 is a supplementary timing condition.
            if precision=='bf16':
                fig,axes=plt.subplots(1,2,figsize=(12,5))
                frontier=[]
                for ax,ds in zip(axes,DATASETS):
                    g=merged[merged.dataset.eq(ds)].copy()
                    g['descriptive_pareto']=pareto_flags(g,'gpu_median_batch_ms','penalized_mae_pp_mean')
                    frontier.append(g)
                    colors=['#2469a2','#dd8532','#429269','#a554ad','#666666']
                    markers=['o','s','^','D','v']
                    for model,color,marker in zip(MODELS,colors,markers):
                        r=g[g.model.eq(model)]
                        ax.errorbar(r.gpu_median_batch_ms,r.penalized_mae_pp_mean,yerr=r.penalized_mae_pp_sd,
                                    fmt=marker,capsize=3,color=color,label=model,markersize=7)
                    ax.set(xlabel='Batch-1 model latency (median ms)',ylabel='Severity penalized MAE (pp)',title=ds.upper())
                    ax.margins(x=.25,y=.2);ax.grid(alpha=.2)
                fig.suptitle('Accuracy and measured BF16 inference cost on the same GPU')
                handles,labels=axes[0].get_legend_handles_labels()
                fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,fontsize=9)
                fig.tight_layout(rect=(0,.12,1,.95));fig.savefig(dest/'accuracy_latency.png',dpi=180);fig.savefig(dest/'accuracy_latency.pdf');plt.close(fig)
                pd.concat(frontier).to_csv(dest/'descriptive_pareto.csv',index=False)
        available.append('efficiency')
    for name in ['LITERATURE_COMPARISON.md','METRIC_PROTOCOL.md']:
        shutil.copyfile(STAGE/name,dest/name)
    shutil.copyfile(STAGE/'literature_context.csv',dest/'literature_context.csv')
    lines=['# Paper-stage results','',f'Baseline: {len(per_seed)} pooled model/dataset/seed metrics from 150 fits.',
        '','Completed additions: '+(', '.join(available) or 'none yet')+'.',
        '', 'CSV tables retain full precision; LaTeX tables round to four decimals.',
        '','## Interpretation',
        '- Baseline SD is across three seeds after pooling the five test folds within each seed.',
        '- Transfer SD is across 15 source fits, evaluated on the same target images. It is not 15 independent target datasets.',
        '- Ablation CIs are exploratory fixed-prediction paired group intervals. Training/selection uncertainty is not fully captured.',
        '- Timing SD reflects repeated measurement windows, not seed variability. Read metric scopes before comparing FPS.',
        '- Pareto membership is descriptive and uses point estimates; it is not a statistical superiority claim.',
        '- The 512 table is a supplementary computation measurement. No 512-resolution accuracy is inferred from 640-resolution tests.',
        '- Literature numbers are separately attributed in LITERATURE_COMPARISON.md and are not appended to the measured leaderboard.',
        '', '## Paper framing',
        'The completed baseline supports an empirical comparison. Standard model rankings alone do not establish a new method or state of the art. The paper should make a precise contribution through the annotation/duplicate audit, paired severity-versus-localization analysis, external transfer, and controlled loss/efficiency trade-offs. Report negative ablation or transfer results. Additional experiments chosen after inspecting test results are exploratory; use independent data for confirmation.',
        '', '## Remaining human work',
        '- Inspect audit/panels and fill audit/reviewer_notes.csv; investigate without silently altering the locked cohort.',
        '- Check unsupported FLOP operators and the hardware snapshots before quoting cost measurements.',
        '- Read the original papers and align task labels, splits, resolution, pretraining and counting conventions before making cross-paper claims.',
        '- Decide whether the contribution is strong enough for the intended venue after transfer and ablation results are available.']
    (dest/'RESULTS_README.md').write_text('\n'.join(lines)+'\n')
    print(f'Paper tables and figures: {dest}',flush=True)
