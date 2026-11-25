"""Paper figures from saved predictions (CPU only; nothing is retrained or re-evaluated).

Writes eight PDF figures into --out:
  fig_severity_distribution.pdf  Annotated severity per disease and rice source collection, with the
                              constants used as transfer references
  fig_bland_altman.pdf        Bland-Altman plots, one segmentation model vs direct regression, both datasets
  fig_repeatability.pdf       Per pair: model-vs-annotation against annotation-vs-annotation disagreement
  fig_iou_vs_error.pdf        Per image: lesion IoU against absolute severity error, one panel per disease
  fig_bb_by_collection.pdf    Rice bacterial blight: in-dataset MAE per inferred source collection and model
  fig_transfer_penalized.pdf  Cross-dataset full-cohort penalized MAE per target collection (images without
                              a predicted leaf count at the maximum error), with the source-mean constant
  fig_transfer.pdf            The same with conditional MAE (images with a predicted leaf only)
  fig_accuracy_latency.pdf    In-dataset MAE against batch-1 BF16 GPU latency, with U-Net-R34 trained with
                              the severity-consistency term

Run from Ak_extra with Ak's environment, for example:
  /home/salim/Ak/.venv/bin/python make_figures.py --out /home/salim/paper_wacv/figures

Keep this file OUTSIDE Ak/: Ak's run identity hashes every .py file under Ak/.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from paper_analysis import load_baseline, penalized_ae, source_labels

SINGLE, DOUBLE = 3.25, 6.875          # column widths in inches (WACV / IEEE two-column)
NAMES = {'unet_r34': 'U-Net-R34', 'deeplabv3plus_r34': 'DeepLabV3+-R34', 'linknet_r18': 'LinkNet-R18',
         'segformer_b2': 'SegFormer-B2', 'regressor_r34': 'Direct regression'}
DISEASES = {'soybean_bacterial_blight': 'Soybean bacterial blight', 'wheat_stripe_rust': 'Wheat stripe rust',
            'cedar_apple_rust': 'Cedar apple rust', 'rice_bacterial_blight': 'Rice bacterial blight',
            'rice_blast': 'Rice blast', 'rice_brown_spot': 'Rice brown spot'}
COLOURS = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e', '#e6ab02']
DIS_COLOUR = dict(zip(DISEASES, COLOURS))
MODEL_COLOUR = dict(zip(NAMES, COLOURS))
MODEL_MARKER = dict(zip(NAMES, ['o', 's', '^', 'D', 'v']))
COLLECTIONS = {'D1_field_300px': 'D1 (field)', 'D2_whitebg_DSC': 'D2 (white bg.)', 'D3_whitebg_other': 'D3 (white bg.)'}
SHORT = {'soybean_bacterial_blight': 'Soybean bact. blight', 'wheat_stripe_rust': 'Wheat stripe rust',
         'cedar_apple_rust': 'Cedar apple rust', 'rice_bacterial_blight': 'Rice bact. blight',
         'rice_blast': 'Rice blast', 'rice_brown_spot': 'Rice brown spot'}


def style():
    plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'legend.fontsize': 6,
                         'xtick.labelsize': 6, 'ytick.labelsize': 6, 'font.family': 'serif',
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                         'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})


def seed_mean(df):
    """One row per image and model: predictions and lesion IoU averaged over seeds."""
    cols = {'pred_severity': 'mean', 'gt_severity': 'first', 'disease': 'first', 'dataset': 'first'}
    if 'lesion_iou' in df:
        cols['lesion_iou'] = 'mean'
    return df.groupby(['model', 'sample_id'], as_index=False).agg(cols)


def bland_altman(base, seg_model, out):
    img = seed_mean(base)
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.0))
    for ax, (ds, model) in zip(axes, [('pds', seg_model), ('pds', 'regressor_r34'),
                                      ('rice', seg_model), ('rice', 'regressor_r34')]):
        d = img[(img.dataset == ds) & (img.model == model)]
        mean, diff = (d.pred_severity + d.gt_severity) / 2, d.pred_severity - d.gt_severity
        for dis in [k for k in DISEASES if k in set(d.disease)]:
            m = d.disease == dis
            ax.scatter(mean[m], diff[m], s=3, alpha=.6, color=DIS_COLOUR[dis], label=DISEASES[dis], lw=0)
        bias, sd = diff.mean(), diff.std(ddof=1)
        for y, ls in [(bias, '-'), (bias - 1.96 * sd, '--'), (bias + 1.96 * sd, '--')]:
            ax.axhline(y, color='k', lw=.6, ls=ls)
        ax.set_title(f'{ds.upper() if ds == "pds" else "Rice"}: {NAMES.get(model, model)}\n'
                     f'bias {bias:+.2f}, LoA {bias - 1.96 * sd:.1f} to {bias + 1.96 * sd:.1f}', fontsize=6.5)
    axes[0].set_ylabel('Predicted $-$ annotated (pp)')
    for a, b in [(0, 1), (2, 3)]:                      # same y-range within a dataset
        lo = min(axes[a].get_ylim()[0], axes[b].get_ylim()[0]); hi = max(axes[a].get_ylim()[1], axes[b].get_ylim()[1])
        axes[a].set_ylim(lo, hi); axes[b].set_ylim(lo, hi)
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.subplots_adjust(left=.085, right=.995, top=.84, bottom=.30, wspace=.32)
    fig.supxlabel('Mean of predicted and annotated severity (%)', fontsize=7, y=.13)
    fig.legend(handles.values(), handles.keys(), loc='lower center', ncol=6, markerscale=2.5, frameon=False,
               handletextpad=.1, columnspacing=1.0, bbox_to_anchor=(.5, 0))
    fig.savefig(out / 'fig_bland_altman.pdf'); plt.close(fig)


def repeatability(nf_dir, models, out):
    pairs = pd.read_csv(nf_dir / 'pairs.csv')
    preds = pd.concat([pd.read_csv(p) for p in sorted((nf_dir / 'predictions').glob('*/*.csv'))], ignore_index=True)
    preds['ae'] = penalized_ae(preds.gt_severity, preds.pred_severity)
    per = preds.groupby(['model', 'sample_id']).ae.mean()
    fig, ax = plt.subplots(figsize=(SINGLE, 2.3))
    markers = ['o', 's', '^', 'D', 'v']
    for i, model in enumerate(m for m in models if m in per.index.get_level_values(0)):
        e = per.loc[model]
        y = (pairs.sample_a.map(e) + pairs.sample_b.map(e)) / 2
        ax.scatter(pairs.abs_diff_ab, y, s=10, marker=markers[i % 5], facecolor='none',
                   edgecolor=COLOURS[i % 6], lw=.7, label=NAMES.get(model, model))
    xs = pairs.abs_diff_ab.to_numpy(); xs = xs[xs > 0]
    ys = np.concatenate([c.get_offsets()[:, 1] for c in ax.collections]); ys = ys[np.isfinite(ys) & (ys > 0)]
    xlim, ylim = [xs.min() / 1.6, xs.max() * 1.6], [ys.min() / 1.6, ys.max() * 1.6]
    line = [min(xlim[0], ylim[0]), max(xlim[1], ylim[1])]
    ax.plot(line, line, color='k', lw=.6, ls='--', label='Equal disagreement')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_xlabel('Disagreement between the two annotations (pp)')
    ax.set_ylabel('Model vs. annotation (pp)')
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=2, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(out / 'fig_repeatability.pdf'); plt.close(fig)


def iou_vs_error(base, seg_model, out):
    """Per image (seed-averaged): lesion IoU against absolute severity error; PDS left, rice right."""
    d = base[base.model == seg_model].copy()
    d['ae'] = penalized_ae(d.gt_severity, d.pred_severity)
    img = d.groupby('sample_id', as_index=False).agg(ae=('ae', 'mean'), iou=('lesion_iou', 'mean'),
                                                     disease=('disease', 'first'))
    pds = [k for k in list(DISEASES)[:3] if k in set(img.disease)]
    rice = [k for k in list(DISEASES)[3:] if k in set(img.disease)]
    fig, axes = plt.subplots(3, 2, figsize=(SINGLE, 3.9))
    for col, group in enumerate([pds, rice]):
        for row in range(3):
            ax = axes[row, col]
            if row >= len(group):
                ax.axis('off'); continue
            dis = group[row]
            x, c = img[img.disease == dis], DIS_COLOUR[dis]
            rho = spearmanr(x.iou, x.ae, nan_policy='omit').statistic
            ax.scatter(x.iou, x.ae, s=4, alpha=.7, color=c, lw=0)
            ax.set_title(SHORT[dis], pad=2)
            ax.text(.03, .95, f'$\\rho_s$ = {rho:.2f}'.replace('-', '\u2212'), transform=ax.transAxes,
                    ha='left', va='top', fontsize=6)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.3 * x.ae.max() if x.ae.max() > 0 else 1)     # headroom keeps the label off the data
            if row == 2:
                ax.set_xlabel('Lesion IoU')
            if col == 0:
                ax.set_ylabel('Abs. error (pp)')
    fig.tight_layout(h_pad=.5, w_pad=.6)
    fig.savefig(out / 'fig_iou_vs_error.pdf'); plt.close(fig)


def severity_distribution(manifest, out):
    """Annotated severity per disease and, for rice, per inferred source collection.

    Dashed lines: the constant each target receives in the transfer table, i.e. the mean severity of the
    other dataset (rice mean over PDS rows, PDS mean over rice rows)."""
    m = manifest.assign(collection=manifest.sample_id.map(source_labels(manifest)))
    pds_mean = m[m.dataset == 'pds'].gt_severity.mean()
    rice_mean = m[m.dataset == 'rice'].gt_severity.mean()
    rows = [(SHORT[k], m[(m.dataset == 'pds') & (m.disease == k)].gt_severity, DIS_COLOUR[k], 'pds')
            for k in list(DISEASES)[:3]]
    rows += [(SHORT[k], m[(m.dataset == 'rice') & (m.disease == k)].gt_severity, DIS_COLOUR[k], 'rice')
             for k in list(DISEASES)[3:]]
    rows += [(COLLECTIONS[c].replace(' (', ', ').rstrip(')'), m[(m.dataset == 'rice') & (m.collection == c)].gt_severity,
              '#555555', 'rice') for c in COLLECTIONS]
    ypos = [8.6, 7.6, 6.6, 5.0, 4.0, 3.0, 1.4, 0.4, -0.6]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(SINGLE, 2.7))
    for y, (label, v, c, ds) in zip(ypos, rows):
        ax.scatter(v, y + rng.uniform(-.22, .22, len(v)), s=3, color=c, alpha=.45, lw=0, zorder=2)
        ax.boxplot(v, positions=[y], vert=False, widths=.55, whis=(5, 95), showfliers=False, zorder=3,
                   medianprops=dict(color='black', lw=.9), boxprops=dict(lw=.7), whiskerprops=dict(lw=.7),
                   capprops=dict(lw=.7))
    for (lo, hi), value in [((6.1, 9.1), rice_mean), ((2.5, 5.5), pds_mean), ((-1.1, 1.9), pds_mean)]:
        line, = ax.plot([value, value], [lo, hi], ls='--', lw=.7, color='black', zorder=1)
    ax.legend([line], ['Transfer constant'], loc='center right', frameon=False, fontsize=5.5, handlelength=1.6,
              bbox_to_anchor=(1.0, (9.35 + 1.2) / 10.9))
    ax.set_yticks(ypos)
    ax.set_yticklabels([f'{label} ({len(v)})' for label, v, _, _ in rows])
    for y, text in [(9.35, 'PDS'), (5.75, 'Rice, by disease'), (2.15, 'Rice, by source collection')]:
        ax.text(-1, y, text, fontsize=6, fontweight='bold', va='center', ha='left')
    ax.set_xlim(-1, 100)
    ax.set_ylim(-1.2, 9.7)
    ax.set_xlabel('Annotated severity (%)')
    ax.grid(axis='x', lw=.3, alpha=.5)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    fig.tight_layout()
    fig.savefig(out / 'fig_severity_distribution.pdf'); plt.close(fig)


def accuracy_latency(stage_paper, out):
    """In-dataset MAE (mean and SD over seeds) against batch-1 BF16 median GPU latency, per dataset.

    The open marker is U-Net-R34 trained with the severity-consistency term; it has the same network and
    therefore the latency of U-Net-R34."""
    timing = pd.read_csv(stage_paper / 'gpu_timing.csv')
    timing = timing[(timing.precision == 'bf16') & (timing.batch_size == 1)].set_index('model').gpu_median_batch_ms
    acc = pd.read_csv(stage_paper / 'baseline_accuracy.csv')
    abl = pd.read_csv(stage_paper / 'ablation.csv')
    fig, axes = plt.subplots(1, 2, figsize=(SINGLE, 1.95))
    for ax, ds in zip(axes, ['pds', 'rice']):
        a = acc[acc.dataset == ds].set_index('model')
        for model in NAMES:
            if model in a.index and model in timing.index:
                ax.errorbar(timing[model], a.loc[model, 'mae_pp_mean'], yerr=a.loc[model, 'mae_pp_sd'],
                            fmt=MODEL_MARKER[model], color=MODEL_COLOUR[model], ms=4, elinewidth=.8, capsize=1.5,
                            label=NAMES[model])
        v = abl[(abl.dataset == ds) & (abl.loss == 'ce_dice_severity')]
        if len(v) and 'unet_r34' in timing.index:
            x, y0, y1 = timing['unet_r34'], a.loc['unet_r34', 'mae_pp_mean'], v.mae_pp_mean.iloc[0]
            ax.errorbar(x, y1, yerr=v.mae_pp_sd.iloc[0], fmt='o', mfc='white', color=MODEL_COLOUR['unet_r34'],
                        ms=4, elinewidth=.8, capsize=1.5, label='U-Net-R34 + severity term')
            if abs(y1 - y0) > .1:
                ax.annotate('', xy=(x + .9, y1), xytext=(x + .9, y0),
                            arrowprops=dict(arrowstyle='->', lw=.6, color=MODEL_COLOUR['unet_r34']))
        ax.set_title('PDS' if ds == 'pds' else 'Rice', pad=2)
        ax.set_xlim(0, 20)
        ax.set_xlabel('Latency (ms)')
        ax.grid(lw=.3, alpha=.5)
    axes[0].set_ylabel('MAE (pp)')
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, fontsize=5.5, loc='lower center', bbox_to_anchor=(.5, .98),
               columnspacing=.8, handletextpad=.3)
    fig.tight_layout()
    fig.savefig(out / 'fig_accuracy_latency.pdf'); plt.close(fig)


def bb_by_collection(table, out):
    """Rice bacterial blight: in-dataset MAE (mean and SD over the three seeds) per source collection."""
    t = pd.read_csv(table)
    t = t[t.disease == 'rice_bacterial_blight']
    cols = [c for c in COLLECTIONS if c in set(t.source)]
    models = [m for m in NAMES if m in set(t.model)]
    fig, ax = plt.subplots(figsize=(SINGLE, 1.9))
    step = .6 / max(len(models) - 1, 1)
    for i, model in enumerate(models):
        r = t[t.model == model].set_index('source').reindex(cols)
        x = np.arange(len(cols)) + (i - (len(models) - 1) / 2) * step
        ax.errorbar(x, r.mae_mean, yerr=r.mae_sd, fmt=MODEL_MARKER[model], color=MODEL_COLOUR[model], ms=3.5,
                    mfc='white', mew=.9, elinewidth=.8, capsize=1.5, lw=0, label=NAMES[model])
    n = t.drop_duplicates('source').set_index('source').n_images
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f'{COLLECTIONS[c]}\n{int(n[c])} images' for c in cols])
    ax.set_xlim(-.6, len(cols) - .4)
    ax.set_ylim(0, None)
    ax.set_ylabel('Bacterial-blight MAE (pp)')
    ax.grid(axis='y', lw=.3, alpha=.5)
    ax.legend(frameon=False, ncol=3, fontsize=5.5, loc='lower center', bbox_to_anchor=(.5, 1.0),
              columnspacing=.8, handletextpad=.3)
    fig.tight_layout()
    fig.savefig(out / 'fig_bb_by_collection.pdf'); plt.close(fig)


def transfer(table, out, metric='mae_mean', name='fig_transfer.pdf', ylabel='MAE (pp)'):
    """metric 'mae_mean': conditional MAE; 'penalized_mae_mean': full-cohort penalized MAE."""
    t = pd.read_csv(table)
    labels = {('rice', 'pds'): 'Rice $\\rightarrow$ PDS', ('pds', 'D1_field_300px'): 'PDS $\\rightarrow$ D1',
              ('pds', 'D2_whitebg_DSC'): 'PDS $\\rightarrow$ D2', ('pds', 'D3_whitebg_other'): 'PDS $\\rightarrow$ D3'}
    groups = list(labels)
    models = [m for m in NAMES if m in set(t.model)]
    fig, ax = plt.subplots(figsize=(SINGLE, 1.9))
    width = .8 / len(models)
    for i, model in enumerate(models):
        vals = [t[(t.source_dataset == s) & (t.target_source == g) & (t.model == model)][metric].squeeze()
                for s, g in groups]
        ax.bar(np.arange(len(groups)) + (i - (len(models) - 1) / 2) * width, vals, width,
               color=COLOURS[i % 6], label=NAMES[model])
    const = [t[(t.source_dataset == s) & (t.target_source == g) & (t.model == 'source_mean_constant')][metric].squeeze()
             for s, g in groups]
    for j, c in enumerate(const):
        ax.plot([j - .45, j + .45], [c, c], color='k', lw=1, ls='--', label='Source-mean constant' if j == 0 else None)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([labels[g] for g in groups])
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, ncol=3, fontsize=5.5, loc='lower center', bbox_to_anchor=(.5, 1.0),
              columnspacing=.8, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(out / name); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ak-root', type=Path, default=Path('/home/salim/Ak'))
    p.add_argument('--baseline', type=Path, help='Default: <ak-root>/runs/benchmarks/baseline_v1')
    p.add_argument('--noise-floor', type=Path, help='Default: <ak-root>/runs/paper_extra_v1/noise_floor')
    p.add_argument('--transfer-table', type=Path,
                   help='Default: <ak-root>/runs/paper_extra_v1/analysis_v3/transfer_by_source.csv')
    p.add_argument('--source-table', type=Path,
                   help='Default: <ak-root>/runs/paper_extra_v1/analysis_v3/rice_by_source.csv')
    p.add_argument('--stage-paper', type=Path, help='Default: <ak-root>/runs/paper_stage_v1/results/paper')
    p.add_argument('--seg-model', default='segformer_b2', help='Segmentation model shown in the per-model figures')
    p.add_argument('--repeat-models', nargs='+', default=['segformer_b2', 'unet_r34', 'regressor_r34'])
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    style()
    manifest = pd.read_csv(a.ak_root / 'data/processed/v1/manifest.csv', dtype={'phash': str})
    severity_distribution(manifest, a.out);   print('wrote fig_severity_distribution.pdf')
    base = load_baseline(a.baseline or a.ak_root / 'runs/benchmarks/baseline_v1', 'ce_dice')
    if a.seg_model not in set(base.model):
        raise SystemExit(f'--seg-model {a.seg_model} not found; available: {sorted(set(base.model))}')
    bland_altman(base, a.seg_model, a.out);   print('wrote fig_bland_altman.pdf')
    iou_vs_error(base, a.seg_model, a.out);   print('wrote fig_iou_vs_error.pdf')
    repeatability(a.noise_floor or a.ak_root / 'runs/paper_extra_v1/noise_floor', a.repeat_models, a.out)
    print('wrote fig_repeatability.pdf')
    bb_by_collection(a.source_table or a.ak_root / 'runs/paper_extra_v1/analysis_v3/rice_by_source.csv', a.out)
    print('wrote fig_bb_by_collection.pdf')
    table = a.transfer_table or a.ak_root / 'runs/paper_extra_v1/analysis_v3/transfer_by_source.csv'
    transfer(table, a.out, 'penalized_mae_mean', 'fig_transfer_penalized.pdf', 'Full-cohort penalized MAE (pp)')
    print('wrote fig_transfer_penalized.pdf')
    transfer(table, a.out)
    print('wrote fig_transfer.pdf')
    accuracy_latency(a.stage_paper or a.ak_root / 'runs/paper_stage_v1/results/paper', a.out)
    print('wrote fig_accuracy_latency.pdf')


if __name__ == '__main__':
    main()
