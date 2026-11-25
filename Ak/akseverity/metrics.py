"""Metric definitions independent of torch; severity is in percentage points."""
import numpy as np


def severity(mask, valid=None):
    mask = np.asarray(mask)
    valid = mask != 255 if valid is None else np.asarray(valid, bool)
    leaf = int(np.sum(valid & ((mask == 1) | (mask == 2))))
    return 100.0 * np.sum(valid & (mask == 2)) / leaf if leaf else float("nan")


def confusion(target, prediction):
    valid = target != 255
    return np.bincount((target[valid].astype(int) * 3 + prediction[valid].astype(int)),
                       minlength=9).reshape(3, 3)


def segmentation_metrics(cm):
    cm = np.asarray(cm, float)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    iou = np.divide(tp, union, out=np.full(3, np.nan), where=union > 0)
    denom = cm.sum(0) + cm.sum(1)
    dice = np.divide(2 * tp, denom, out=np.full(3, np.nan), where=denom > 0)
    leaf_tp = cm[1:, 1:].sum()
    leaf_union = cm[1:, :].sum() + cm[:, 1:].sum() - leaf_tp
    return dict(miou=float(np.nanmean(iou)), lesion_iou=float(iou[2]),
                lesion_dice=float(dice[2]), healthy_iou=float(iou[1]),
                background_iou=float(iou[0]),
                whole_leaf_iou=float(leaf_tp / leaf_union) if leaf_union else float("nan"))


def regression_metrics(gt, pr):
    gt, pr = np.asarray(gt, float), np.asarray(pr, float)
    if not np.isfinite(gt).all():
        raise ValueError("Ground truth severity must be finite; audit empty leaves.")
    ok = np.isfinite(pr)
    err = pr[ok] - gt[ok]
    denom = ((gt[ok] - gt[ok].mean()) ** 2).sum() if ok.any() else 0
    # Missing predictions receive the maximum possible absolute error for this GT.
    # This prevents a model improving the primary score by declining hard cases.
    penalized = np.where(ok, np.abs(pr - gt), np.maximum(gt, 100 - gt))
    return dict(n=len(gt), n_valid=int(ok.sum()), coverage=float(ok.mean()) if len(gt) else 0,
                mae_pp=float(np.abs(err).mean()) if len(err) else float("nan"),
                penalized_mae_pp=float(penalized.mean()) if len(gt) else float("nan"),
                rmse_pp=float(np.sqrt(np.mean(err ** 2))) if len(err) else float("nan"),
                bias_pp=float(err.mean()) if len(err) else float("nan"),
                r2=float(1 - (err ** 2).sum() / denom) if len(err) > 1 and denom > 1e-12 else float("nan"))


def cluster_mae_ci(frame, repetitions=2000, seed=42):
    """Conditional uncertainty for fixed predictions; resample image/source groups.

    Repeated seeds for an image are averaged before bootstrapping. This is not
    an estimate of full retraining uncertainty or a formal test across CV folds.
    """
    f = frame.copy()
    f["ae"] = np.where(np.isfinite(f.pred_severity),
                       np.abs(f.pred_severity - f.gt_severity),
                       np.maximum(f.gt_severity, 100 - f.gt_severity))
    f = f.groupby(["sample_id", "group"], as_index=False).ae.mean()
    groups = [g.ae.to_numpy() for _, g in f.groupby("group")]
    if not groups:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    sums = np.array([x.sum() for x in groups]); sizes = np.array([len(x) for x in groups])
    out = []
    for _ in range(repetitions):
        idx = rng.integers(0, len(groups), len(groups))
        out.append(sums[idx].sum() / sizes[idx].sum())
    return np.quantile(out, [.025, .975]).tolist()
