import torch
from torch import nn
from torch.nn import functional as F


class SegmentationLoss(nn.Module):
    def __init__(self, class_weights=(1., 1., 2.), severity_weight=0.):
        super().__init__()
        self.register_buffer('weights', torch.tensor(class_weights, dtype=torch.float32))
        self.severity_weight = severity_weight

    def forward(self, logits, target):
        # Accumulate probability reductions in float32 even under BF16 autocast.
        logits = logits.float()
        valid = target != 255
        if not valid.any():
            raise ValueError('All pixels are ignored.')
        ce = F.cross_entropy(logits, target, weight=self.weights, ignore_index=255)
        safe = target.masked_fill(~valid, 0)
        onehot = F.one_hot(safe, 3).permute(0, 3, 1, 2).float()
        valid4 = valid[:, None]
        prob = logits.softmax(1) * valid4
        onehot = onehot * valid4
        dims = (0, 2, 3)
        dice = 1 - (2 * (prob * onehot).sum(dims) + 1e-6) / (prob.sum(dims) + onehot.sum(dims) + 1e-6)
        loss = ce + (dice * self.weights / self.weights.sum()).sum()
        if self.severity_weight:
            # Ground truth recomputed on the same transformed support as prediction.
            pred_den = prob[:, 1:].sum((1, 2, 3))
            gt_den = onehot[:, 1:].sum((1, 2, 3))
            keep = gt_den > 0
            if keep.any():
                pred_ratio = prob[:, 2].sum((1, 2)) / pred_den.clamp_min(1e-6)
                gt_ratio = onehot[:, 2].sum((1, 2)) / gt_den.clamp_min(1)
                loss = loss + self.severity_weight * F.l1_loss(pred_ratio[keep], gt_ratio[keep])
        return loss
