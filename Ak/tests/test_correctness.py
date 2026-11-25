import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from akseverity.metrics import severity, confusion, segmentation_metrics, regression_metrics, cluster_mae_ci
from akseverity.data import letterbox, split_frame, LeafDataset
from akseverity.losses import SegmentationLoss
from akseverity.evaluation import original_logits


class CorrectnessTests(unittest.TestCase):
    def test_severity_denominator_and_ignore(self):
        mask = np.array([[0, 1, 2, 255]], np.uint8)
        self.assertEqual(severity(mask), 50.)
        prediction = np.array([[0, 1, 2, 2]], np.uint8)
        self.assertEqual(severity(prediction, mask != 255), 50.)
        self.assertTrue(np.isnan(severity(np.zeros((2, 2), np.uint8))))

    def test_no_leaf_is_not_counted_as_healthy(self):
        m = regression_metrics([0., 20.], [np.nan, 20.])
        self.assertEqual(m['coverage'], .5)
        self.assertEqual(m['mae_pp'], 0.)
        self.assertEqual(m['penalized_mae_pp'], 50.)

    def test_padding_and_original_resolution(self):
        im = Image.new('RGB', (12, 4))
        mask = np.ones((4, 12), np.uint8); mask[:, :3] = 2
        _, y, box = letterbox(im, mask, 24)
        self.assertEqual(severity(y), 25.)
        self.assertEqual(int((y == 255).sum()), 24 * 16)
        logits = torch.zeros(3, 24, 24)
        logits[2] = 100  # wrong lesions in padded region must be cropped away
        top, left, h, w = box
        logits[2, top:top+h, left:left+w] = 0
        logits[1, top:top+h, left:left+w] = 10
        recovered = original_logits(logits, {'box': box, 'original_shape': (4, 12)}).argmax(0).numpy()
        self.assertEqual(severity(recovered), 0.)

    def test_loss_ignores_padding_and_backpropagates(self):
        torch.manual_seed(7)
        logits = torch.randn(2, 3, 8, 8, requires_grad=True)
        target = torch.randint(0, 3, (2, 8, 8)); target[:, :2] = 255
        criterion = SegmentationLoss(severity_weight=1.)
        value = criterion(logits, target)
        altered = logits.detach().clone(); altered[:, :, :2] = torch.randn_like(altered[:, :, :2]) * 100
        self.assertAlmostEqual(value.item(), criterion(altered, target).item(), places=5)
        value.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(logits.grad[:, :, :2].abs().sum()), 0.)

    def test_whole_leaf_union(self):
        target = np.array([[1, 2, 0]])
        pred = np.array([[2, 1, 0]])
        m = segmentation_metrics(confusion(target, pred))
        self.assertEqual(m['whole_leaf_iou'], 1.)
        self.assertEqual(m['lesion_iou'], 0.)

    def test_splits_and_overlap_rejection(self):
        f = pd.DataFrame({'dataset': ['pds']*10, 'fold': np.repeat(range(5), 2), 'group': list(range(10))})
        a, b, c = split_frame(f, 'pds', 0)
        self.assertEqual((len(a), len(b), len(c)), (6, 2, 2))
        f.loc[4, 'group'] = 0
        with self.assertRaises(ValueError):
            split_frame(f, 'pds', 0)

    def test_palette_indices_are_preserved(self):
        arr = np.array([[0, 1, 4]], dtype=np.uint8)
        im = Image.fromarray(arr, mode='P')
        im.putpalette([x for i in range(256) for x in (i, 0, 255-i)])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'mask.png'; im.save(p)
            np.testing.assert_array_equal(np.asarray(Image.open(p)), arr)

    def test_cluster_ci_does_not_treat_seeds_as_more_images(self):
        frame = pd.DataFrame(dict(sample_id=['a', 'b'], group=['a', 'b'], gt_severity=[10., 20.], pred_severity=[12., 24.]))
        once = cluster_mae_ci(frame, repetitions=100, seed=42)
        twice = cluster_mae_ci(pd.concat([frame, frame]), repetitions=100, seed=42)
        self.assertEqual(once, twice)


if __name__ == '__main__':
    unittest.main()
