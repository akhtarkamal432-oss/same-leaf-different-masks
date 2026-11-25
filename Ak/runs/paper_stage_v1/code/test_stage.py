"""CPU correctness checks for scientific reporting and profiling conventions."""
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch
from bootstrap import PROJECT
from stage_common import paired_interval,checked_predictions,guard
from efficiency import operation_counts,pipeline_sample
from paper_report import pareto_flags
from akseverity.common import provenance

class StageTests(unittest.TestCase):
    def test_paired_ci_does_not_count_repeated_source_fits_as_more_images(self):
        a=pd.DataFrame(dict(sample_id=['a','b','c'],group=['a','b','c'],gt_severity=[5.,10.,50.],pred_severity=[6.,12.,53.]))
        b=a.copy();b.pred_severity=[7.,15.,54.]
        first=paired_interval(a,b,repeats=100)
        repeated=paired_interval(pd.concat([a]*15),pd.concat([b]*15),repeats=100)
        self.assertEqual(first,repeated)
        self.assertAlmostEqual(first['difference_pp'],-5/3)

    def test_missing_prediction_penalty(self):
        a=pd.DataFrame(dict(sample_id=['a'],group=['a'],gt_severity=[20.],pred_severity=[np.nan]))
        b=a.copy();b.pred_severity=[20.]
        self.assertEqual(paired_interval(a,b,repeats=10)['difference_pp'],80.)

    def test_incomplete_pair_is_rejected(self):
        a=pd.DataFrame(dict(sample_id=['a','b'],group=['a','b'],gt_severity=[1.,2.],pred_severity=[1.,2.]))
        with self.assertRaises(ValueError):paired_interval(a,a.iloc[:1],repeats=10)

    def test_mac_and_fma_conventions(self):
        model=torch.nn.Conv2d(3,2,3,bias=False)
        result=operation_counts(model,8)
        expected=6*6*2*3*3*3
        self.assertAlmostEqual(result['gmacs_linear_algebra']*1e9,expected)
        self.assertAlmostEqual(result['traced_gflops_fma2']*1e9,2*expected)
        self.assertFalse(result['unsupported_ops'])

    def test_non_mac_operations_are_not_doubled(self):
        model=torch.nn.Sequential(torch.nn.Conv2d(3,2,3,bias=False),torch.nn.BatchNorm2d(2)).eval()
        r=operation_counts(model,8)
        self.assertGreater(r['other_counted_gops'],0)
        self.assertAlmostEqual(r['traced_gflops_fma2'],r['traced_gflops_fma1']+r['gmacs_linear_algebra'])
        self.assertLess(r['traced_gflops_fma2'],2*r['traced_gflops_fma1'])

    def test_attention_mac_handler(self):
        class Attention(torch.nn.Module):
            def forward(self,x):
                q=x.flatten(2).transpose(1,2).unsqueeze(1)
                return torch.nn.functional.scaled_dot_product_attention(q,q,q)
        r=operation_counts(Attention(),8)
        self.assertAlmostEqual(r['gmacs_linear_algebra']*1e9,64*64*(3+3))

    def test_unsupported_ops_are_visible(self):
        class Exp(torch.nn.Module):
            def forward(self,x):return torch.exp(x)
        r=operation_counts(Exp(),8)
        self.assertEqual(r['count_status'],'partial_operator_coverage')
        self.assertIn('aten::exp',r['unsupported_ops'])

    def test_new_code_is_excluded_from_original_fingerprint(self):
        env=provenance()
        self.assertFalse(any(k.startswith('runs/') for k in env['source_files']))
        self.assertIn('train.py',env['source_files'])

    def test_output_guard_rejects_protocol_changes(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'protocol.json';guard(p,{'seed':42});guard(p,{'seed':42})
            with self.assertRaises(ValueError):guard(p,{'seed':123})

    def test_prediction_coverage_and_ground_truth(self):
        from pathlib import Path
        f=pd.DataFrame(dict(sample_id=['a','b'],group=['g1','g2'],disease=['d','d'],dataset=['rice','rice'],
                            fold=[0,1],gt_severity=[1.,2.],pred_severity=[2.,3.],experiment_id=['id','id']))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p.csv';f.to_csv(p,index=False)
            self.assertEqual(len(checked_predictions(p,f,'rice',experiment_id='id')),2)
            with self.assertRaises(ValueError):checked_predictions(p,f,'rice',fold=0)
            bad=f.copy();bad.loc[0,'gt_severity']=4.;bad.to_csv(p,index=False)
            with self.assertRaises(ValueError):checked_predictions(p,f,'rice')

    def test_pareto_frontier_and_ties(self):
        f=pd.DataFrame(dict(x=[1,2,1,3],y=[3,2,3,4]))
        np.testing.assert_array_equal(pareto_flags(f,'x','y'),[True,True,True,False])

    def test_pipeline_sample_is_stratified_and_not_error_selected(self):
        f=pd.DataFrame(dict(sample_id=['b','a','d','c'],dataset=['pds']*4,disease=['x','x','y','y']))
        self.assertEqual(pipeline_sample(f,n_each=1).sample_id.tolist(),['a','c'])

if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
