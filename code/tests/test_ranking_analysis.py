import runtime as R
import ranking as A
import ranking_analysis as PA
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

class AnalysisTests(unittest.TestCase):
    def test_holm_monotone_and_clipped(self):
        np.testing.assert_allclose(PA.holm([.04,.001,.02]),[.04,.003,.04])
        np.testing.assert_allclose(PA.holm([.9,.8]),[1,1])

    def test_known_supported_flip_and_recovery_with_seed_means(self):
        rows=[]
        base={'B0':.1,'B1':.7,'B2':.2,'B3':.3,'B5':.35,'IW-GBDT':.45,'Online-GBDT':.65,'Online-RF':.55,'Online-GBDT-w5':.6}
        for axis,n in [('random',10),('generator',4),('configuration',5)]:
            for f in range(n):
                for method in A.METHODS:
                    value=base[method] if axis=='random' else .2 if method=='B3' else .4 if method=='B1' else .6 if method=='Online-GBDT' else .5 if method=='Online-RF' else base[method]
                    for seed in range(5): rows.append(dict(corpus='TR',axis=axis,fold=f'TR-{axis}-{f}',method=method,seed=seed,**{'NormalizedRecall@10':value,'APFD':value}))
        with tempfile.TemporaryDirectory() as directory,patch.object(R,'ROOT',Path(directory)):
            (Path(directory)/'results').mkdir()
            gaps,ranks,flips,counts,recovery,tests=PA.analyze(pd.DataFrame(rows))
            flip=flips[(flips.m1=='B1')&(flips.m2=='Online-GBDT')&(flips.metric=='NormalizedRecall@10')]
            self.assertEqual(len(flip),2); self.assertTrue(flip.supported.all())
            self.assertEqual(flip.random_wins.tolist(),[10,10]); self.assertEqual(sorted(flip.axis_required.tolist()),[4,4])
            pooled=recovery[(recovery.corpus=='ALL')&(recovery.method=='Online-GBDT')].iloc[0]
            self.assertAlmostEqual(pooled.median_R,2/3); self.assertEqual(pooled.valid_folds,9)
            self.assertEqual(len(tests),8)
            forest = recovery[(recovery.corpus=='ALL') & (recovery.method=='Online-RF')].iloc[0]
            self.assertEqual(forest.baseline_method, 'B3')
            self.assertAlmostEqual(forest.median_R, 3.0)
            heldout = tests[(tests.axis=='configuration') & (tests.method=='Online-RF')]
            self.assertTrue((heldout.baseline_method=='B3').all())
            np.testing.assert_allclose(heldout.mean_difference, .3)

    def test_apfdc_and_time_budget_midpoint_credit(self):
        from cost import cost_metrics
        m=cost_metrics([0,1,2],np.array([1,0,1]),np.array([1.,2.,7.]))
        # First failure receives 9.5/10, last 3.5/10; mean=.65.
        self.assertAlmostEqual(m['APFDc'],.65); self.assertAlmostEqual(m['TimeRecall10'],.5)
        self.assertIsNone(m['CostTo10thFailure']); self.assertEqual(m['Recall10'],0)

if __name__=='__main__': unittest.main()
