import runtime as R
import unittest
import numpy as np
import pandas as pd
from feedback import batch_size, recovery_tables
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from deployment_components import aggregate, METRICS


class FeedbackTests(unittest.TestCase):
    def test_batch_budget_has_five_decisions_and_cap(self):
        for n in range(50,10001):
            b=batch_size(n)
            self.assertGreaterEqual(b,1); self.assertLessEqual(b,50)
            if b<50: self.assertGreaterEqual(int(np.floor(.1*n))//b,5)
        self.assertEqual(batch_size(119),2)
        self.assertEqual(batch_size(2500),50)

    def test_scaled_recovery_uses_matching_offline_method(self):
        metric = 'NormalizedRecall@10'
        baseline = pd.DataFrame([
            dict(corpus='DS', axis=axis, fold=fold, method=method, **{metric: score})
            for axis, fold, method, score in [
                ('random', 'random', 'B1', .8), ('random', 'random', 'B3', .6),
                ('road', 'held', 'B1', .7), ('road', 'held', 'B3', .4),
            ]
        ])
        online = pd.DataFrame([
            dict(corpus='DS', axis='road', fold='held', method='Online-RF', **{metric: .5})
        ])
        with TemporaryDirectory() as directory, patch.object(R, 'ROOT', Path(directory)):
            rows, _ = recovery_tables(online, baseline, 'feedback_scaled')
        self.assertEqual(rows.iloc[0].baseline_method, 'B3')
        self.assertAlmostEqual(rows.iloc[0].R, .5)
        self.assertFalse(rows.iloc[0].below_baseline)

    def test_failure_pool_normalization_respects_unequal_ceilings(self):
        data=[]
        for n,F,d,k in [(100,50,8,10),(100,5,4,5)]:
            row={m:.5 for m in METRICS}; row.update(n=n,F=F)
            for b in [5,10,20]: row.update({f'detected{b}':d,f'capacity{b}':k})
            data.append(row)
        result=aggregate(pd.DataFrame(data),'failure count')
        self.assertAlmostEqual(result['Recall@10'],12/55)
        self.assertAlmostEqual(result['NormalizedRecall@10'],12/15)


if __name__=='__main__': unittest.main()
