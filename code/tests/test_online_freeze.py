import unittest
from unittest.mock import patch
import numpy as np

from tdfe.replay import replay
from ranking import FeedbackScheduler
from test_boundary import fixture


class FreezeTests(unittest.TestCase):
    def test_online_refits_stop_at_30percent_and_use_only_revealed_rows(self):
        fitted_sizes=[]
        class Model:
            classes_=np.array([0,1])
            def fit(self,X,y):
                self.testcase.assertEqual(len(X),len(y))
                fitted_sizes.append(len(y))
            def predict_proba(self,X):
                return np.tile([.7,.3],(len(X),1))
        model=Model(); model.testcase=self
        def fit_rf(X,y,seed):
            model.fit(X,y)
            return model
        with patch('ranking.rf_fit',side_effect=fit_rf):
            result=replay(fixture(173),FeedbackScheduler('TR',0,'RF'),seed=0,
                          config={'synthetic':True},git_commit='unit-test',b=50)
        self.assertEqual(fitted_sizes,[2,52])
        self.assertEqual(sorted(result.order),list(range(173)))


if __name__=='__main__':
    unittest.main()
