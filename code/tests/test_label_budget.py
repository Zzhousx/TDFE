import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import labels as P

class LabelBudgetTests(unittest.TestCase):
    def test_nested_uniform_and_rounding(self):
        pool=np.arange(20,101);labels,shuffle=P.nested_labels(pool,101,3)
        for a,b in zip(P.QS,P.QS[1:]):self.assertTrue(set(labels[a])<=set(labels[b]))
        self.assertEqual(len(labels[1]),1)
        self.assertTrue(np.array_equal(labels[80],pool))
        self.assertTrue(np.array_equal(shuffle,np.random.RandomState(3).permutation(pool)))

    def test_matched_exact_classes_and_unavailable(self):
        y=np.array([0,0,1,1,0,1,1]);source=np.arange(4);labels=np.arange(4,7)
        m=P.matched(source,y,labels,0)
        self.assertEqual(len(m),3);self.assertEqual(y[m].sum(),2)
        self.assertIsNone(P.matched(source[:2],y,labels,0))

    def test_normalization_constant_ties_and_exhaustive_rank_test(self):
        y=np.r_[np.ones(5),np.zeros(15)]
        values,order=P.evaluation(y,np.ones(20),4,True)
        self.assertTrue(np.array_equal(order,np.random.RandomState(4).permutation(20)))
        self.assertEqual(values['NormalizedRecall10'],y[order[:2]].sum()/2)
        self.assertEqual(values['AUROC'],.5)
        self.assertEqual(P.signed_rank_exhaustive(np.ones(10)),(0.,2/1024,1024))
        self.assertEqual(P.signed_rank_exhaustive(np.zeros(10)),(0.,1.,1))
        self.assertEqual(P.signed_rank_exhaustive([1,-1])[1],1.)

    def test_online_partial_batch_reveals_only_budget_and_no_test_labels(self):
        c=SimpleNamespace(name='TR',X=np.arange(400).reshape(200,2),y=np.arange(200)%2)
        states=[]
        class Scheduler:
            def __init__(self,*args,**kwargs):pass
            def select(self,state,rng):
                states.append(state)
                self_check=set(state.executed)
                return [i for i in range(len(state.X_T)) if i not in self_check][:state.b]
        with patch.object(P.A,'FeedbackScheduler',Scheduler):
            observed,rounds=P.collect_online(c,np.arange(10),np.arange(10,170),57,0,np.zeros(160))
        self.assertTrue(np.array_equal(observed,np.arange(10,67)))
        self.assertEqual([len(s.y) for s in states],[0,50])
        self.assertEqual([len(r['revealed']) for r in rounds],[50,7])
        self.assertTrue(all(s.b==50 and len(s.y)==len(s.executed) for s in states))

if __name__=='__main__':unittest.main()
