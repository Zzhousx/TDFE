import runtime as R
import copy
from dataclasses import replace
import random
import unittest
from unittest.mock import patch
import numpy as np
from ranking import FeedbackScheduler,importance_weights,mmr,seeds
from tdfe.data import Fold
from tdfe.models import make_gbdt, probability
from tdfe.replay import replay,snapshot
from test_boundary import fixture


class RankingTests(unittest.TestCase):

    def test_random_split_seed(self):
        f=Fold('TR-random-9','TR','random','9',np.arange(2),np.arange(2,4))
        self.assertEqual(list(seeds(f,'B1')),[9]); self.assertEqual(len(seeds(f,'B0')),30)

    def test_online_hidden_labels_do_not_change_next_selection(self):
        c=fixture(173); done=tuple(range(50)); labels=list(c.y_T); labels[50:]=labels[50:][::-1]
        altered=replace(c,y_T=labels,c_T=list(reversed(c.c_T)))
        for kind in ('GBDT','RF'):
            for weight in (1,5):
                s=FeedbackScheduler('TR',2,kind,weight)
                self.assertEqual(copy.deepcopy(s).select(snapshot(c,done),random.Random(0)),
                                 copy.deepcopy(s).select(snapshot(altered,done),random.Random(0)))

    def test_online_gbdt_accepts_equivalent_initial_scores(self):
        campaign=fixture(173)
        model=make_gbdt('TR',2).fit(campaign.X_S,campaign.y_S)
        scores=probability(model,np.asarray(campaign.X_T))
        first=replay(campaign,FeedbackScheduler('TR',2),seed=2,config={},git_commit='synthetic')
        cached=replay(campaign,FeedbackScheduler('TR',2,initial_scores=scores),
                      seed=2,config={},git_commit='synthetic')
        self.assertEqual(first.order,cached.order)

    def test_weight5_observations_only_and_freeze(self):
        fitted=[]
        class Model:
            classes_=np.array([0,1])
            def fit(self,X,y,sample_weight=None):
                fitted.append((len(y),sample_weight)); return self
            def predict_proba(self,X): return np.tile([.8,.2],(len(X),1))
        with patch('ranking.make_gbdt',return_value=Model()):
            replay(fixture(173),FeedbackScheduler('TR',0,weight=5),seed=0,config={},git_commit='synthetic')
        self.assertEqual([n for n,_ in fitted],[2,52])
        self.assertIsNone(fitted[0][1]); np.testing.assert_array_equal(fitted[1][1],np.r_[np.ones(2),np.full(50,5)])

    def test_importance_weights_stable_odds_equivalence(self):
        from sklearn.linear_model import LogisticRegression
        rng=np.random.default_rng(1); Xs=rng.normal(size=(50,3)); Xt=rng.normal(.4,size=(40,3))
        X=np.vstack((Xs,Xt)); Z=(X-X.mean(0))/X.std(0)
        model=LogisticRegression(C=1,max_iter=1000,class_weight='balanced',random_state=0).fit(Z,np.r_[np.zeros(50),np.ones(40)])
        p=model.predict_proba(Z[:50])[:,1]; odds=p/(1-p); expected=np.clip(odds/odds.mean(),.1,10)
        np.testing.assert_allclose(importance_weights(Xs,Xt),expected,atol=1e-12,rtol=0)

    def test_mmr_full_permutation_and_first_highest_risk(self):
        rng=np.random.default_rng(2); risk=rng.uniform(size=45); Z=rng.normal(size=(45,5))
        order=mmr(risk,Z)
        self.assertEqual(order[0],np.argmax(risk)); self.assertEqual(sorted(order),list(range(45)))
