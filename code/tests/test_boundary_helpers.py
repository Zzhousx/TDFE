"""Synthetic checks for joint permutations, hashing, Wilson bounds and interpolation."""
import unittest
import numpy as np
from boundary import permute,Subject,frozen_batch
from evaluation import exchange_at
from protocol import ahash,wilson

class BoundaryHelperTests(unittest.TestCase):
    def test_joint_rows_and_executed_fields(self):
        block=np.column_stack((np.arange(30),100+np.arange(30),200+np.arange(30)))
        remaining=np.arange(7,30);altered=permute(block,remaining,8)
        np.testing.assert_array_equal(block[:7],altered[:7])
        np.testing.assert_array_equal(altered[:,1]-altered[:,0],np.full(30,100))
        np.testing.assert_array_equal(np.sort(altered[:,0]),np.arange(30))
        self.assertFalse(np.array_equal(altered[7:],block[7:]))
    def test_log_interpolation_and_bounds(self):
        E,flag,n=exchange_at(np.array([10,100]),np.array([.2,.6]),.4,5,100)
        self.assertAlmostEqual(n,np.sqrt(1000));self.assertEqual(flag,'interpolated')
        E,flag,n=exchange_at(np.array([10,100]),np.array([.2,.6]),.7,5,100)
        self.assertEqual((E,flag,n),(20,'beyond_reach',100))
        E,flag,n=exchange_at(np.array([10,100,1000]),np.array([.5,.2,.8]),.6,5,1000)
        self.assertAlmostEqual(n,100*np.exp(2/3*np.log(10)))
    def test_hash_object_is_value_based(self):
        self.assertEqual(ahash(np.array([[1,'a']],dtype=object)),ahash(np.array([[1,'a']],dtype=object)))
        self.assertNotEqual(ahash([1,2]),ahash([2,1]))
    def test_wilson_edges(self):
        lo,hi=wilson(0,100);self.assertAlmostEqual(lo,0);self.assertTrue(0<hi<.05)
        lo,hi=wilson(100,100);self.assertAlmostEqual(hi,1)
    def test_frozen_batch_exact_equivalence(self):
        rng=np.random.RandomState(100)
        for n in [1,2,49,50,51,173,503,1000,3700]:
            for _ in range(12):
                order=rng.permutation(n).tolist();done=rng.choice(n,int(rng.randint(n+1)),replace=False).tolist()
                original=[i for i in order if i not in set(done)][:50]
                self.assertEqual(original,frozen_batch(order,done))

if __name__=='__main__':unittest.main()
