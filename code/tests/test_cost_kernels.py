import runtime as R
import cost  # initializes the pinned pymoo runtime
import unittest
import numpy as np
from pymoo.core.population import Population
from pymoo.core.duplicate import DefaultDuplicateElimination
from pymoo.util.nds.fast_non_dominated_sort import fast_non_dominated_sort
from tdfe.cost_ops import PermutationDuplicateElimination, ExactOrderedNonDominatedSorting

class CostKernelTests(unittest.TestCase):
    def test_duplicate_masks_preserve_order_and_existing_population(self):
        rng=np.random.default_rng(912)
        for dtype in [np.int32,np.int64,np.float64]:
            for _ in range(10):
                x=np.array([rng.permutation(12) for _ in range(20)],dtype=dtype)
                x[6]=x[2];x[13]=x[2];x[17]=x[4]
                pop=Population.new(X=x);other=Population.new(X=x[[2,5,9]])
                a=PermutationDuplicateElimination();b=DefaultDuplicateElimination()
                for ref in [None,other]:
                    np.testing.assert_array_equal(a._do(pop,ref,np.zeros(len(pop),bool)),b._do(pop,ref,np.zeros(len(pop),bool)))
    def test_front_discovery_order_and_early_stop(self):
        rng=np.random.default_rng(913);sorter=ExactOrderedNonDominatedSorting()
        for _ in range(40):
            f=rng.integers(-6,7,size=(70,2)).astype(float)
            expected=fast_non_dominated_sort(f)
            result=sorter.do(f)
            self.assertEqual([v.tolist() for v in result],[list(v) for v in expected])
            first=sorter.do(f,only_non_dominated_front=True)
            np.testing.assert_array_equal(first,expected[0])
            fronts,rank=sorter.do(f,return_rank=True,n_stop_if_ranked=25)
            self.assertGreaterEqual(sum(map(len,fronts)),25)
            for index,front in enumerate(fronts):
                np.testing.assert_array_equal(rank[front],np.full(len(front),index))

if __name__=='__main__':unittest.main()
