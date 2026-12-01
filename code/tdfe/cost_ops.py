"""Exact population order-preserving computational kernels for pymoo 0.5."""
import numpy as np
from pymoo.core.duplicate import DuplicateElimination
from pymoo.util.dominator import Dominator
from pymoo.util.nds.non_dominated_sorting import rank_from_fronts


class PermutationDuplicateElimination(DuplicateElimination):
    def keys(self,pop):
        values=np.asarray(self.func(pop));canonical=np.ascontiguousarray(values,dtype=np.int64)
        assert np.array_equal(values,canonical),'Only exact integer genotypes supported'
        return [row.tobytes() for row in canonical]
    def _do(self,pop,other,is_duplicate):
        seen=set(self.keys(other)) if other is not None else set()
        for i,key in enumerate(self.keys(pop)):
            if key in seen:is_duplicate[i]=True
            if other is None:seen.add(key)
        return is_duplicate


def ordered_fronts(F):
    M=Dominator.calc_domination_matrix(F);n=len(M)
    if not n:return []
    # Original pair loop builds every adjacency list in ascending index
    # order. Initial zero-indegree nodes are ascending too. Vectorizing
    # each node's decrement preserves the exact front discovery order.
    adjacent=[np.flatnonzero(M[i]==1) for i in range(n)]
    degree=(M==1).sum(axis=0);current=np.flatnonzero(degree==0).tolist()
    fronts=[current];ranked=len(current)
    while ranked<n:
        following=[]
        for i in current:
            neighbors=adjacent[i];degree[neighbors]-=1
            following.extend(neighbors[degree[neighbors]==0].tolist())
        assert following,'Unexpected cyclic dominance'
        fronts.append(following);ranked+=len(following);current=following
    return fronts


class ExactOrderedNonDominatedSorting:
    def do(self,F,return_rank=False,only_non_dominated_front=False,n_stop_if_ranked=None,**kwargs):
        fronts=ordered_fronts(F.astype(float));limit=int(1e8) if n_stop_if_ranked is None else n_stop_if_ranked
        kept=[];ranked=0
        for front in fronts:
            kept.append(np.array(front,dtype=int));ranked+=len(front)
            if ranked>=limit:break
        if only_non_dominated_front:return kept[0]
        if return_rank:return kept,rank_from_fronts(kept,len(F))
        return kept
