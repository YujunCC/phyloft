from itertools import combinations
import numpy as np
from radiation_phylo.classification_history import (block_representatives,identical_observation_groups,
    boundary_panels,boundary_summary,nni_search,expanded_splits,matching_splits,starting_trees)
from radiation_phylo.regional_backbone import QuartetEvidence,restriction_codes
from radiation_phylo.coherent_history import canonical,leaves


def test_real_block_representatives_and_exact_sequence_groups():
    x=np.array([[0,4,4],[0,1,2],[0,1,2],[0,1,4]],np.uint8)
    reps=block_representatives(x,['a','a','b','c'],minimum_bases=1)
    assert reps.tolist()==[1,2,3]
    assert identical_observation_groups(x[reps])==[[0,1],[2]]
    # Adding a duplicate observation does not add a provenance block.
    assert len(block_representatives(np.vstack([x,x[1]]),['a','a','b','c','a'],1))==3


def test_boundary_codes_represent_inside_vs_outside_in_every_order():
    q,c=boundary_panels([0,2,5],8,budget=50)
    for row,code in zip(q,c):
        pair=({row[0],row[1]},{row[0],row[2]},{row[0],row[3]})[code]
        assert len(pair&{0,2,5}) in (0,2)
        assert len(set(row)&{0,2,5})==2
    assert not len(boundary_panels([0],8)[0])
    assert boundary_summary(np.zeros((5,3)),np.zeros(5,int))['weak']==5


def test_integrated_search_uses_objective_and_preserves_all_tips():
    wanted=canonical((((0,1),(2,3)),(4,5)))
    q=np.array(list(combinations(range(6),4)));codes=restriction_codes(wanted,q,6)
    v=np.full((len(q),3),-4.);v[np.arange(len(q)),codes]=0.
    e=QuartetEvidence(6,q,v,5)
    initial=canonical((((0,2),(1,3)),(4,5)))
    pred=nni_search(e,[initial],rounds=20)
    tree=canonical(pred['tree'])
    assert sorted(leaves(tree))==list(range(6))
    assert pred['score']==e.score(tree)==0.
    assert pred['score']>e.score(initial)


def test_unrooted_split_matching_keeps_indistinguishable_blocks_together():
    tree=canonical(((0,1),(2,3)))
    records=expanded_splits(tree,[[0,1],[2],[3],[4]],['a','b','c','d','e'])
    assert len(records)==1
    side=set(records[0]['blocks'])
    assert ('a' in side)==('b' in side)
    complement=[dict(blocks=records[0]['opposite'])]
    assert matching_splits(records,complement,['a','b','c','d','e'])==[True]


def test_distance_initialization_retains_missing_observations():
    x=np.array([[0,0,4,4],[0,1,4,4],[4,4,1,1],[4,4,1,2],[0,0,1,1]],np.uint8)
    for t in starting_trees(x):assert sorted(leaves(t))==list(range(5))
