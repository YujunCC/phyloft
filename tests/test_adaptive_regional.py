"""Exact score updates, large-tip support, and discrimination of sparse-panel ties."""
from itertools import combinations
import numpy as np

from radiation_phylo.coherent_history import canonical,leaves
from radiation_phylo.global_event_search import average_tree
from radiation_phylo.regional_backbone import (QuartetEvidence,restriction_codes,
    select_quartets,topology_neighbors,root_on_outgroup)
from radiation_phylo.adaptive_regional import (encoded_splits,code_vectors,
    IncrementalScorer,edge_groups,select_completion,search,fast_neighbors)


def random_tree(n,seed):
    rng=np.random.default_rng(seed);d=rng.uniform(size=(n,n));d+=d.T;np.fill_diagonal(d,0.)
    return root_on_outgroup(average_tree(d),n-1)


def test_word_encoded_codes_match_reference_beyond_64_tips():
    for n in (7,12,24,80):
        tree=random_tree(n,701+n);q=select_quartets(n,budget=128)
        assert np.array_equal(code_vectors(encoded_splits([tree],n),q)[0],restriction_codes(tree,q))
        groups=edge_groups(tree)
        assert len(groups)==n-3
        for g in groups:
            assert len(g)==4 and sorted(i for s in g for i in s)==list(range(n))


def test_delta_scores_and_new_panel_updates_equal_full_objective():
    n=9;tree=random_tree(n,711);q=np.array(list(combinations(range(n),4)))
    rng=np.random.default_rng(71);values=rng.normal(size=(len(q),3))
    evidence=QuartetEvidence(n,q[:40],values[:40],n-1)
    candidates=topology_neighbors(tree,n-1);scorer=IncrementalScorer(evidence)
    found=scorer.score_many(candidates,base=tree)
    assert np.allclose(found,[evidence.score(t) for t in candidates],atol=1e-10)
    scorer.append(q[40:],values[40:])
    full=QuartetEvidence(n,q,values,n-1)
    assert np.allclose(scorer.score_many(candidates),[full.score(t) for t in candidates],atol=1e-10)
    assert scorer.delta_evaluations==len(candidates)


def test_completion_separates_topologies_hidden_by_the_initial_panel():
    n=12;tree=random_tree(n,732);q=np.array(list(combinations(range(n),4)))
    alternative=topology_neighbors(tree,n-1)[0]
    a,b=restriction_codes(tree,q),restriction_codes(alternative,q)
    same=q[a==b]
    # Keep only mutually indistinguishable observations, while retaining tips.
    assert set(same.ravel())==set(range(n))
    evidence=QuartetEvidence(n,same,np.zeros((len(same),3)),n-1)
    more,meta=select_completion(evidence,[tree,alternative],budget=16)
    assert len(more)>0 and meta['distinguished_pairs']==1
    assert np.any(restriction_codes(tree,more)!=restriction_codes(alternative,more))
    assert not set(map(tuple,more))&set(map(tuple,same))
    again,_=select_completion(evidence,[tree,alternative],budget=16)
    assert np.array_equal(more,again)


def test_search_matches_reference_score_and_retains_all_tips():
    n=8;truth=random_tree(n,752);q=np.array(list(combinations(range(n),4)))
    code=restriction_codes(truth,q);values=np.full((len(q),3),-4.)
    values[np.arange(len(q)),code]=0.
    evidence=QuartetEvidence(n,q,values,n-1)
    result,scorer=search(evidence,[random_tree(n,779)])
    assert result['score']==0. and evidence.score(result['tree'])==0.
    assert sorted(leaves(result['tree']))==list(range(n))
    assert scorer.delta_evaluations>0


def test_shared_subtree_moves_are_exactly_the_previous_search_space():
    for n in (7,12,24):
        for seed in range(3):
            tree=random_tree(n,811+seed)
            assert set(fast_neighbors(tree,n-1))==set(topology_neighbors(tree,n-1))


def test_reference_and_incremental_search_have_the_same_optimum():
    from radiation_phylo.regional_backbone import search_backbone
    n=7;q=np.array(list(combinations(range(n),4)))
    rng=np.random.default_rng(818);e=QuartetEvidence(n,q,rng.normal(size=(len(q),3)),n-1)
    starts=[random_tree(n,seed) for seed in (1,2,3)]
    old=search_backbone(e,starts,rounds=20)
    new,_=search(e,starts,rounds=20)
    assert abs(old['score']-new['score'])<1e-10
    assert old['ties']==new['ties']
