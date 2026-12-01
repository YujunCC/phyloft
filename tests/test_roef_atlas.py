import numpy as np
from radiation_phylo.roef_atlas import build_atlas,top_set,informative_neighbors,signature_bounds


def test_every_tie_is_retained():
    assert top_set(np.array([2.,2.,2.,2.,1.]),np.ones(5,bool),k=3).tolist()==[0,1,2,3]


def test_conserved_shared_sequence_is_unresolved_not_strong_network():
    good=np.ones(100,bool)
    chosen,tied,lift=informative_neighbors(np.full(100,80.),np.ones(100)/100,good)
    assert not len(chosen) and len(tied)==100
    np.testing.assert_allclose(lift,1.)
    score=np.zeros(100);score[:3]=8
    chosen,_,_=informative_neighbors(score,np.ones(100)/100,good)
    assert chosen.tolist()==[0,1,2]


def test_source_only_materials_survive_and_population_blocks_are_excluded():
    rng=np.random.default_rng(34)
    x=rng.integers(0,4,(10,40),dtype=np.uint8);y=x.copy();y[6:]=4
    groups=np.array(['a','a','b','c','d','e','f','g','h','i'])
    atlas=build_atlas({'cp':x,'ITS':y},list(map(str,range(10))),populations=groups,
                      replicates=3,minimum_bases=2)
    assert atlas['all_materials_retained']==10
    assert len(atlas['sources']['cp']['active'])==10
    assert len(atlas['sources']['ITS']['active'])==6
    for result in atlas['sources'].values():
        for e in result['edges']:assert groups[e['a']]!=groups[e['b']]
        for row in result['heldout']:
            assert all(groups[i]!=groups[row['query']] for i in row['references'])


def test_missing_site_bounds_cover_every_completion():
    import itertools
    from types import SimpleNamespace
    p=np.array([[.8,.1,.05,.05],[.8,.1,.05,.05],[.1,.8,.05,.05]])
    q=np.array([[.1,.8,.05,.05],[.1,.8,.05,.05],[.8,.1,.05,.05]])
    c=SimpleNamespace(sites=np.arange(3),foreground=p,background=q)
    x=np.array([[0,4,4],[0,0,4],[4,4,4]],np.uint8)
    bounds=signature_bounds(c,x)
    for i,row in enumerate(x):
        scores=[]
        for states in itertools.product(range(4),repeat=int((row==4).sum())):
            complete=row.copy();complete[row==4]=states
            scores.append(np.log(p[np.arange(3),complete]/q[np.arange(3),complete]).sum())
        assert np.isclose(bounds['lower'][i],min(scores))
        assert np.isclose(bounds['upper'][i],max(scores))
    assert not bounds['identified'][2]


def test_gap_masks_only_affected_material_and_never_wraps():
    from radiation_phylo.roef_observations import local_call_mask
    x=np.array([list('-ACGTA'),list('AACGTA'),list('AACGT-')])
    q=local_call_mask(x)
    assert q[0].tolist()==[False,False,True,True,True,True]
    assert q[1].all()
    assert q[2].tolist()==[True,True,True,True,False,False]


def test_many_replicates_of_one_population_do_not_create_independent_units():
    x=np.tile(np.array([[0,1,2,3]*10],np.uint8),(5,1))
    atlas=build_atlas({'locus':x},list(map(str,range(5))),populations=['one']*5,replicates=2)
    assert atlas['all_materials_retained']==5
    assert atlas['sources']['locus']['status']=='too_few_population_blocks'
    assert atlas['sources']['locus']['units']==[]
