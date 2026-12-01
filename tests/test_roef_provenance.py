import numpy as np
from radiation_phylo.roef_provenance import voucher_identities,provenance_audit
from radiation_phylo.roef_atlas import build_atlas


def test_coarse_locality_does_not_merge_distinct_plants_or_use_taxonomy():
    meta=[{'voucher':'BHD206; BHD:206','reviewed_name':'arbitrary A'},
          {'voucher':'BHD350','reviewed_name':'arbitrary B'},
          {'voucher':'BHD:206','reviewed_name':'renamed'},
          {'voucher':'MBBsn'},{'voucher':'MBBsn'}]
    a=provenance_audit(meta,['place1','place1','place1','place2','place2'])
    g=a['identities'];assert g[0]==g[2] and g[0]!=g[1] and g[3]!=g[4]
    assert a['voucher_count']==4 and a['sampling_block_count']==2


def test_distinct_materials_share_holdout_block_but_not_discovery_identity():
    rng=np.random.default_rng(81);x=rng.integers(0,4,(10,40),dtype=np.uint8)
    g=['a','b','c','d','e','f','g','h','i','j'];sampling=['place1','place1',*g[2:]]
    a=build_atlas({'locus':x},g,populations=g,sampling_blocks=sampling,replicates=5,minimum_bases=2)
    assert len(set(a['populations']))==10
    assert len(set(a['sampling_blocks']))==9
    for f in a['sources']['locus']['folds']:
        assert (0 in f['train'])==(1 in f['train'])
        assert set(sampling[i] for i in f['train']).isdisjoint(sampling[i] for i in f['test'])
