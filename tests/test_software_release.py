from pathlib import Path
from itertools import combinations
import json
import subprocess
import sys
import numpy as np
import pytest
from scipy.special import logsumexp
from radiation_phylo._regional_kernels import InternalLibrary,CoherentLibrary
from radiation_phylo.backbone import RegionalEvidence,BackboneConfig,fit,local_prior
from radiation_phylo.software_io import load_dataset,prepare_fasta,metadata_for


def test_extracted_kernels_match_frozen_numerical_outputs():
    from threadpoolctl import threadpool_limits
    with np.load(Path(__file__).parent/'fixtures/frozen_kernels.npz',allow_pickle=False) as z:
        with threadpool_limits(1):
            np.testing.assert_allclose(InternalLibrary().evidence(z['counts']),z['internal'],atol=1e-10,rtol=0)
            fields,_=CoherentLibrary().fields(z['counts'][None])
            actual=logsumexp(fields+local_prior()[None,None,:,:,None],axis=(0,2,3))-np.log(len(fields))
            np.testing.assert_allclose(actual,z['anchored'],atol=1e-10,rtol=0)


def test_fasta_union_metadata_and_sample_local_mask(tmp_path):
    cp=tmp_path/'cp.fa';its=tmp_path/'its.fa'
    cp.write_text('>a\nAAC-GT\n>b\nAACCGT\n')
    its.write_text('>b\nACGT\n>c\nACGN\n')
    meta=tmp_path/'meta.json';meta.write_text(json.dumps({'a':{'reviewed_name':'Species A'}}))
    out=prepare_fasta([f'cp={cp}',f'ITS={its}'],tmp_path/'input.npz',meta,1)
    d=load_dataset(out)
    assert d.ids==['a','b','c']
    assert d.sources['cp'][0].tolist()==[0,0,4,4,4,3]
    assert (d.sources['cp'][1]<4).all()
    assert (d.sources['ITS'][0]==4).all()
    assert metadata_for(d.ids,out.with_suffix('.metadata.json'))[0]['reviewed_name']=='Species A'


def test_duplicate_ids_and_split_identity_are_rejected(tmp_path):
    p=tmp_path/'bad.npz'
    np.savez(p,ids=['a','a'],cp=np.zeros((2,4)))
    with pytest.raises(ValueError,match='unique'):load_dataset(p)
    np.savez(p,ids=['a','b'],populations=['same','same'],sampling_blocks=['x','y'],cp=np.zeros((2,4)))
    with pytest.raises(ValueError,match='one sampling block'):load_dataset(p)


def test_linked_blocks_are_concatenated_not_counted_as_independent(tmp_path):
    p=tmp_path/'linked.npz'
    np.savez(p,ids=['a','b','c','d'],dna=np.zeros((3,4,5),np.uint8),region_blocks=['plastid','plastid','nuclear'])
    d=load_dataset(p)
    assert [x.shape for x in d.regions]==[(4,10),(4,5)]


def tiny_regions(n=6):
    rng=np.random.default_rng(17)
    dna=np.tile(rng.integers(0,4,(2,1,25),dtype=np.uint8),(1,n,1))
    for i in range(n):dna[:,i,i:i+3]=(dna[:,i,i:i+3]+1)%4
    return list(dna)


def test_backbone_resume_preserves_sample_names_and_rejects_changed_input(tmp_path):
    ids=['a a',"b'b",'c','d','e','out']
    cfg=BackboneConfig(initial_panels=6,stages=1,added_panels=3,rounds=3,order=2)
    regions=tiny_regions()
    r=fit(regions,ids,out=tmp_path,config=cfg,progress=None)
    assert len(r['ids'])==6 and "'a a'" in r['newick'] and "'b''b'" in r['newick']
    # Recover from a completed initial search and per-quartet checkpoints.
    (tmp_path/'result.json').unlink()
    recovered=fit(regions,ids,out=tmp_path,config=cfg,progress=None)
    assert recovered['tree']==r['tree'] and recovered['score']==r['score']
    changed=[x.copy()for x in regions];changed[0][0,0]=(int(changed[0][0,0])+1)%4
    with pytest.raises(ValueError,match='changed'):fit(changed,ids,out=tmp_path,config=cfg,progress=None)


def test_population_representatives_require_explicit_policy(tmp_path):
    regions=tiny_regions();ids=[str(i)for i in range(6)];pops=['one','one','two','three','four','five']
    with pytest.raises(ValueError,match='Repeated population'):
        fit(regions,ids,populations=pops,out=tmp_path/'a',progress=None)
    r=fit(regions,ids,populations=pops,out=tmp_path/'b',representatives='best-covered',
          config=BackboneConfig(rounds=2,stages=0,order=1),progress=None)
    assert len(r['ids'])==5 and r['unrepresented_input_indices']==[1]


def test_cli_full_workbench_and_new_sample_query(tmp_path):
    root=Path(__file__).resolve().parents[1]
    out=tmp_path/'demo'
    def run(*args):
        return subprocess.run([sys.executable,'-m','radiation_phylo',*map(str,args)],
                              cwd=tmp_path,check=True,capture_output=True,text=True)
    run('analyze','--data',root/'examples/paired_sources.npz','--metadata',root/'examples/metadata.json',
        '--out',out,'--tree-mode','per-source','--replicates',2,'--panels',12,'--stages',0,
        '--rounds',2,'--order',1,'--search-mode','nni')
    result=json.loads((out/'result.json').read_text())
    assert result['materials']==12 and set(result['backbone_sources'])=={'cp','ITS'}
    atlas=json.loads((out/'roef/atlas.json').read_text(encoding='utf8'))
    assert sum(len(s['edges'])for s in atlas['sources'].values())>0
    html=(out/'report.html').read_text(encoding='utf8')
    assert 'data-layer="connections"' in html and 'data-edge' in html and 'sample_01' in html
    model=next((out/'roef/models').glob('cp_*.npz'))
    run('query','--model',model,'--data',root/'examples/paired_sources.npz','--source','cp',
        '--out',tmp_path/'queries','--exclude-matching-population')
    rows=json.loads((tmp_path/'queries/queries.json').read_text())['samples']
    assert len(rows)==12
    assert all(all(v['id']!=r['id']for v in r['references'])for r in rows)


@pytest.mark.parametrize('command', [[], ['prepare'], ['roef'], ['backbone'], ['analyze'],
                                    ['query'], ['history'], ['predict']])
def test_cli_help_for_installed_interfaces(command,tmp_path):
    run=subprocess.run([sys.executable,'-m','radiation_phylo',*command,'--help'],cwd=tmp_path,
                       check=True,capture_output=True,text=True)
    assert 'usage:' in run.stdout
