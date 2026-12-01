"""Exhaust all three quartet relationships in the existing JC profile fitter.

This avoids attributing gene-tree search/zero-edge behavior to a new model.
The profile emission is a conventional nuisance-optimized likelihood; the
optional soft-MSC summary is a fixed two-stage control, not an innovation.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json,sys,time
import numpy as np
from scipy.special import logsumexp,softmax
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
from radiation_phylo.migration_field.source_quartet import fit_source_relationship
from study import dump,evaluate


def one(folder):
    threadpool_limits(1);folder=Path(folder);path=folder/'profile_baseline/result.json'
    if path.exists():return json.loads(path.read_text())
    start=time.perf_counter()
    with np.load(folder/'input.npz',allow_pickle=False) as z:c=z['counts']
    # Skip fully absent loci; observation likelihood is exactly neutral.
    fitted=[fit_source_relationship(x) for x in c]
    ll=np.array([[r['log_likelihood'] for r in f['candidates']] for f in fitted])
    concat=fit_source_relationship(c.sum(0))
    cll=np.array([r['log_likelihood'] for r in concat['candidates']])
    # Standard unrooted split index 03|12 is the ingroup BC sister relation.
    tied=np.isclose(ll,ll.max(1,keepdims=True),atol=1e-6,rtol=0)
    hard=(tied/tied.sum(1,keepdims=True)).mean(0)
    soft=softmax(ll,axis=1)
    b=np.array([0.,.05,.15,.6,2.4])
    other=np.exp(-b)/3;own=1-2*other
    evidence=[]
    for t in range(3):
        value=own[:,None]*soft[None,:,t]+other[:,None]*(1-soft[None,:,t])
        evidence.append(logsumexp(np.log(value).sum(1))-np.log(len(b)))
    tied_concat=np.isclose(cll,cll.max(),atol=1e-6,rtol=0)
    supports=dict(exhaustive_concat_ML=tied_concat/tied_concat.sum(),
        exhaustive_gene_ML_vote=hard,profile_soft_vote=soft.mean(0),
        profile_soft_MSC=softmax(evidence))
    truth=json.loads((folder/'result.json').read_text())['truth']
    result=dict(folder=folder.name,truth=truth,supports=supports,
        scores={m:evaluate(v,truth,m=='profile_soft_MSC') for m,v in supports.items()},
        seconds=time.perf_counter()-start,
        optimizer_nonconvergence=sum(not row['converged'] for f in fitted for row in f['candidates']))
    dump(path,result)
    np.savez_compressed(path.parent/'locus_log_likelihoods.npz',ll=ll,concat=cll)
    print('exhaustive_profile',folder.name,'sec',round(result['seconds'],1),flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/local_history_pilot_2026-10-31')
    p.add_argument('--phase',default='confirmation');p.add_argument('--workers',type=int,default=3)
    a=p.parse_args();base=ROOT/a.out/a.phase
    folders=sorted(base.glob('*.[0-9][0-9][0-9]'))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[pool.submit(one,f) for f in folders];rows=[j.result() for j in as_completed(jobs)]
    dump(base/'profile_summary.json',dict(cases=rows,
        protocol='Exhaustive three splits, existing analytic JC fitter, two starts and fallback; no demographic truth fit'))


if __name__=='__main__':main()
