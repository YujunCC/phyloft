"""Targeted extension: marginalize heterogeneous ancestral coalescence rates."""
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json,sys,time
import numpy as np
from scipy.special import logsumexp,softmax
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
from model import Config
from quadrature import QuadratureLibrary,support
from study import dump,evaluate

RATE_PAIRS=((1.,1.),(.4,.4),(2.5,2.5),(.4,2.5),(2.5,.4))
RATE_PRIOR=(.5,.125,.125,.125,.125)


class AncestralLibrary(QuadratureLibrary):
    def __init__(self,config=Config(),order=3,cache=None):
        self.config=config;self.order=order
        self.signature=sha256((json.dumps(config.__dict__,sort_keys=True)+str(order)
                +Path(__file__).read_text()+Path(__file__).with_name('quadrature.py').read_text()).encode()).hexdigest()
        self.geometries=[];self.rates=[];self.prior=[];self.children=[];self.times=[];self.weights=[]
        for r,prior in zip(RATE_PAIRS,RATE_PRIOR):
            for a in config.terminal:
                for g in config.internal:
                    for o in config.outer:
                        h=(a,g,o);i=len(self.geometries)
                        path=Path(cache)/self.signature[:20]/f'{i}.npz' if cache else None
                        if path and path.exists():
                            with np.load(path,allow_pickle=False) as z:c,t,w=z['children'],z['times'],z['weights']
                        else:
                            c,t,w=support(*h,order,coalescence_rates=r)
                            if path:
                                path.parent.mkdir(parents=True,exist_ok=True)
                                np.savez_compressed(path,children=c,times=t,weights=w)
                        self.geometries.append(h);self.rates.append(r);self.prior.append(prior)
                        self.children.append(c);self.times.append(t);self.weights.append(w)
        # Every geometry emits the three fixed mutation scales in this order.
        self.log_prior=np.log(np.repeat(self.prior,len(config.mutation_multipliers)))
        self.log_prior-=logsumexp(self.log_prior)


def weighted_posterior(e,prior):
    return softmax(logsumexp(e.sum(1)+prior[:,None],axis=0))


def one(folder,args):
    threadpool_limits(1);folder=Path(folder)
    out=ROOT/args['out']/'ancestral_extension'/folder.parent.name/folder.name
    if (out/'result.json').exists():return json.loads((out/'result.json').read_text())
    start=time.perf_counter()
    with np.load(folder/'input.npz',allow_pickle=False) as z:c=z['counts'];train=z['train']
    lib=AncestralLibrary(order=3,cache=ROOT/args['out']/'ancestral_library')
    a,_,coords=lib.emissions(c,train);b,_,_=lib.emissions(c,train,True)
    e=np.concatenate([a,b]);prior=np.tile(lib.log_prior,2)-np.log(2)
    p=weighted_posterior(e,prior)
    hweight=softmax(logsumexp(e.sum(1),axis=1)+prior)
    rate_post=hweight.reshape(2,5,24,3).sum((0,2,3))
    old=json.loads((folder/'result.json').read_text());truth=old['truth']
    result=dict(folder=folder.name,phase=folder.parent.name,truth=truth,support=p,
        scores=dict(ancestral_MSC=evaluate(p,truth)),rate_pair_mass=rate_post,
        seconds=time.perf_counter()-start,
        scope='Targeted exploratory extension tested on previously examined datasets')
    dump(out/'result.json',result)
    np.savez_compressed(out/'emissions.npz',homogeneous=a,heterogeneous=b,coordinates=coords,log_prior=prior)
    print('ancestral',folder.parent.name,folder.name,'correct',result['scores']['ancestral_MSC']['correct'],
          's',round(result['seconds'],1),flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/local_history_pilot_2026-10-31')
    p.add_argument('--workers',type=int,default=3);a=p.parse_args();out=ROOT/a.out
    folders=sorted((out/'stress').glob('ancestral_Ne.[0-9][0-9][0-9]'))+sorted((out/'confirmation').glob('moderate.0[0-5][0-9]'))
    dump(out/'ancestral_extension/protocol.json',dict(rate_pairs=RATE_PAIRS,rate_prior=RATE_PRIOR,
        stage='Exploratory, not confirmation; existing failure cases and matched common-Ne controls',
        selection='All sixty ancestral-size stress datasets and first sixty common-size moderate datasets'))
    AncestralLibrary(order=3,cache=out/'ancestral_library')
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[pool.submit(one,f,vars(a)) for f in folders];rows=[j.result() for j in as_completed(jobs)]
    dump(out/'ancestral_extension/summary.json',dict(cases=rows))


if __name__=='__main__':main()
