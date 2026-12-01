"""Deterministic integration audit, with no new data-dependent model choices."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import argparse,json,sys,time
import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
from model import Config,infer,join_rate_models
from quadrature import QuadratureLibrary
from study import dump,evaluate


def one(folder,order,out,public=False):
    threadpool_limits(1);folder=Path(folder);out=Path(out)
    path=out/('public' if public else 'simulation')/f'order{order}'/folder.name/'result.json'
    if path.exists():return json.loads(path.read_text())
    start=time.perf_counter()
    with np.load(folder/'emissions.npz',allow_pickle=False) as z:
        if public:c=z['counts'];train=z['train'];test=z['test'];chrom=z['chromosome']
        else:
            with np.load(folder/'input.npz',allow_pickle=False) as x:c=x['counts'];train=x['train'];test=x['test']
    library=QuadratureLibrary(Config(),order=order,cache=out/'library')
    homogeneous,sitewise,coordinates=library.emissions(c,train)
    heterogeneous,_,_=library.emissions(c,train,True)
    combined=join_rate_models(homogeneous,heterogeneous)
    result=infer(combined,train,test)
    original=json.loads((folder/'result.json').read_text())
    if public:
        delta=np.array(result['predictive_delta'])
        by_chr=np.array([delta[chrom[test]==ch].sum() for ch in sorted(set(chrom[test]))])
        se=float(by_chr.std(ddof=1)/np.sqrt(len(by_chr)))
        selected=bool(by_chr.mean()>2*se)
        result.update(mixture_selected=selected,
            selected_support=result['mixture_mass'] if selected else result['pure_support'],
            heldout_chromosome_delta_mean=float(by_chr.mean()),heldout_chromosome_delta_se=se,
            heldout_chromosome_delta=by_chr,taxa=original['taxa'])
    else:
        truth=original['truth']
        result.update(truth=truth,scores=dict(
            rate_linked_MSC=evaluate(result['pure_support'],truth),
            rate_linked_mixture=evaluate(result['selected_support'],truth)))
    result.update(order=order,folder=folder.name,seconds=time.perf_counter()-start)
    dump(path,result)
    np.savez_compressed(path.parent/'emissions.npz',homogeneous=homogeneous,heterogeneous=heterogeneous,
                        coordinates=coordinates)
    print('quadrature',order,folder.name,'sec',round(result['seconds'],1),flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/local_history_pilot_2026-10-31')
    p.add_argument('--phase',default='confirmation');p.add_argument('--orders',nargs='+',type=int,default=[3,5])
    p.add_argument('--per-scenario',type=int,default=60);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--public',action='store_true');p.add_argument('--only',nargs='+');a=p.parse_args()
    base=ROOT/a.out;out=base/'quadrature'
    folders=sorted((base/'heliconius').glob('rate_triple_*')) if a.public else sorted((base/a.phase).glob('*.[0-9][0-9][0-9]'))
    if not a.public:folders=[f for f in folders if int(f.name.split('.')[-1])<a.per_scenario]
    if a.only:folders=[f for f in folders if f.name in a.only]
    for order in a.orders:QuadratureLibrary(Config(),order=order,cache=out/'library')
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[pool.submit(one,f,o,out,a.public) for o in a.orders for f in folders]
        rows=[j.result() for j in as_completed(jobs)]
    dump(out/('public_run.json' if a.public else 'simulation_run.json'),dict(options=vars(a),cases=rows))


if __name__=='__main__':main()
