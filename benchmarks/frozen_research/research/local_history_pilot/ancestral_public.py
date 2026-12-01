"""Check whether ancestral-size variation explains the two surviving signals."""
from pathlib import Path
import sys,json,argparse
import numpy as np
from scipy.special import softmax,logsumexp
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
from ancestral import AncestralLibrary,weighted_posterior
from model import mixture_bank
from study import dump

OUT=ROOT/'results/local_history_pilot_2026-10-31'


def predict(e,prior,train,test):
    p=e[:,train].sum(1)+prior[:,None]
    p=p.ravel()-logsumexp(p)
    future=e[:,test].transpose(1,0,2).reshape(len(test),-1)
    return logsumexp(future+p[None],axis=1)


def main():
    threadpool_limits(1)
    parser=argparse.ArgumentParser();parser.add_argument('--order',type=int,default=3);args=parser.parse_args()
    lib=AncestralLibrary(order=args.order,cache=OUT/'ancestral_library')
    for name in ('rate_triple_015','rate_triple_025'):
        with np.load(OUT/'heliconius'/name/'emissions.npz',allow_pickle=False) as z:
            c=z['counts'];train=z['train'];test=z['test'];chrom=z['chromosome']
        homo,_,coords=lib.emissions(c,train);hetero,_,_=lib.emissions(c,train,True)
        e=np.concatenate([homo,hetero]);prior=np.tile(lib.log_prior,2)-np.log(2)
        alt,components=mixture_bank(e)
        delta=predict(alt,prior,train,test)-predict(e,prior,train,test)
        by_chr=np.array([delta[chrom[test]==ch].sum() for ch in sorted(set(chrom[test]))])
        se=float(by_chr.std(ddof=1)/np.sqrt(len(by_chr)))
        posterior=softmax((alt.sum(1)+prior[:,None]).ravel()).reshape(len(alt),-1)
        result=dict(triple=name,pure_support=weighted_posterior(e,prior),
            mixture_mass=posterior.sum(0)@components,
            heldout_chromosome_delta=by_chr,heldout_chromosome_delta_mean=float(by_chr.mean()),
            heldout_chromosome_delta_se=se,mixture_selected=bool(by_chr.mean()>2*se),
            scope='Post-selection mechanism comparison on the two numerically surviving candidates; exploratory')
        result['order']=args.order
        dest=OUT/'ancestral_extension/public'
        if args.order!=3:dest=dest/f'order{args.order}'
        dump(dest/name/'result.json',result)
        print(name,result['mixture_selected'],result['heldout_chromosome_delta_mean'],se,flush=True)


if __name__=='__main__':main()
