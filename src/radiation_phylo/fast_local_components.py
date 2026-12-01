"""Numerically equivalent scanner with reused observations and gamma tables."""
import numpy as np
from scipy.special import gammaln
from .local_components import Component


class _Profiles:
    def __init__(self,x):
        self.x=x;self.o=np.stack([x==b for b in range(4)],axis=-1)
        self.gamma_half=gammaln(np.arange(len(x)+1)+.5)
        self.gamma_total=gammaln(np.arange(len(x)+1)+2.)
        self.constant=float(gammaln(2.)-4*gammaln(.5))

    def integrated(self,c):
        # Preserve the original floating-point operation order, including tie
        # ordering between sites whose integrated evidence is nearly identical.
        return gammaln(2.)-self.gamma_total[c.sum(-1)]+(self.gamma_half[c]-gammaln(.5)).sum(-1)

    def fingerprint(self,mem,known,max_sites):
        mem=mem&known
        if mem.sum()<2 or (~mem&known).sum()<2:return None
        fg=self.o[mem&known].sum(0);bg=self.o[~mem&known].sum(0)
        nf,nb=fg.sum(-1),bg.sum(-1)
        gain=self.integrated(fg)+self.integrated(bg)-self.integrated(fg+bg)
        p=(fg+.5)/(nf[:,None]+2.);q=(bg+.5)/(nb[:,None]+2.)
        gain[(nf<2)|(nb<2)|((p-q).max(-1)<.35)]=-np.inf
        sites=np.flatnonzero(gain>0);sites=sites[np.argsort(-gain[sites],kind='stable')][:max_sites]
        if len(sites)<2:return None
        return Component(mem.copy(),known.copy(),sites,gain[sites],p[sites],q[sites],float(mem.mean()),float(gain[sites].sum()))


def discover_fast(x,*,max_sites=8,max_components=30,refine=True):
    x=np.asarray(x,np.uint8)
    if x.ndim!=2 or np.any(x>4):raise ValueError('Expected sample x site matrix: ACGT=0..3, missing=4')
    if len(x)<4:return []
    counts=np.stack([(x==b).sum(0) for b in range(4)],axis=-1)
    active=np.flatnonzero((counts>=2).sum(-1)>=2);xa=x[:,active];context=_Profiles(xa)
    seeds={}
    for j in range(len(active)):
        called=xa[:,j]<4
        for state in range(4):
            mem=xa[:,j]==state
            if 2<=mem.sum()<=called.sum()/2 and (called&~mem).sum()>=2:
                seeds.setdefault((np.packbits(mem).tobytes(),np.packbits(called).tobytes()),(mem,called))
    candidates=[]
    for mem,known in seeds.values():
        model=context.fingerprint(mem,known,max_sites)
        if model is None:continue
        if refine:
            for _ in range(8):
                _,_,decision=model.predict(xa,max_sites,2);mem=decision==1;known=decision!=-1
                if mem.sum()>len(x)/2:model=None;break
                if np.array_equal(mem,model.members) and np.array_equal(known,model.known):break
                model=context.fingerprint(mem,known,max_sites)
                if model is None:break
            else:model=None
        if model is not None:
            model.sites=active[model.sites];candidates.append(model)
    candidates.sort(key=lambda c:(-c.score,tuple(np.flatnonzero(c.members))))
    result=[]
    for c in candidates:
        if any((c.members&d.members).sum()/max(1,(c.members|d.members).sum())>=.8 for d in result):continue
        result.append(c)
        if len(result)>=max_components:break
    return result
