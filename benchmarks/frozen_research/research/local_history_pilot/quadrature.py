"""Positive deterministic cubature for a rooted three-ingroup MSC history.

Enumerate every ranked merger path, including ancestral polymorphism surviving
past the outgroup split. Finite epochs use truncated-exponential quantiles;
the ancestral tail uses Gauss-Laguerre. No gene tree is selected or discarded
according to the observed DNA. This extends the project's balanced quartet
integration machinery to an explicit three-ingroup/outgroup observation chart.
"""
from itertools import combinations, permutations
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from scipy.special import roots_laguerre, logsumexp
from numpy.polynomial.legendre import leggauss
from model import Config, Library, full_columns, mean_difference, PERMUTATIONS
from radiation_phylo.migration_field.fourier_quartet import probabilities
from radiation_phylo.migration_field import partial_patterns as pp


def support(terminal, internal, outer, order=4, coalescence_rates=(1.,1.)):
    x,w=leggauss(order);x=(x+1)/2;w=w/2
    tail,tw=roots_laguerre(order)
    boundaries=(terminal+internal,terminal+internal+outer,np.inf)
    groups=(3,7,15)
    pieces=[]

    def visit(epoch,live,masks,children,times,weight,current):
        if len(live)==1:
            pieces.append((np.broadcast_to(np.array(children),(len(weight),3,2)).copy(),times,weight))
            return
        group=groups[epoch]
        pairs=[(a,b) for a,b in combinations(range(len(live)),2)
               if masks[a]&group==masks[a] and masks[b]&group==masks[b]]
        pair_count=len(pairs)
        rate=pair_count*(coalescence_rates[epoch] if epoch<2 else 1.)
        if not pair_count:
            if epoch==2:raise ArithmeticError('Unmerged ancestral lineages')
            visit(epoch+1,live,masks,children,times,weight,np.full(len(weight),boundaries[epoch]))
            return
        if epoch<2:
            width=np.maximum(boundaries[epoch]-current,0.)
            no_event=np.exp(-rate*width)
            visit(epoch+1,live,masks,children,times,weight*no_event,
                  np.full(len(weight),boundaries[epoch]))
            event=-np.expm1(-rate*width)
            if not np.any(event>0):return
            t=current[:,None]-np.log1p(-event[:,None]*x[None])/rate
            weights=weight[:,None]*event[:,None]*w[None]/pair_count
        else:
            t=current[:,None]+tail[None]/rate
            weights=np.broadcast_to(weight[:,None]*tw[None]/pair_count,t.shape)
        expanded=np.repeat(times,order,axis=0)
        node=4+len(children);expanded[:,node]=t.ravel()
        for a,b in pairs:
            rest=[j for j in range(len(live)) if j not in (a,b)]
            visit(epoch,[node]+[live[j] for j in rest],
                  [masks[a]|masks[b]]+[masks[j] for j in rest],
                  children+[[live[a],live[b]]],expanded,weights.ravel(),t.ravel())

    visit(0,[0,1,2,3],[1,2,4,8],[],np.zeros((1,7)),np.ones(1),np.array([terminal]))
    children=np.concatenate([p[0] for p in pieces])
    times=np.concatenate([p[1] for p in pieces]);weights=np.concatenate([p[2] for p in pieces])
    positive=weights>0;children,times,weights=children[positive],times[positive],weights[positive]
    if not np.isclose(weights.sum(),1.,atol=1e-12):raise ArithmeticError('Cubature lost genealogy mass')
    return children,times,weights


class QuadratureLibrary(Library):
    def __init__(self,config=Config(),order=4,cache=None):
        self.config=config;self.order=order
        self.geometries=[(a,g,o) for a in config.terminal for g in config.internal for o in config.outer]
        self.signature=sha256((json.dumps(config.__dict__,sort_keys=True)+str(order)
                              +Path(__file__).read_text()).encode()).hexdigest()
        self.children=[];self.times=[];self.weights=[]
        for i,h in enumerate(self.geometries):
            path=Path(cache)/self.signature[:20]/f'{i}.npz' if cache else None
            if path and path.exists():
                with np.load(path,allow_pickle=False) as z:c,t,w=z['children'],z['times'],z['weights']
            else:
                c,t,w=support(*h,order)
                if path:
                    path.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(path,children=c,times=t,weights=w)
            self.children.append(c);self.times.append(t);self.weights.append(w)

    def emissions(self,counts,calibration_ids,rate_heterogeneity=False):
        counts=np.asarray(counts,float);d=mean_difference(counts[np.asarray(calibration_ids)])
        # Short loci often have identical sufficient statistics. Evaluate each
        # distinct observation once, then restore the original regional order.
        unique,inverse=np.unique(counts,axis=0,return_inverse=True)
        permuted=[pp.permute_counts(unique,q) for q in PERMUTATIONS]
        linked=[];sitewise=[];coordinates=[]
        for hi,(h,children,times,weight) in enumerate(zip(self.geometries,self.children,self.times,self.weights)):
            # Analytic expected mean pair distance, independent of quadrature order.
            a,g,o=h
            rab,rabc=self.rates[hi] if hasattr(self,'rates') else (1.,1.)
            after_g=-np.expm1(-rabc*o)/rabc+np.exp(-rabc*o)
            eab=a-np.expm1(-rab*g)/rab+np.exp(-rab*g)*after_g
            eac=a+g+after_g
            mean_time=2*(eab+2*eac+3*(a+g+o+1))/6
            scale=max(d,1e-7)/mean_time
            # Symmetrization makes numerical permutation neutrality exact even
            # before cubature convergence of the emission integral.
            autos=[(0,1,2)]
            # Every pair path is explicitly present with its probability;
            # no Monte Carlo symmetry expansion is needed.
            for factor in self.config.mutation_multipliers:
                rates=self.config.rate_multipliers if rate_heterogeneity else (1.,)
                rw=np.array(self.config.rate_weights) if rate_heterogeneity else np.ones(1)
                by_rate=[];mean_rate=[]
                for rate in rates:
                    p=probabilities(children,times,scale*factor*rate)
                    # Average arrays over symmetries only when their path
                    # probabilities are also exchanged, i.e. append support.
                    p=np.concatenate([p[:,full_columns((*q,3))] for q in autos])
                    gene_weights=np.tile(weight/len(autos),len(autos))
                    partial=np.maximum(p@pp.MARGINAL_MAP.T,1e-300)
                    lp=np.log(partial)
                    result=[]
                    # Bound the region x genealogy workspace on larger orders.
                    for c in permuted:
                        value=np.full(len(c),-np.inf)
                        for lo in range(0,len(lp),4096):
                            hi=min(lo+4096,len(lp))
                            value=np.logaddexp(value,logsumexp(c@lp[lo:hi].T+np.log(gene_weights[lo:hi])[None],axis=1))
                        result.append(value)
                    by_rate.append(np.stack(result,axis=-1))
                    mean_rate.append(gene_weights@partial)
                linked.append(logsumexp(np.array(by_rate)+np.log(rw)[:,None,None],axis=0))
                meanp=np.einsum('r,rk->k',rw,np.array(mean_rate))
                sitewise.append(np.stack([c@np.log(meanp) for c in permuted],axis=-1))
                coordinates.append((*h,scale*factor,rab,rabc))
        return np.array(linked)[:,inverse],np.array(sitewise)[:,inverse],np.array(coordinates)
