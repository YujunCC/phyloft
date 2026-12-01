"""Linked-region composite inference for population-local contact operators.

Observation pairs are working composite terms. A complete inherited region,
not a pair or a site, is the unit of predictive validation and uncertainty.
Population mappings are hypotheses; taxonomic annotations are not fit inputs.
"""
from dataclasses import dataclass
from collections import OrderedDict
import numpy as np
from scipy.optimize import minimize,minimize_scalar
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from scipy.sparse.csgraph import shortest_path
from .coherent_history import canonical,leaves,nodes
from .multiscale_contact import (population_chart,ContactEpoch,coalescent_kernel,linked_pair_emissions,
    active_branches,history_record,restore_history,pair_values,jc_pair_probabilities)


@dataclass
class PairCountData:
    blocks:tuple
    families:np.ndarray
    scales:tuple
    pairs:np.ndarray
    lengths:np.ndarray
    differences:np.ndarray

    @classmethod
    def from_blocks(cls,blocks,families=None,scales=(1.,)):
        blocks=tuple(np.asarray(b,np.uint8) for b in blocks);n=len(blocks[0]);pairs=np.array(np.triu_indices(n,1)).T
        if any(b.ndim!=2 or len(b)!=n or not np.isin(b,[0,1,2,3,4]).all() for b in blocks):raise ValueError('Aligned inherited DNA regions required')
        families=np.zeros(len(blocks),int) if families is None else np.asarray(families,int)
        if families.shape!=(len(blocks),) or np.any(families<0) or np.any(families>=len(scales)):raise ValueError('Valid source families required')
        lengths=[];differences=[]
        for b in blocks:
            a,c=pairs.T;ok=(b[a]<4)&(b[c]<4)
            lengths.append(ok.sum(1));differences.append(np.sum(ok&(b[a]!=b[c]),axis=1))
        return cls(blocks,families,tuple(scales),pairs,np.array(lengths),np.array(differences))

    def subset(self,ids):
        ids=np.asarray(ids,int)
        return PairCountData(tuple(self.blocks[i] for i in ids),self.families[ids],self.scales,self.pairs,self.lengths[ids],self.differences[ids])

    @property
    def observations(self):return len(self.blocks[0])

    def distances(self,mapping):
        """Raw pooled JC distances for proposals; no taxonomic grouping."""
        mapping=np.asarray(mapping,int);n=int(mapping.max())+1
        count=self.lengths.sum(0);p=self.differences.sum(0)/np.maximum(count,1)
        a=-.75*np.log(np.maximum(1-4*p/3,1e-8));a[count==0]=np.nan;full=np.zeros((self.observations,)*2)
        full[self.pairs[:,0],self.pairs[:,1]]=a;full+=full.T;result=np.zeros((n,n))
        for i in range(n):
            for j in range(i):
                values=full[np.ix_(mapping==i,mapping==j)];finite=values[np.isfinite(values)]
                result[i,j]=result[j,i]=finite.mean() if len(finite) else np.nan
        if not np.isfinite(result).all():
            graph=np.where(np.isfinite(result),np.maximum(result,1e-10),np.inf);np.fill_diagonal(graph,0.)
            paths=shortest_path(graph,directed=False);positive=result[np.isfinite(result)&(result>0)]
            fallback=2*positive.max() if len(positive) else .01
            result=np.where(np.isfinite(result),result,np.where(np.isfinite(paths),paths,fallback))
        return result


class LinkedPairObjective:
    polynomial_contact_profile=True
    def __init__(self,data,mapping,quadrature=16,rate_quadrature=5):
        self.data=data;self.mapping=np.asarray(mapping,int);self.n=int(self.mapping.max())+1
        if self.mapping.shape!=(data.observations,) or sorted(set(self.mapping))!=list(range(self.n)):raise ValueError('Contiguous population-assignment hypothesis required')
        pa,pb=np.sort(self.mapping[data.pairs],axis=1).T;popcode=pa*self.n+pb
        self.groups=[];self.quadrature=quadrature;self.rate_quadrature=rate_quadrature;self.cache=OrderedDict();self.cache_bytes=0
        for family in sorted(set(data.families)):
            for length in np.unique(data.lengths[data.families==family]):
                if not length:continue
                region,pair=np.where((data.families[:,None]==family)&(data.lengths==length))
                code=popcode[pair];codes,pi=np.unique(code,return_inverse=True)
                d=data.differences[region,pair];dv,di=np.unique(d,return_inverse=True)
                hist=np.zeros((len(codes),len(dv)));np.add.at(hist,(pi,di),1.)
                self.groups.append(dict(family=int(family),length=int(length),a=codes//self.n,b=codes%self.n,d=dv,hist=hist,regions=region,pi=pi,di=di))
        self.weight=2/max(data.observations-1,1)

    def probabilities(self,c,epochs,rates,sigmas,grid=()):
        kernels={};answer=[]
        for g in self.groups:
            f=g['family'];scale=self.data.scales[f]
            if scale not in kernels:kernels[scale]=coalescent_kernel(c,epochs,scale=scale,breakpoints=grid)
            k=kernels[scale]
            key=(tuple(k['times']),scale,g['length'],tuple(g['d']),float(rates[f]),float(sigmas[f]),self.quadrature,self.rate_quadrature)
            if key not in self.cache:
                self.cache[key]=linked_pair_emissions(k['times'],k['mass'],scale,g['length'],rates[f],count_values=g['d'],
                    quadrature=self.quadrature,rate_sigma=sigmas[f],rate_quadrature=self.rate_quadrature)
                self.cache_bytes+=self.cache[key].nbytes
                while self.cache_bytes>192*1024**2 and len(self.cache)>1:
                    _,old=self.cache.popitem(last=False);self.cache_bytes-=old.nbytes
            else:self.cache.move_to_end(key)
            coef=k['coefficients'][:,g['a'],g['b']]
            answer.append(np.maximum(coef.T@self.cache[key],1e-300))
        return answer

    def score_probabilities(self,probabilities,pointwise=False):
        if pointwise:
            result=np.zeros(len(self.data.blocks))
            for g,p in zip(self.groups,probabilities):
                np.add.at(result,g['regions'],np.log(np.maximum(p[g['pi'],g['di']],1e-300))*self.weight)
            return result
        return self.weight*sum(np.sum(g['hist']*np.log(np.maximum(p,1e-300))) for g,p in zip(self.groups,probabilities))

    def score(self,c,epochs,rates,sigmas,grid=(),pointwise=False):
        return self.score_probabilities(self.probabilities(c,epochs,rates,sigmas,grid),pointwise=pointwise)


class SitePairObjective(LinkedPairObjective):
    """Ablation: integrate rate variation but replace a locus genealogy by its mean."""
    polynomial_contact_profile=False
    def probabilities(self,c,epochs,rates,sigmas,grid=()):
        from scipy.special import gammaln,xlogy,xlog1py
        answer=[];matrices={}
        for g in self.groups:
            f=g['family'];sigma=sigmas[f];key=(f,float(sigma))
            if key not in matrices:
                if sigma:
                    x,w=np.polynomial.hermite.hermgauss(self.rate_quadrature);w=w/np.sqrt(np.pi)
                    rr=rates[f]*np.exp(np.sqrt(2)*sigma*x-sigma*sigma/2)
                else:rr=np.array([rates[f]]);w=np.ones(1)
                matrices[key]=([jc_pair_probabilities(c,epochs,scale=self.data.scales[f],mutation_rate=mu) for mu in rr],w)
            pp,w=matrices[key];d=g['d'];L=g['length'];comb=gammaln(L+1)-gammaln(d+1)-gammaln(L-d+1);value=0.
            for mat,weight in zip(pp,w):
                p=mat[g['a'],g['b']][:,None];value=value+weight*np.exp(comb+xlogy(d,p)+xlog1py(L-d,-p))
            answer.append(np.maximum(value,1e-300))
        return answer


def starting_chart(data,mapping,tree=None):
    distance=data.distances(mapping);n=len(distance)
    if tree is None:
        z=linkage(squareform(distance,checks=False),method='average');lookup={i:i for i in range(n)}
        for j,row in enumerate(z):lookup[n+j]=canonical((lookup[int(row[0])],lookup[int(row[1])]))
        tree=lookup[2*n-2]
    same=np.array(mapping)[data.pairs[:,0]]==np.array(mapping)[data.pairs[:,1]]
    families=len(data.scales);rates=[]
    for f in range(families):
        rows=data.families==f
        if same.any() and data.lengths[rows][:,same].sum():
            ratio=data.differences[rows][:,same].sum()/data.lengths[rows][:,same].sum();mu=max(ratio*data.scales[f]/2,.0002)
        else:
            ratio=data.differences[rows].sum()/max(data.lengths[rows].sum(),1);mu=max(ratio*data.scales[f]/4,.0002)
        rates.append(min(mu,.08))
    mu=float(np.mean(rates));height={i:0. for i in range(n)};ages=[]
    for t in nodes(tree):
        if isinstance(t,int):continue
        a,b=t;h=max(float(distance[np.ix_(leaves(a),leaves(b))].mean())/(2*mu)-1/np.mean(data.scales),height[a],height[b],.0005)
        height[t]=h;ages.append(h)
    return population_chart(tree,ages),rates


def fit_geometry(objective,c,epochs=(),rates=None,sigmas=None,maxiter=45,fit_sigma=True,age_penalty=0.):
    """Nonnegative age gaps allow exact present-population contractions."""
    n=len(c.ages)+1;families=len(objective.data.scales)
    if not epochs and getattr(objective,'analytic_tree',False) and age_penalty==0.:
        from .partitioned_contact import fit_partitioned_tree
        return fit_partitioned_tree(objective,c,[.01]*families if rates is None else rates,
            [0.]*families if sigmas is None else sigmas,maxiter=max(80,maxiter),fit_sigma=fit_sigma and len(objective.data.blocks)>=16)
    ages={i:0. for i in range(n)};ages.update({int(p):float(t) for p,t in zip(c.parents,c.ages)})
    byparent={int(p):list(map(int,ch)) for ch,p in zip(c.children,c.parents)}
    gaps=np.array([ages[p]-max(ages[ch] for ch in byparent[p]) for p in range(n,2*n-1)])
    rates=np.array(rates if rates is not None else [.01]*families);sigmas=np.array(sigmas if sigmas is not None else [.25]*families)
    fit_sigma=fit_sigma and len(objective.data.blocks)>=16
    # Optimize the variance, not its square root: the dispersion score has a
    # nonzero boundary derivative at variance=0, so zero starts can escape.
    initial=np.r_[gaps,np.log(rates),sigmas**2] if fit_sigma else np.r_[gaps,np.log(rates)]
    bounds=[(0.,8.)]*len(gaps)+[(np.log(.00005),np.log(.15))]*families+([(0.,1.4**2)]*families if fit_sigma else [])
    def make(x):
        h={i:0. for i in range(n)};a=[]
        for j,p in enumerate(range(n,2*n-1)):
            h[p]=max(h[ch] for ch in byparent[p])+x[j];a.append(h[p])
        other=population_chart(c.tree,a)
        # Contacts keep their relative position in the overlap interval.
        oldparent={ch:p for p,children in byparent.items() for ch in children};lookup={m:i for i,m in enumerate(c.masks)};relocated=[]
        for e in epochs:
            lower=[];upper=[];newlower=[];newupper=[]
            for r,d,_ in e.routes:
                u,v=lookup[r],lookup[d]
                lower.extend([ages[u],ages[v]]);upper.extend([ages[oldparent[u]],ages[oldparent[v]]])
                newlower.extend([h[u],h[v]]);newupper.extend([h[oldparent[u]],h[oldparent[v]]])
            lo,hi=max(lower),min(upper);newlo,newhi=max(newlower),min(newupper)
            if newhi-newlo<1e-9:raise ValueError('Contact interval collapsed')
            relocated.append(ContactEpoch(float(newlo+(e.time-lo)/(hi-lo)*(newhi-newlo)),e.routes))
        return other,tuple(relocated),np.exp(x[n-1:n-1+families]),np.sqrt(np.maximum(x[-families:],0.)) if fit_sigma else sigmas
    calls=0
    def loss(x):
        nonlocal calls
        calls+=1
        try:
            chart,contacts,mu,sigma=make(x)
            return -objective.score(chart,contacts,mu,sigma)+age_penalty*np.sum(x[:n-1])
        except ValueError:return 1e12+np.sum((x-initial)**2)
    fit=minimize(loss,initial,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=maxiter,ftol=1e-8,maxls=12))
    try:other,e,mu,sigma=make(fit.x)
    except ValueError:other,e,mu,sigma=make(initial)
    return dict(chart=other,epochs=e,rates=mu,sigmas=sigma,score=objective.score(other,e,mu,sigma),calls=calls,success=bool(fit.success),message=str(fit.message))


def epoch_grid(c,steps=3):
    values=np.unique(np.r_[0.,c.ages]);grid=[]
    for lo,hi in zip(values[:-1],values[1:]):
        if hi-lo>1e-8:grid.extend(lo+(hi-lo)*np.linspace(.15,.85,steps))
    return np.array(grid)


def route_proposals(c,grid):
    answer=[]
    for t in grid:
        active=sorted(active_branches(c,float(t)))
        for a in active:
            for b in active:
                if a!=b:answer.append((float(t),int(c.masks[a]),int(c.masks[b])))
    return answer


def screen_contact_routes(objective,c,epochs,rates,grid,limit=384):
    """Rank routes by residual profiles, then retain endpoint/time diversity.

    This is a proposal screen only. Retained routes are evaluated with the
    linked-region count law and continuous exposure profiling.
    """
    n=objective.n;mapping=objective.mapping;data=objective.data;residual=np.zeros((n,n));supply=np.zeros((n,n))
    a,b=np.sort(mapping[data.pairs],axis=1).T
    for f,scale in enumerate(data.scales):
        rows=data.families==f;length=data.lengths[rows].sum(0);different=data.differences[rows].sum(0)
        expected=jc_pair_probabilities(c,epochs,scale=scale,mutation_rate=rates[f]);valid=length>0
        observed=different[valid]/length[valid]
        # Normalize the nuisance mutation scale; no taxonomy enters the screen.
        p=expected[a[valid],b[valid]];r=(observed-p)/max(2*rates[f],1e-8)
        w=np.sqrt(np.minimum(length[valid],200.))
        np.add.at(residual,(a[valid],b[valid]),r*w);np.add.at(supply,(a[valid],b[valid]),w)
    residual+=np.triu(residual,1).T;supply+=np.triu(supply,1).T
    residual/=np.maximum(supply,1.)
    times=pair_values(c,epochs);coaltime=times-1.;sets={i:np.array([j for j in range(n) if m&(1<<j)],int) for i,m in enumerate(c.masks)}
    proposals=[]
    for t in grid:
        active=sorted(active_branches(c,float(t)))
        for u in active:
            ia=sets[u];outside=np.array([j for j in range(n) if not c.masks[u]&(1<<j)],int)
            for v in active:
                if u==v:continue
                ib=sets[v];r0=int(ia[0]);d0=int(ib[0]);delta=times[d0,outside]-times[r0,outside]
                in_d=np.isin(outside,ib);delta[in_d]=t-coaltime[r0,outside[in_d]]
                value=float(np.sum(residual[np.ix_(ia,outside)]*delta[None,:]))
                if len(ia)>1 or supply[r0,r0]>0:
                    within=2*max(coaltime[r0,d0]-t,0.)*np.exp(-np.maximum(t-coaltime[np.ix_(ia,ia)],0.))
                    value+=.5*float(np.sum(residual[np.ix_(ia,ia)]*within))
                proposals.append((value,(float(t),int(c.masks[u]),int(c.masks[v]))))
    proposals.sort(key=lambda x:-x[0]);chosen=[];per_pair={}
    for value,route in proposals:
        key=route[1:]
        if per_pair.get(key,0)>=2:continue
        per_pair[key]=per_pair.get(key,0)+1;chosen.append(route)
        if len(chosen)>=limit:break
    return chosen,len(proposals)


def with_route(epochs,time,recipient,donor,gamma):
    groups={float(e.time):list(e.routes) for e in epochs};routes=groups.setdefault(float(time),[])
    routes[:]=[r for r in routes if r[:2]!=(recipient,donor)]
    if gamma>1e-12:routes.append((recipient,donor,float(gamma)))
    return tuple(ContactEpoch(t,tuple(r)) for t,r in sorted(groups.items()) if r)


def relocate_contacts(old,new,epochs):
    """Retain a shared epoch's position inside its common overlap interval."""
    def interval(c,e):
        n=len(c.ages)+1;age={i:0. for i in range(n)};age.update({int(p):float(t) for p,t in zip(c.parents,c.ages)})
        lookup={m:i for i,m in enumerate(c.masks)};parent={int(ch):int(p) for children,p in zip(c.children,c.parents) for ch in children}
        endpoints=[lookup[m] for r,d,_ in e.routes for m in (r,d)]
        return max(age[i] for i in endpoints),min(age[parent[i]] for i in endpoints)
    result=[]
    for e in epochs:
        lo,hi=interval(old,e);a,b=interval(new,e)
        if b-a<=1e-9:raise ValueError('No common branch overlap')
        result.append(ContactEpoch(float(a+(e.time-lo)/(hi-lo)*(b-a)),e.routes))
    return tuple(result)


def select_regions(pointwise_scores,complexities,z=None,alpha=.05):
    """Prefer a simpler model within one paired region uncertainty margin.

    The default one-sided threshold corrects for the number of nonbaseline
    candidates considered on validation regions. The uncertainty units are
    independent inherited regions.
    """
    values=np.asarray(pointwise_scores);complexities=np.asarray(complexities)
    if values.ndim!=2 or len(values)!=len(complexities) or values.shape[1]<2:raise ValueError('At least two independent validation regions required')
    if z is None:
        from scipy.stats import norm
        z=float(norm.ppf(1-alpha/max(len(values)-1,1)))
    best=int(np.argmax(values.sum(1)));eligible=[];comparisons=[]
    for i in range(len(values)):
        d=values[best]-values[i];se=float(np.std(d,ddof=1)/np.sqrt(len(d)))
        accepted=float(d.mean())<=z*se+1e-10
        comparisons.append(dict(candidate=i,loss_per_region=float(d.mean()),paired_se=se,eligible=bool(accepted)))
        if accepted:eligible.append(i)
    chosen=min(eligible,key=lambda i:(complexities[i],-values[i].sum()))
    return chosen,dict(unconstrained_best=best,z=z,comparisons=comparisons)


def optimize_route(objective,c,epochs,rates,sigmas,route,grid):
    time,r,d=route;clean=with_route(epochs,time,r,d,0.)
    for e in clean:
        if abs(e.time-time)<1e-12 and any(a==r for a,_,_ in e.routes):return None
    if objective.polynomial_contact_profile:
        p0=objective.probabilities(c,clean,rates,sigmas,grid)
        ph=objective.probabilities(c,with_route(clean,time,r,d,.5),rates,sigmas,grid)
        p1=objective.probabilities(c,with_route(clean,time,r,d,1.),rates,sigmas,grid)
        middle=[np.maximum(2*h-.5*(a+b),0.) for a,h,b in zip(p0,ph,p1)]
        def score(g):return objective.score_probabilities([(1-g)**2*a+2*g*(1-g)*m+g*g*b for a,m,b in zip(p0,middle,p1)])
        gs=np.linspace(0,1,25)
    else:
        def score(g):return objective.score(c,with_route(clean,time,r,d,g),rates,sigmas,grid)
        gs=np.linspace(0,1,9)
    ss=np.array([score(g) for g in gs]);j=int(np.argmax(ss));lo=gs[max(j-1,0)];hi=gs[min(j+1,len(gs)-1)]
    fit=minimize_scalar(lambda g:-score(g),bounds=(lo,hi),method='bounded',options=dict(xatol=1e-6))
    gamma,value=max([(0.,ss[0]),(1.,ss[-1]),(float(fit.x),-float(fit.fun))],key=lambda a:a[1])
    return dict(gamma=gamma,score=value,epochs=with_route(clean,time,r,d,gamma),route=route)


def sparse_contacts(objective,c,rates,sigmas,*,max_routes=3,proposal_budget=96,steps=2,verbose=None,initial_epochs=(),screen_limit=None):
    """Continuous local exposures; exact quadratic route profiling."""
    grid=np.unique(np.r_[epoch_grid(c,steps=steps),[e.time for e in initial_epochs]])
    epochs=tuple(initial_epochs);path=[]
    if screen_limit:
        allroutes,_=screen_contact_routes(objective,c,epochs,rates,grid,limit=screen_limit)
        grid=np.unique([r[0] for r in allroutes]+[e.time for e in epochs])
    else:allroutes=route_proposals(c,grid)
    current=objective.score(c,epochs,rates,sigmas,grid)
    path.append(dict(epochs=epochs,score=current))
    for k in range(max_routes):
        # A small probability derivative ranks every legal route. The contact
        # can involve a population or an ancestor; names never rank routes.
        proposals=[]
        for route in allroutes:
            time,r,d=route
            try:
                value=objective.score(c,with_route(epochs,time,r,d,.08),rates,sigmas,grid)
                proposals.append((value,route))
            except ValueError:continue
        proposals.sort(key=lambda x:-x[0]);best=None
        for _,route in proposals[:proposal_budget]:
            fit=optimize_route(objective,c,epochs,rates,sigmas,route,grid)
            if fit and (best is None or fit['score']>best['score']):best=fit
        if best is None or best['score']<=current+1e-7:break
        epochs=best['epochs'];current=best['score']
        for sweep in range(2):
            routes=[(e.time,r,d) for e in epochs for r,d,_ in e.routes]
            for route in routes:
                fit=optimize_route(objective,c,epochs,rates,sigmas,route,grid)
                if fit:epochs=fit['epochs'];current=fit['score']
        path.append(dict(epochs=epochs,score=current))
        if verbose:verbose(k+1,current,epochs)
    return path
