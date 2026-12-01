"""All fifteen JC-symmetric four-taxon patterns and coherent tree pruning.

The quartet implementation integrates one genealogy shared by all four
taxa, rather than averaging four separately marginalized triplet views.
"""
import numpy as np
from scipy.special import gammaln
from .contraction import contract


def partitions(n=4):
    rows=[]
    def visit(row):
        if len(row)==n:rows.append(tuple(row));return
        for label in range(max(row)+2):visit(row+[label])
    visit([0])
    return np.array(rows,int)


PATTERNS=partitions()
MULTIPLICITY=np.array([np.prod(np.arange(4,4-len(set(p)),-1)) for p in PATTERNS])
PAIRS=((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))
LOOKUP=np.full(64,-1,int)
for j,p in enumerate(PATTERNS):
    LOOKUP[sum((int(p[a]==p[b])<<i) for i,(a,b) in enumerate(PAIRS))]=j


def pattern_counts(chars):
    a=np.asarray(chars)
    if a.ndim!=3 or a.shape[1]!=4 or not np.isin(a,[0,1,2,3]).all():
        raise ValueError("Region x four taxa x sites called DNA required")
    code=np.zeros((a.shape[0],a.shape[2]),np.uint8)
    for j,(b,c) in enumerate(PAIRS):code|=(a[:,b]==a[:,c]).astype(np.uint8)<<j
    labels=LOOKUP[code]
    flat=labels+15*np.arange(len(a))[:,None]
    return np.bincount(flat.ravel(),minlength=len(a)*15).reshape(len(a),15)


def triplet_map():
    maps=[]
    for view in ((0,1,2),(0,1,3),(2,3,0),(2,3,1)):
        m=np.zeros((5,15),int)
        for j,p in enumerate(PATTERNS[:,view]):
            a,b,c=p
            k=0 if a==b==c else 1 if a==b else 2 if a==c else 3 if b==c else 4
            m[k,j]=1
        maps.append(m)
    return np.vstack(maps)


def probabilities(children,times,mu):
    """Felsenstein pruning; children use leaves 0..3, internals 4..6."""
    children=np.asarray(children,int);times=np.asarray(times,float)
    n=len(times)
    if children.shape!=(n,3,2) or times.shape!=(n,7):raise ValueError("Invalid four-leaf trees")
    if np.any(times<0) or mu<=0:raise ValueError("Positive branch geometry required")
    likelihood=np.zeros((n,7,15,4))
    for leaf in range(4):likelihood[:,leaf]=np.eye(4)[PATTERNS[:,leaf]]
    ids=np.arange(n)
    for j in range(3):
        node=4+j
        factors=[]
        for side in range(2):
            child=children[:,j,side]
            if np.any(child>=node):raise ValueError("Children must precede parents")
            length=times[:,node]-times[ids,child]
            if np.any(length<0):raise ValueError("Negative branch length")
            decay=np.exp(-4*mu*length/3)[:,None,None]
            v=likelihood[ids,child]
            factors.append(decay*v+(1-decay)*v.sum(2,keepdims=True)/4)
        likelihood[:,node]=factors[0]*factors[1]
    result=likelihood[:,6].sum(2)/4*MULTIPLICITY
    return np.maximum(result,1e-300)


def marginal_scores(counts,probabilities):
    c=np.asarray(counts)
    unique,inverse,multiplicity=np.unique(c,axis=0,return_inverse=True,return_counts=True)
    constants=gammaln(unique.sum(1)+1)-gammaln(unique+1).sum(1)
    scores,_,_=contract(unique,multiplicity,np.log(probabilities),
                         np.full(len(probabilities),-np.log(len(probabilities))),constants,False)
    return scores[inverse]
