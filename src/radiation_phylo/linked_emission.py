"""Stationary nucleotide emission with composition-aware pattern compression."""
import numpy as np
from numba import njit


def compress_composition(dna, frequencies):
    """Canonicalize only state permutations that leave stationary pi unchanged."""
    a=np.asarray(dna,np.uint8)
    raw,inverse=np.unique(a.transpose(0,2,1).reshape(-1,a.shape[1]),axis=0,return_inverse=True)
    classes=[np.flatnonzero(np.asarray(frequencies)==p).tolist() for p in frequencies]
    canon=[]
    for row in raw:
        mapping={};used={}
        transformed=[]
        for v in row:
            if v==4:
                transformed.append(4);continue
            v=int(v);members=classes[v];key=tuple(members)
            if v not in mapping:
                cursor=used.get(key,0);mapping[v]=members[cursor];used[key]=cursor+1
            transformed.append(mapping[v])
        canon.append(tuple(transformed))
    patterns,remap=np.unique(np.array(canon,np.uint8),axis=0,return_inverse=True)
    ids=remap[inverse].reshape(len(a),a.shape[-1]);n=len(patterns)
    counts=np.bincount((ids+n*np.arange(len(a))[:,None]).ravel(),minlength=len(a)*n).reshape(len(a),n)
    return patterns,counts


@njit(cache=True)
def pruning_f81(children,times,patterns,mu,pi):
    n=patterns.shape[1];output=np.empty((len(children),len(patterns)));v=np.empty((2*n-1,4))
    diversity=1.-np.sum(pi*pi)
    for s in range(len(children)):
        decay=np.empty((n-1,2))
        for j in range(n-1):
            for side in range(2):
                decay[j,side]=np.exp(-mu*(times[s,n+j]-times[s,children[s,j,side]])/diversity)
        for p in range(len(patterns)):
            for leaf in range(n):
                for state in range(4):v[leaf,state]=1. if patterns[p,leaf]==4 or patterns[p,leaf]==state else 0.
            for j in range(n-1):
                a,b=children[s,j];sa=0.;sb=0.;da,db=decay[j]
                for state in range(4):
                    sa+=v[a,state]*pi[state];sb+=v[b,state]*pi[state]
                for state in range(4):
                    v[n+j,state]=(da*v[a,state]+(1-da)*sa)*(db*v[b,state]+(1-db)*sb)
            value=0.
            for state in range(4):value+=v[2*n-2,state]*pi[state]
            output[s,p]=max(value,1e-300)
    return output
