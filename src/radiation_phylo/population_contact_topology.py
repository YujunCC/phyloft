"""Topology proposals retain observation identities and ignore taxonomy."""
import numpy as np
from .coherent_history import canonical,nodes,leaves,replace
from .multiscale_contact import population_chart
from .partitioned_contact import divergence_times


def prune_graft(tree,recipient_mask,donor_mask):
    lookup={sum(1<<i for i in leaves(t)):t for t in nodes(tree)}
    if recipient_mask not in lookup or donor_mask not in lookup or recipient_mask&donor_mask:raise ValueError('Disjoint existing branches required')
    recipient,donor=lookup[recipient_mask],lookup[donor_mask]
    def prune(t):
        if t==recipient:return None
        if isinstance(t,int):return t
        a,b=prune(t[0]),prune(t[1])
        return b if a is None else a if b is None else canonical((a,b))
    reduced=prune(canonical(tree))
    if reduced is None:raise ValueError('Cannot prune the complete tree')
    return replace(reduced,donor,(recipient,donor))


def warm_chart(tree,old,*,join_mask=None,join_time=None):
    divergence=divergence_times(old);oldage={old.masks[int(p)]:float(t) for p,t in zip(old.parents,old.ages)}
    h={i:0. for i in leaves(tree)};ages=[]
    for node in nodes(tree):
        if isinstance(node,int):continue
        a,b=node;mask=sum(1<<i for i in leaves(node))
        estimate=oldage.get(mask,float(divergence[np.ix_(leaves(a),leaves(b))].mean()))
        if join_mask==mask and join_time is not None:estimate=join_time
        h[node]=max(estimate,h[a],h[b]);ages.append(h[node])
    return population_chart(tree,ages)


def marker_adjusted_distances(data,rates):
    """Nuisance-corrected source distance proposals, one matrix per inheritance source."""
    matrices=[];n=data.observations
    for j,ids in enumerate(data.rate_ids):
        L=data.partition_lengths[j];D=data.partition_differences[j];exposure=L@np.asarray(rates)[list(ids)]
        value=D.sum(1)/np.maximum(2*exposure,1e-12)
        observed=exposure>0;default=float(np.median(value[observed])) if observed.any() else 1.
        value=np.where(observed,value,default);matrix=np.zeros((n,n));matrix[data.pairs[:,0],data.pairs[:,1]]=value;matrix+=matrix.T
        # Subtracting the within-population expectation is only a proposal;
        # the final likelihood retains the full coalescent-time distribution.
        matrix=np.maximum(matrix-1/data.scales[ids[0]],0.);np.fill_diagonal(matrix,0.);matrices.append(matrix)
    return matrices
