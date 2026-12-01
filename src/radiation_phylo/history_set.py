"""Simultaneous paired predictive comparisons for training-fitted candidates.

Block multiplier bootstrap estimates a common critical value over all pairwise
contrasts. It is an asymptotic predictive diagnostic, not a finite-sample or
causal history confidence guarantee. Candidate generation must be independent
of the held-out blocks supplied here.
"""
import numpy as np


def predictive_history_set(scores, groups=None, *, seed=150501, replicates=3000, alpha=.05):
    scores=np.asarray(scores,float)
    if scores.ndim!=2 or not np.isfinite(scores).all() or scores.shape[1]<1:
        raise ValueError('Finite heldout region x candidate scores required')
    if groups is None:groups=np.arange(len(scores))
    groups=np.asarray(groups)
    if groups.shape!=(len(scores),):raise ValueError('One block label per region required')
    unique=np.unique(groups)
    if len(unique)<4:raise ValueError('At least four independent heldout blocks required')
    if not 0<alpha<1 or replicates<200:raise ValueError('Invalid bootstrap settings')
    block=np.array([scores[groups==g].mean(axis=0) for g in unique])
    mean=block.mean(axis=0); k=scores.shape[1]; b=len(unique)
    # Compute differences BEFORE centering. Subtracting two large variances
    # loses the variance of nearly identical predictions by cancellation.
    # Common DNA log densities can dwarf the scientifically useful contrast.
    se=np.zeros((k,k));differences=np.zeros((k,k))
    rng=np.random.default_rng(seed)
    multiplier=rng.normal(size=(replicates,b))
    maximum=np.zeros(replicates)
    for i in range(k):
        for j in range(i):
            contrast=block[:,i]-block[:,j];delta=float(contrast.mean())
            centered=contrast-delta
            error=float(np.linalg.norm(centered)/np.sqrt(b*(b-1)))
            se[i,j]=se[j,i]=error;differences[i,j]=delta;differences[j,i]=-delta
            if error>0.:
                bootstrap=multiplier@centered/np.sqrt(b*(b-1))
                maximum=np.maximum(maximum,np.abs(bootstrap)/error)
    critical=float(np.quantile(maximum,1-alpha))
    lower=differences-critical*se
    retained=np.flatnonzero(~np.any(lower>1e-12,axis=0))
    return dict(retained=retained.tolist(),excluded=[i for i in range(k) if i not in retained],
        mean_scores=mean.tolist(),critical_value=critical,blocks=b,candidates=k,
        pairwise_lower=lower.tolist(),alpha=alpha,replicates=replicates,seed=seed,
        interpretation='Simultaneous approximate predictive comparisons among fixed training-fitted candidates. Does not cover unsearched histories, prove causal direction or provide species confidence.')


def summarize_population_contacts(candidates, retained):
    """Common population backbone and contact resolution in a candidate set.

    A source envelope is the union of alternative donor endpoints, accompanied
    by their original masks. It records the resolution of the searched fits;
    it is not silently converted into an event on the envelope's ancestor.
    """
    from .coherent_history import clades
    from .multiscale_contact import restore_history
    retained=list(map(int,retained))
    if not retained or any(i<0 or i>=len(candidates)for i in retained):
        raise ValueError('A nonempty set of valid candidate indices is required')
    records=[candidates[i]for i in retained]
    charts=[restore_history(r['history'])[0]for r in records]
    common=set.intersection(*(clades(c.tree)for c in charts))
    events=[r['event']for r in records]
    def mask(event,role):
        if role+'_mask'in event:return int(event[role+'_mask'])
        return 1<<int(event[role])
    result=dict(retained=retained,common_backbone_clades=[sorted(c)for c in sorted(common,key=lambda c:(len(c),sorted(c)))],
        contact_presence='supported'if all(e is not None for e in events)else
                         'tree_retained'if all(e is None for e in events)else'unresolved',
        contact=None)
    if result['contact_presence']!='supported':return result
    recipients=sorted(set(mask(e,'recipient')for e in events))
    donors=sorted(set(mask(e,'donor')for e in events))
    def members(m):return [i for i in range(len(charts[0].ages)+1)if m&(1<<i)]
    recipient_union=0;donor_union=0
    for m in recipients:recipient_union|=m
    for m in donors:donor_union|=m
    result['contact']=dict(recipient_exact=len(recipients)==1,donor_exact=len(donors)==1,
        recipient_alternatives=[members(m)for m in recipients],donor_alternatives=[members(m)for m in donors],
        recipient_envelope=members(recipient_union),donor_envelope=members(donor_union),
        fitted_time_range=[float(min(e['time']for e in events)),float(max(e['time']for e in events))],
        endpoint_pairs=[dict(candidate=i,recipient=members(mask(e,'recipient')),donor=members(mask(e,'donor')))
                        for i,e in zip(retained,events)])
    return result
