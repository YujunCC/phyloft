"""Positive observation sparsification with online likelihood error bounds."""
import numpy as np
import math
from scipy.sparse import csr_matrix,vstack,issparse


class CacheAccuracyError(ArithmeticError):
    pass


def build_cache(values,log_probabilities,threshold=1e-20,batch=32):
    """Scale each regional likelihood to max=1, discarding entries <= epsilon.

    For nonnegative quadrature weights w, the omitted probability is at most
    epsilon*sum(w). This bound is checked for every fitted rate vector.
    """
    if not 0<=threshold<1:raise ValueError('Observation threshold must be in [0,1)')
    offsets=np.empty(len(values));chunks=[]
    dense=np.empty((len(values),len(log_probabilities))) if threshold==0 else None
    for lo in range(0,len(values),batch):
        hi=min(lo+batch,len(values));scores=values[lo:hi]@log_probabilities.T
        shifts=scores.max(1);offsets[lo:hi]=shifts
        a=np.exp(scores-shifts[:,None])
        if dense is None:
            # Short, weakly informative regions can have a dense observation
            # matrix. Choose exact dense storage before creating a large CSR.
            if not chunks and np.mean(a>threshold)>.6:
                dense=np.empty((len(values),len(log_probabilities)))
                dense[lo:hi]=a
            else:
                a[a<=threshold]=0.;chunks.append(csr_matrix(a))
        else:dense[lo:hi]=a
    matrix=vstack(chunks,format='csr') if dense is None else dense
    return matrix,offsets


def storage(matrix):
    if issparse(matrix):
        used=matrix.data.nbytes+matrix.indices.nbytes+matrix.indptr.nbytes;nonzero=matrix.nnz
    else:used=matrix.nbytes;nonzero=int(np.count_nonzero(matrix))
    return dict(bytes=int(used),dense_equivalent_bytes=math.prod(matrix.shape)*8,
                nonzero=int(nonzero),entries=math.prod(matrix.shape),sparse=bool(issparse(matrix)))


def error_bounds(probability,weight_mass,threshold,weight_derivatives=None,predicted_scores=None):
    p=np.asarray(probability)
    if np.any(p<=0):raise CacheAccuracyError('Pruned observations have no support')
    omitted=threshold*weight_mass
    log_bound=np.log1p(omitted/p)
    if weight_derivatives is None:return log_bound,None
    total_variation=np.abs(weight_derivatives).sum(1)
    score_bound=threshold*total_variation[None,:]/p[:,None]
    score_bound+=np.abs(predicted_scores)*(omitted/p)[:,None]
    return log_bound,score_bound
