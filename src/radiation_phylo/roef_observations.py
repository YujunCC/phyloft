"""Local call masking for heterogeneous aligned sources.

A gap affects the call and its neighborhood in that material. It does not
erase trustworthy calls at the same coordinates in every other material.
The entire chloroplast remains one inherited source after marker assembly.
"""
import numpy as np


def local_call_mask(letters,*,gap_radius=1):
    a=np.asarray(letters)
    if a.ndim!=2 or gap_radius<0 or int(gap_radius)!=gap_radius:
        raise ValueError('Aligned character matrix and nonnegative radius required')
    valid=np.isin(a,list('ACGT'))
    gap=a=='-';near=gap.copy()
    for k in range(1,gap_radius+1):
        near[:,k:]|=gap[:,:-k];near[:,:-k]|=gap[:,k:]
    return valid&~near


def locally_masked_source(raw_markers,indices):
    parts=[];audit=[]
    for marker,letters,start in raw_markers:
        a=letters[indices];valid=local_call_mask(a);dna=np.full(a.shape,4,np.uint8)
        for b,letter in enumerate('ACGT'):dna[(a==letter)&valid]=b
        parts.append(dna)
        audit.append(dict(marker=marker,columns=a.shape[1],observed_before=int(np.isin(a,list('ACGT')).sum()),
                          observed_after=int(valid.sum()),gap_radius=1))
    return np.concatenate(parts,axis=1),audit
