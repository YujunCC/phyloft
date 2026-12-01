"""Keep voucher identity distinct from coarse geographic sampling dependence."""
import re
import numpy as np


def voucher_identities(metadata):
    """Join repeated numbered voucher identifiers; no names or localities used.

    Unnumbered 's.n.' records and missing vouchers retain their observation ID.
    A locality shared by two plants says nothing about their breeding unit.
    """
    parent=list(range(len(metadata)));seen={}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,row in enumerate(metadata):
        for raw in row.get('voucher','').split(';'):
            key=re.sub(r'[\s:]','',raw.upper())
            if not re.search(r'\d',key) or not re.search(r'[A-Z]',key):continue
            if key in seen:
                a,b=find(i),find(seen[key]);parent[max(a,b)]=min(a,b)
            else:seen[key]=i
    return np.array(['V'+str(find(i)) for i in range(len(metadata))])


def provenance_audit(metadata, old_blocks):
    identities=voucher_identities(metadata);old=np.asarray(old_blocks).astype(str)
    coarse=[]
    for block in sorted(set(old)):
        ix=np.flatnonzero(old==block);unique=sorted(set(identities[ix]))
        if len(unique)>1:
            coarse.append(dict(sampling_block=block,materials=ix.tolist(),voucher_units=unique))
    return dict(identities=identities.tolist(),sampling_blocks=old.tolist(),
        voucher_count=len(set(identities)),sampling_block_count=len(set(old)),
        multi_voucher_sampling_blocks=coarse,
        interpretation='Voucher identity controls duplicate records; coarse locality blocks control outer holdout only. Unknown breeding populations remain unknown.')
