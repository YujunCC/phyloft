"""Every contiguous single contact window, with either or both directions."""
import numpy as np
from .resolution_fit import reconfigure,fit,project_rates


def window_baselines(shared,full_fit,cached=None,maxiter=80):
    candidates=[];widths=np.diff(shared.spec['breaks'])
    for lo in range(3):
        for hi in range(lo+1,4):
            for direction in ('both',0,1):
                mask=np.zeros((2,3),bool)
                if direction=='both':
                    mask[:,lo:hi]=True;groups=np.array([[0]*3,[1]*3])
                else:
                    mask[direction,lo:hi]=True;groups=np.zeros((2,3),int)
                l=reconfigure(shared,groups,mask)
                rates=np.maximum(np.asarray(full_fit['eta'])/widths,.1)
                start=np.array([np.log(rates[(groups==j)&mask]).mean() for j in range(l.dimension)])
                label=f'window_{lo}_{hi}_{direction}'
                def run(retry=None):return fit(l,[start] if retry is None else [retry],maxiter)
                f=cached(label,run) if cached else run()
                f.update(label=label,family='baseline');candidates.append(f)
    return candidates
