"""Recompute the original seven-tip evidence and search with recorded starts."""
from pathlib import Path
import argparse
import json
import numpy as np
from threadpoolctl import threadpool_limits
from radiation_phylo.backbone import RegionalEvidence
from radiation_phylo.coherent_history import canonical
from radiation_phylo.regional_backbone import QuartetEvidence,distance_starts
from radiation_phylo.adaptive_regional import search
from radiation_phylo.partitioned_contact import PartitionedCountData
from radiation_phylo.study_history import source_distances
from radiation_phylo.software_io import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    record=json.loads((root/'benchmarks/frozen_seven_tip.json').read_text())
    with np.load(root/'examples/frozen_seven_tip.npz',allow_pickle=False) as z:dna=z['dna']
    with np.load(root/'benchmarks/frozen_seven_tip_evidence.npz',allow_pickle=False) as z:
        quartets=z['quartets'];wanted=z['log_evidence']
    with threadpool_limits(1):
        fresh=RegionalEvidence(list(dna),Path(a.out)/'quartets',outgroup=6).fetch(quartets,print)
        error=float(np.max(abs((fresh-fresh.max(1,keepdims=True))-(wanted-wanted.max(1,keepdims=True)))))
        if error>1e-7:raise AssertionError(f'Frozen evidence differs by {error}')
        data=PartitionedCountData.from_partitions([(r,)for r in dna],rate_groups=[(0,)]*len(dna))
        starts=[canonical(record['pair_start']),*distance_starts(source_distances(data))]
        result,_=search(QuartetEvidence(7,quartets,fresh,6),starts,rounds=32)
    gap=abs(result['score']-record['score'])
    if gap>1e-7:raise AssertionError(f'Frozen best score differs by {gap}')
    atomic_json(Path(a.out)/'regression.json',dict(case=record['case'],passed=True,
        maximum_centered_evidence_error=error,best_score_error=gap,score=result['score']))
    print('Frozen seven-tip regression passed:',error,gap)


if __name__=='__main__':main()
