"""Audit new internal quartet integration with unchanged geometry and priors."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time
import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from coherent import prepare_bank
from complete_quartets import InternalLibrary, rooted_restrictions
from study import dump
from radiation_phylo.migration_field import partial_patterns as pp

OUT = ROOT/'results/coherent_history_2026-10-31'


def one(folder):
    threadpool_limits(1)
    folder = Path(folder)
    dest = OUT/'complete_integration_audit'/folder.name
    if (dest/'result.json').exists():
        return json.loads((dest/'result.json').read_text())
    began = time.perf_counter()
    bank, _, _, _ = prepare_bank(cache=OUT/'cache')
    internal, _ = rooted_restrictions(bank)
    with np.load(folder/'input.npz', allow_pickle=False) as z:
        counts = np.stack([pp.pattern_counts(z['chars'][:, q]) for q in bank.quartets[internal]])
    library = InternalLibrary(order=5)
    evidence = np.array([library.evidence(c) for c in counts])
    extra = (logsumexp(evidence, axis=1)-np.log(5))[np.arange(len(internal))[None], bank.topologies[:, internal]].sum(1)
    with np.load(folder/'complete_quartets/candidate_scores.npz', allow_pickle=False) as z:
        old = z['all_quartets_root_averaged']
        values = z['anchored_only']+extra
    ties = np.flatnonzero(np.isclose(values, values.max(), atol=1e-7, rtol=0))
    old_ties = np.flatnonzero(np.isclose(old, old.max(), atol=1e-7, rtol=0))
    result = dict(folder=folder.name, same_best_set=bool(np.array_equal(ties, old_ties)),
        old_ties=old_ties, refined_ties=ties, seconds=time.perf_counter()-began,
        maximum_centered_score_change=float(np.max(np.abs((values-values.max())-(old-old.max())))))
    dump(dest/'result.json', result)
    print(result, flush=True)
    return result


def main():
    folders = [OUT/'complete_confirmation'/f'{n}.{r:03d}' for n in ('moderate', 'rapid', 'variable') for r in range(4)]
    dump(OUT/'complete_integration_audit/protocol.json', dict(selection='First four fresh confirmation panels per condition; 12 total',
        change='Only additional internal quartet cubature order3 -> order5; no new parameter grid or priors'))
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(one, f) for f in folders]
        rows = [j.result() for j in as_completed(jobs)]
    dump(OUT/'complete_integration_audit/summary.json', dict(cases=rows, changed=sum(not r['same_best_set'] for r in rows)))


if __name__ == '__main__':
    main()
