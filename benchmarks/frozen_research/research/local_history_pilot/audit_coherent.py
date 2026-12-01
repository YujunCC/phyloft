"""Predeclared higher-order cubature check, without refitting a model grid."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from coherent import CoherentLibrary, prepare_bank, infer_fields
from study import dump
from radiation_phylo.migration_field import partial_patterns as pp

OUT = ROOT/'results/coherent_history_2026-10-31'


def one(folder):
    threadpool_limits(1)
    folder = Path(folder)
    dest = OUT/'integration_audit'/folder.name
    if (dest/'result.json').exists():
        return json.loads((dest/'result.json').read_text())
    start = time.perf_counter()
    _, qs, restrictions, charts = prepare_bank(cache=OUT/'cache')
    with np.load(folder/'input.npz', allow_pickle=False) as z:
        counts = np.stack([pp.pattern_counts(z['chars'][:, q]) for q in qs])
    lib = CoherentLibrary(order=5, cache=OUT/'library')
    fields, meta = lib.fields(counts)
    scores = infer_fields(fields, restrictions, charts)
    base = json.loads((folder/'result.json').read_text())
    methods = {}
    for m, values in scores.items():
        ties = np.flatnonzero(np.isclose(values, values.max(), atol=1e-7, rtol=0))
        with np.load(folder/'candidate_scores.npz', allow_pickle=False) as z:
            old = z[m]
        old_ties = np.flatnonzero(np.isclose(old, old.max(), atol=1e-7, rtol=0))
        methods[m] = dict(same_best_set=bool(np.array_equal(ties, old_ties)),
                          old_ties=old_ties, refined_ties=ties,
                          largest_centered_score_change=float(np.max(np.abs((values-values.max())-(old-old.max())))))
    result = dict(folder=folder.name, scenario=base['scenario'], replicate=base['replicate'],
                  methods=methods, metadata=meta, seconds=time.perf_counter()-start)
    dump(dest/'result.json', result)
    np.savez_compressed(dest/'scores.npz', **scores)
    print(folder.name, {m: r['same_best_set'] for m, r in methods.items()}, flush=True)
    return result


def main():
    folders = [f for f in sorted((OUT/'validation').glob('*.[0-9][0-9][0-9]'))
               if int(f.name.split('.')[-1]) < 4]
    dump(OUT/'integration_audit/protocol.json', dict(selection='First four independent validation panels per scenario, 12 total',
        change='Only deterministic coalescent cubature order3 -> order5; identical geometry, rate and age priors',
        primary='Whether the selected tree set changes'))
    CoherentLibrary(order=5, cache=OUT/'library')
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(one, f) for f in folders]
        rows = [j.result() for j in as_completed(jobs)]
    dump(OUT/'integration_audit/summary.json', dict(cases=rows, changes={
        m: sum(not r['methods'][m]['same_best_set'] for r in rows) for m in rows[0]['methods']}))


if __name__ == '__main__':
    main()
