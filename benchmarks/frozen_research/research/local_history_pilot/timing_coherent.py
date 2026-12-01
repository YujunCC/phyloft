"""Paired single-thread replay on six fixed identical saved panels."""
from pathlib import Path
import json
import sys
import time
import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from coherent import CoherentLibrary, prepare_bank, infer_fields
from quadrature import QuadratureLibrary
from model import Config
from study import dump
from radiation_phylo.migration_field import partial_patterns as pp

OUT = ROOT/'results/coherent_history_2026-10-31'


def main():
    threadpool_limits(1)
    bank, qs, restrictions, charts = prepare_bank(cache=OUT/'cache')
    recent = CoherentLibrary(cache=OUT/'library')
    previous = QuadratureLibrary(Config(), order=3, cache=OUT/'legacy_library')
    rows = []
    folders = [OUT/'validation'/f'{n}.{r:03d}' for n in ('moderate', 'rapid', 'variable') for r in range(2)]
    for rep, folder in enumerate(folders):
        with np.load(folder/'input.npz', allow_pickle=False) as z:
            counts = np.stack([pp.pattern_counts(z['chars'][:, q]) for q in qs])

        def new():
            began = time.perf_counter()
            fields, meta = recent.fields(counts)
            score = infer_fields(fields, restrictions, charts)['independent_local']
            return time.perf_counter()-began, score, meta

        def old():
            began = time.perf_counter()
            local = []
            for c in counts:
                e, _, _ = previous.emissions(c, np.arange(len(c)))
                local.append(logsumexp(e.sum(1), axis=0)-np.log(len(e)))
            score = np.array(local)[np.arange(len(qs))[None, :], restrictions].sum(1)
            return time.perf_counter()-began, score

        if rep % 2:
            ot, os = old()
            nt, ns, meta = new()
        else:
            nt, ns, meta = new()
            ot, os = old()
        with np.load(folder/'candidate_scores.npz', allow_pickle=False) as z:
            if not np.allclose(ns, z['independent_local'], atol=1e-8, rtol=0):
                raise ArithmeticError('New replay changed the saved score')
        record = dict(folder=folder.name, old_homogeneous_seconds=ot,
            new_seconds_including_all_coupled_ablation_scores=nt, speed_ratio=ot/nt,
            new_unique_vectors=meta['unique_count_vectors'])
        rows.append(record)
        print(record, flush=True)
    dump(OUT/'timing.json', dict(cases=rows, median_ratio=float(np.median([r['speed_ratio'] for r in rows])),
        scope='Cached-support, one-thread inference replay; old homogeneous model versus new homogeneous field on same DNA; geometry grids and calibration differ',
        excluded='Simulation, I/O, external methods and soft-profile fitting; grid-support setup occurs once before timing',
        source='First two validation panels per scenario; alternating method order'))


if __name__ == '__main__':
    main()
