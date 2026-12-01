"""Ablation: previous linked-quartet integrator on the new seven-tip panels."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import StringIO
import argparse
import json
import sys
import time
import numpy as np
from Bio import Phylo
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from quadrature import QuadratureLibrary
from model import Config
from coherent import prepare_bank, score_candidates
from study import dump
from radiation_phylo.migration_field import partial_patterns as pp
from radiation_phylo.robust_backbone import gene_tree_masks


def one(folder, cache):
    threadpool_limits(1)
    folder = Path(folder)
    if (folder/'legacy_local.json').exists():
        return json.loads((folder/'legacy_local.json').read_text())
    start = time.perf_counter()
    with np.load(folder/'input.npz', allow_pickle=False) as z:
        chars = z['chars']
    bank, qs, restrictions, _ = prepare_bank(cache=folder.parents[1]/'cache')
    lib = QuadratureLibrary(Config(), order=3, cache=cache)
    local = []
    homogeneous = []
    for q in qs:
        counts = pp.pattern_counts(chars[:, q])
        a, _, _ = lib.emissions(counts, np.arange(len(chars)))
        b, _, _ = lib.emissions(counts, np.arange(len(chars)), True)
        local.append(logsumexp(np.concatenate([a, b]).sum(1), axis=0)-np.log(len(a)*2))
        homogeneous.append(logsumexp(a.sum(1), axis=0)-np.log(len(a)))
    choose = np.arange(len(qs))[None, :]
    values = dict(previous_linked_rates=np.array(local)[choose, restrictions].sum(1),
                  previous_linked_homogeneous=np.array(homogeneous)[choose, restrictions].sum(1))
    labels = [f'P{i}' for i in range(7)]
    base = json.loads((folder/'result.json').read_text())
    masks = gene_tree_masks(Phylo.read(StringIO(base['truth_tree']), 'newick'), labels)
    truth = int(np.flatnonzero(((masks[None] & (1 << bank.topologies)) > 0).all(1))[0])
    result = dict(scenario=base['scenario'], replicate=base['replicate'],
                  scores={m: score_candidates(v, truth, bank, labels) for m, v in values.items()},
                  seconds=time.perf_counter()-start)
    dump(folder/'legacy_local.json', result)
    print(folder.name, {m: round(s['branch_accuracy'], 3) for m, s in result['scores'].items()},
          'seconds', round(result['seconds'], 1), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results/coherent_history_2026-10-31')
    p.add_argument('--phase', default='validation')
    p.add_argument('--limit', type=int, default=40)
    p.add_argument('--workers', type=int, default=3)
    a = p.parse_args()
    out = ROOT/a.out
    cache = out/'legacy_library'
    QuadratureLibrary(Config(), order=3, cache=cache)
    folders = [f for f in sorted((out/a.phase).glob('*.[0-9][0-9][0-9]')) if int(f.name.split('.')[-1]) < a.limit]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = [pool.submit(one, f, cache) for f in folders]
        rows = [job.result() for job in as_completed(jobs)]
    dump(out/a.phase/'legacy_summary.json', dict(cases=rows))


if __name__ == '__main__':
    main()
