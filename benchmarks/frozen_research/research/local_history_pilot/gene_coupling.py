"""Couple uncertain overlapping relationships within each DNA region first.

An exponential-family distribution over all compatible unrooted gene trees
projects local sequence profile likelihoods onto a coherent region. A second
stage retains MSC uncertainty. This tests a missing dependency of independent
quartet aggregation using exactly the same underlying local DNA profiles.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import argparse
import json
import sys
import time
import numpy as np
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits
from Bio import Phylo
from io import StringIO

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from coherent import prepare_bank, score_candidates
from study import dump
from radiation_phylo.migration_field import partial_patterns as pp
from radiation_phylo.migration_field.source_quartet import fit_source_relationship
from radiation_phylo.robust_backbone import gene_tree_masks

BRANCH_GRID = np.array([0., .05, .15, .6, 2.4])


def locus_profiles(counts):
    """One deterministic fit per distinct sufficient statistic, all three splits."""
    shape = counts.shape
    unique, inv = np.unique(counts.reshape(-1, 52), axis=0, return_inverse=True)
    fits = [fit_source_relationship(c) for c in unique]
    ll = np.array([[r['log_likelihood'] for r in f['candidates']] for f in fits])
    return ll[inv].reshape(*shape[:2], 3).transpose(1, 0, 2), dict(
        unique_profiles=len(unique), nonconverged=sum(not r['converged'] for f in fits for r in f['candidates']))


def soft_msc_evidence(soft):
    other = np.exp(-BRANCH_GRID)/3
    own = 1-2*other
    return np.stack([logsumexp(np.log(own[:, None, None]*soft[None, :, :, t]+
                    other[:, None, None]*(1-soft[None, :, :, t])).sum(1), axis=0)
                    -np.log(len(BRANCH_GRID)) for t in range(3)], axis=-1)


def couple_regions(ll, restrictions, strength=.1):
    """Exact normalized Gibbs distribution over compatible regional trees.

    Strength is fixed during exploration and frozen before fresh confirmation.
    No species relationship or classification is used at this observation step.
    """
    nt, nq = restrictions.shape
    indicator = np.eye(3)[restrictions].reshape(nt, -1)
    centered = ll-ll.max(2, keepdims=True)
    score = centered.reshape(len(ll), -1)@indicator.T*strength
    mass = softmax(score, axis=1)
    marginals = (mass@indicator).reshape(len(ll), nq, 3)
    return marginals, mass


def infer(ll, restrictions, strengths=(.1, .25, .5, 1.)):
    choose = np.arange(restrictions.shape[1])[None, :]
    baseline = soft_msc_evidence(softmax(ll, axis=2))
    values = {'profile_soft_MSC': baseline[choose, restrictions].sum(1)}
    for strength in strengths:
        marginals, _ = couple_regions(ll, restrictions, strength)
        evidence = soft_msc_evidence(marginals)
        values[f'coupled_gene_{strength:g}'] = evidence[choose, restrictions].sum(1)
    return values


def one(folder, strengths):
    threadpool_limits(1)
    folder = Path(folder)
    target = folder/'gene_coupling'
    target.mkdir(exist_ok=True)
    start = time.perf_counter()
    base = json.loads((folder/'result.json').read_text())
    bank, qlist, restrictions, _ = prepare_bank(cache=folder.parents[1]/'cache')
    profile_path = target/'profiles.npz'
    if profile_path.exists():
        with np.load(profile_path, allow_pickle=False) as z:
            ll = z['ll']
        meta = json.loads((target/'profile_metadata.json').read_text())
    else:
        with np.load(folder/'input.npz', allow_pickle=False) as z:
            chars = z['chars']
        counts = np.stack([pp.pattern_counts(chars[:, q]) for q in qlist])
        ll, meta = locus_profiles(counts)
        np.savez_compressed(profile_path, ll=ll)
        dump(target/'profile_metadata.json', meta)
    values = infer(ll, restrictions, strengths)
    labels = [f'P{i}' for i in range(7)]
    masks = gene_tree_masks(Phylo.read(StringIO(base['truth_tree']), 'newick'), labels)
    truth = np.flatnonzero(((masks[None] & (1 << bank.topologies)) > 0).all(1))
    scores = {m: score_candidates(v, int(truth[0]), bank, labels) for m, v in values.items()}
    result = dict(scenario=base['scenario'], replicate=base['replicate'], seed=base['seed'],
                  scores=scores, seconds=time.perf_counter()-start, profile_metadata=meta,
                  role='Exploratory within-region compatibility; parameters not selected on confirmation')
    dump(target/'result.json', result)
    np.savez_compressed(target/'candidate_scores.npz', **values)
    print(folder.name, {m: round(s['branch_accuracy'], 3) for m, s in scores.items()},
          'seconds', round(result['seconds'], 1), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results/coherent_history_2026-10-31')
    p.add_argument('--phase', default='development')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--strengths', type=float, nargs='+', default=[.1, .25, .5, 1.])
    a = p.parse_args()
    folders = sorted((ROOT/a.out/a.phase).glob('*.[0-9][0-9][0-9]'))
    dump(ROOT/a.out/a.phase/'gene_coupling_protocol.json', dict(**vars(a),
        endpoint='paired branch and whole-tree recovery against identical-input soft MSC',
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest()))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = [pool.submit(one, f, tuple(a.strengths)) for f in folders]
        rows = [job.result() for job in as_completed(jobs)]
    dump(ROOT/a.out/a.phase/'gene_coupling_summary.json', dict(cases=rows, means={
        name: {m: {k: float(np.mean([r['scores'][m][k] for r in rows if r['scenario'] == name]))
                   for k in ('whole_tree', 'branch_accuracy', 'quartet_accuracy')}
               for m in rows[0]['scores']} for name in sorted({r['scenario'] for r in rows})}))


if __name__ == '__main__':
    main()
