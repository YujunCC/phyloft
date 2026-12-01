"""Explicitly share ancestral nodes and ages across linked local MSC fields.

The observation likelihood integrates a genealogy per locus. A candidate
rooted species tree induces every local pair/triple divergence time. Positive
age-grid integration and exhaustive topology enumeration make this a small
auditable experiment; it is a composite likelihood, not a full MSC likelihood.
"""
from pathlib import Path
from itertools import combinations, product
from io import StringIO
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
import sys
import time

import msprime
import numpy as np
from Bio import Phylo
from numba import njit
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from quadrature import support
from model import PERMUTATIONS
from study import dump
from radiation_phylo.migration_field import partial_patterns as pp
from radiation_phylo.migration_field.fourier_quartet import probabilities
from radiation_phylo.robust_backbone import tree_bank, gene_tree_masks, tree_newick

AGES = (.02, .10, .22, .40, .64, .90)
ROOT_AGES = (.8, 2., 5.)
MUTATION_FACTORS = (.65, 1., 1.55)


def rooted_chart(edges, n=7, outgroup=6):
    """Postorder descendant masks and parents, rooted on the outgroup edge."""
    adj = {}
    for a, b in edges:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    masks, parents = [], []

    def visit(node, parent):
        if node >= 0:
            return 1 << node, None
        children = [visit(v, node) for v in adj[node] if v != parent]
        mask = sum(m for m, _ in children)
        index = len(masks)
        masks.append(mask)
        parents.append(-1)
        for _, i in children:
            if i is not None:
                parents[i] = index
        return mask, index

    visit(adj[outgroup][0], outgroup)
    if len(masks) != n-2 or masks[-1] != ((1 << n)-1) ^ (1 << outgroup):
        raise ArithmeticError('Invalid rooted species chart')
    return np.array(masks, np.int32), np.array(parents, np.int32)


def age_assignments(parents, ages=AGES):
    """Positive product quadrature conditioned on ancestral age ordering."""
    ages = np.asarray(ages, float)
    if not np.all(np.diff(ages) > 0) or not 0 <= ages[0] < ages[-1] < 1:
        raise ValueError('Strictly increasing normalized ages in [0,1) required')
    widths = np.diff(np.r_[0., (ages[1:]+ages[:-1])/2, 1.])
    choices = np.array(list(product(range(len(ages)), repeat=len(parents))), np.int16)
    keep = np.ones(len(choices), bool)
    for i, parent in enumerate(parents):
        if parent >= 0:
            keep &= choices[:, i] <= choices[:, parent]
    choices = choices[keep]
    logweights = np.log(widths[choices]).sum(1)
    logweights -= logsumexp(logweights)
    return choices, logweights


def prepare_bank(ages=AGES, cache=None):
    bank = tree_bank(7, ROOT/'tmp/treebanks')
    qlist = np.array([(*q, 6) for q in combinations(range(6), 3)])
    qi = {tuple(q): i for i, q in enumerate(bank.quartets)}
    restrictions = bank.topologies[:, [qi[tuple(q)] for q in qlist]]
    signature = sha256((str(tuple(ages))+rooted_chart.__doc__+age_assignments.__doc__).encode()).hexdigest()[:16]
    path = Path(cache)/f'charts_{signature}.npz' if cache else None
    if path and path.exists():
        with np.load(path, allow_pickle=False) as z:
            charts = {k: z[k] for k in z.files}
        return bank, qlist, restrictions, charts
    nodes = []
    assignments, logweights, starts = [], [], [0]
    by_shape = {}
    for edges, codes in zip(bank.edges, restrictions):
        masks, parents = rooted_chart(edges)
        lookup = {}
        for mask in range(1, 64):
            containing = [i for i, m in enumerate(masks) if int(m) & mask == mask]
            if containing:
                lookup[mask] = min(containing, key=lambda i: int(masks[i]).bit_count())
        local = []
        for q, code in zip(qlist, codes):
            a, b = ((q[0], q[1]), (q[0], q[2]), (q[1], q[2]))[code]
            local.append([lookup[(1 << int(a)) | (1 << int(b))],
                          lookup[sum(1 << int(v) for v in q[:3])]])
        nodes.append(local)
        key = tuple(parents)
        if key not in by_shape:
            by_shape[key] = age_assignments(parents, ages)
        aa, ww = by_shape[key]
        assignments.append(aa)
        logweights.append(ww)
        starts.append(starts[-1]+len(aa))
    charts = dict(nodes=np.array(nodes, np.int16), assignments=np.concatenate(assignments),
                  logweights=np.concatenate(logweights), starts=np.array(starts, np.int64))
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **charts)
    return bank, qlist, restrictions, charts


def outgroup_distance(counts):
    """JC-corrected mean outgroup distance; uses supplied calibration loci only."""
    c = np.asarray(counts).sum(axis=tuple(range(np.asarray(counts).ndim-1)))
    p = pp.PATTERNS_WITH_MISSING
    values = []
    for i in range(3):
        called = (p[:, i] < 4) & (p[:, 3] < 4)
        total = c[called].sum()
        if total:
            f = c[called & (p[:, i] != p[:, 3])].sum()/total
            values.append(-.75*np.log(max(1-f/.75, 1e-5)))
    return max(float(np.mean(values)), 1e-7) if values else 1e-7


class CoherentLibrary:
    def __init__(self, ages=AGES, roots=ROOT_AGES, factors=MUTATION_FACTORS,
                 order=3, cache=None):
        self.ages = np.array(ages)
        self.roots = np.array(roots)
        self.factors = np.array(factors)
        self.order = order
        self.supports = {}
        signature = sha256((str((ages, roots, order))+
                           Path(__file__).with_name('quadrature.py').read_text()).encode()).hexdigest()[:20]
        self.signature = signature
        for r, root in enumerate(roots):
            for i, a in enumerate(ages):
                for j in range(i, len(ages)):
                    h = (root*a, root*(ages[j]-a), root*(1-ages[j]))
                    path = Path(cache)/signature/f'{r}_{i}_{j}.npz' if cache else None
                    if path and path.exists():
                        with np.load(path, allow_pickle=False) as z:
                            c, t, w = z['children'], z['times'], z['weights']
                    else:
                        c, t, w = support(*h, order=order)
                        if path:
                            path.parent.mkdir(parents=True, exist_ok=True)
                            np.savez_compressed(path, children=c, times=t, weights=w)
                    self.supports[r, i, j] = (c, t, w)

    def fields(self, counts, calibration_ids=None, subsets=None, calibration_distance=None):
        """Return (root*mu, local quartet, pair age, triple age, topology) fields."""
        counts = np.asarray(counts, float)
        if counts.ndim != 3 or counts.shape[-1] != 52:
            raise ValueError('Expected quartet x locus x 52 partial counts')
        cal = np.arange(counts.shape[1]) if calibration_ids is None else np.array(calibration_ids)
        selections = [np.arange(counts.shape[1])] if subsets is None else [np.array(s, int) for s in subsets]
        distance = outgroup_distance(counts[:, cal]) if calibration_distance is None else float(calibration_distance)
        if not np.isfinite(distance) or distance<=0:
            raise ValueError('Positive finite outgroup calibration distance required')
        permuted = np.stack([pp.permute_counts(counts.reshape(-1, 52), p).reshape(counts.shape)
                             for p in PERMUTATIONS])
        unique, inverse = np.unique(permuted.reshape(-1, 52), axis=0, return_inverse=True)
        size = len(self.ages)
        result = np.full((len(selections), len(self.roots)*len(self.factors), len(counts), size, size, 3), -np.inf)
        for (r, i, j), (children, times, weights) in self.supports.items():
            for f, factor in enumerate(self.factors):
                # Expected outgroup pair coalescence age is root+1. The same
                # mutation scale applies to every overlapping local history.
                mu = distance/(2*(self.roots[r]+1))*factor
                p = probabilities(children, times, mu)
                lp = np.log(np.maximum(p@pp.MARGINAL_MAP.T, 1e-300))
                e = logsumexp(unique@lp.T+np.log(weights)[None], axis=1)
                by_locus = e[inverse].reshape(permuted.shape[:-1])
                for s, ids in enumerate(selections):
                    result[s, r*len(self.factors)+f, :, i, j] = by_locus[:, :, ids].sum(2).T
        return result[0] if subsets is None else result, dict(outgroup_distance=distance, unique_count_vectors=len(unique),
                            library=self.signature, cubature_order=self.order)


@njit(cache=True)
def coupled_scores(fields, restrictions, nodes, assignments, logweights, starts, temperature):
    nh, nq, k = fields.shape[:3]
    nt = len(restrictions)
    integrated = np.empty((nh, nt))
    profile = np.empty((nh, nt))
    for t in range(nt):
        for h in range(nh):
            potential = np.zeros((5, 5, k, k))
            active = np.zeros((5, 5), np.uint8)
            for q in range(nq):
                a, b = nodes[t, q]
                active[a, b] = 1
                for i in range(k):
                    for j in range(i, k):
                        potential[a, b, i, j] += fields[h, q, i, j, restrictions[t, q]]
            running = -np.inf
            best = -np.inf
            for z in range(starts[t], starts[t+1]):
                energy = 0.
                for a in range(5):
                    for b in range(a+1, 5):
                        if active[a, b]:
                            energy += potential[a, b, assignments[z, a], assignments[z, b]]
                best = max(best, energy)
                value = energy*temperature+logweights[z]
                if running == -np.inf:
                    running = value
                else:
                    high = max(running, value)
                    running = high+np.log(np.exp(running-high)+np.exp(value-high))
            integrated[h, t] = running
            profile[h, t] = best
    return integrated, profile


def infer_fields(fields, restrictions, charts, temperature=.05):
    size = fields.shape[2]
    # Positive local product-grid prior, conditional on pair<=triple.
    ages = np.array(AGES) if size == len(AGES) else None
    # Pass explicit age-grid weights through charts, so finer grids are possible.
    if 'local_logweights' in charts:
        local_prior = charts['local_logweights']
    else:
        if ages is None:
            raise ValueError('Explicit local weights required for nondefault grid')
        widths = np.diff(np.r_[0., (ages[1:]+ages[:-1])/2, 1.])
        local_prior = np.log(widths[:, None]*widths[None, :])
        local_prior[np.tril_indices(size, -1)] = -np.inf
        local_prior -= logsumexp(local_prior)
    independent = logsumexp(fields+local_prior[None, None, :, :, None], axis=(0, 2, 3))-np.log(len(fields))
    choose = np.arange(fields.shape[1])[None, :]
    independent_scores = independent[choose, restrictions].sum(1)*temperature
    independent_profile = fields.max(axis=(0, 2, 3))[choose, restrictions].sum(1)
    e, p = coupled_scores(fields, restrictions, charts['nodes'], charts['assignments'],
                          charts['logweights'], charts['starts'], temperature)
    return dict(independent_local=independent_scores,
                independent_local_profile=independent_profile,
                coherent_age_integrated=logsumexp(e, axis=0)-np.log(len(e)),
                coherent_age_profile=p.max(0))


def score_candidates(values, truth, bank, labels):
    ties = np.flatnonzero(np.isclose(values, values.max(), atol=1e-7, rtol=0))
    true_splits = set(bank.splits[truth])
    return dict(whole_tree=float(np.mean(ties == truth)),
                branch_accuracy=float(np.mean([len(set(bank.splits[i]) & true_splits)/4 for i in ties])),
                quartet_accuracy=float(np.mean(bank.topologies[ties] == bank.topologies[truth])),
                ties=len(ties), tree=tree_newick(bank, int(ties[0]), labels))


def generate(scenario, seed, loci=48, length=250, mu_range=(.00012, .0006), genealogy_record=None):
    """Three shapes, continuous off-grid ages; truth is returned for scoring only."""
    rng = np.random.default_rng(seed)
    shapes = [(((0, 1), (2, 3)), (4, 5)),
              (((((0, 1), 2), 3), 4), 5),
              (((0, 1), 2), ((3, 4), 5))]
    shape = shapes[(seed % 10000) % len(shapes)]
    name_counter = [0]
    age, descendants, events = {}, {}, []
    rapid = scenario in ('rapid', 'pulse')
    alpha = float(np.exp(rng.uniform(np.log(.35), np.log(3.)))) if scenario == 'variable' else 1.

    def visit(node):
        if isinstance(node, int):
            name = f'P{node}'
            age[name] = 0.
            descendants[name] = [node]
            return name
        children = [visit(c) for c in node]
        name = f'X{name_counter[0]}'
        name_counter[0] += 1
        if all(age[c] == 0 for c in children):
            time_ = float(rng.uniform(.18, .65))
        else:
            time_ = max(age[c] for c in children)+float(rng.uniform(.07, .22) if rapid else rng.uniform(.2, .65))
        age[name] = time_
        descendants[name] = sum([descendants[c] for c in children], [])
        events.append((time_, children, name))
        return name

    ingroup = visit(shape)
    root = age[ingroup]+float(rng.uniform(.9, 1.9))
    d = msprime.Demography()
    for name in list(age)+['P6', 'ROOT']:
        d.add_population(name=name, initial_size=.5/alpha if name.startswith('X') else .5)
    for t, children, ancestor in events:
        d.add_population_split(time=t, derived=children, ancestral=ancestor)
    d.add_population_split(time=root, derived=[ingroup, 'P6'], ancestral='ROOT')
    if scenario == 'pulse':
        # A real lineage-transfer pulse, not a mixture of fitted point trees.
        d.add_mass_migration(time=.05, source='P0', dest='P4', proportion=.2)
    d.sort_events()
    mu = float(np.exp(rng.uniform(np.log(mu_range[0]), np.log(mu_range[1]))))
    rows = []
    for ts in msprime.sim_ancestry(samples=[msprime.SampleSet(1, f'P{i}', ploidy=1) for i in range(7)],
            demography=d, sequence_length=length, recombination_rate=0, num_replicates=loci,
            random_seed=int(rng.integers(1, 2**31-1))):
        if genealogy_record is not None:
            genealogy_record.setdefault('trees', []).append(ts.first().as_newick(node_labels={i: f'P{i}' for i in range(7)}))
        rate = mu*float(np.exp(rng.normal(-.32, .8))) if scenario == 'rates' else mu
        mt = msprime.sim_mutations(ts, rate=rate, model=msprime.JC69(), random_seed=int(rng.integers(1, 2**31-1)))
        x = np.tile(rng.integers(0, 4, length), (7, 1)).astype(np.uint8)
        for v in mt.variants():
            x[:, int(v.site.position)] = np.array(['ACGT'.index(b) for b in v.alleles])[v.genotypes]
        if scenario == 'missing':
            x[rng.random(7) < .08] = 4
            x[rng.random(x.shape) < .05] = 4
        rows.append(x)
    order = [*rng.permutation(6), 6]
    if genealogy_record is not None:
        genealogy_record['order'] = order
    names = {old: f'P{order.index(old)}' for old in range(7)}

    def newick(node):
        return names[node] if isinstance(node, int) else '('+','.join(newick(c) for c in node)+')'

    return np.array(rows)[:, order], f'({newick(shape)},{names[6]});', dict(
        shape=shapes.index(shape), alpha=alpha, root=root, mutation=mu, ages=age)


def strong_control(counts):
    from radiation_phylo.migration_field.source_quartet import fit_source_relationship
    scores, concat = [], []
    for c in counts:
        unique, inv = np.unique(c, axis=0, return_inverse=True)
        fitted = [fit_source_relationship(x) for x in unique]
        ll = np.array([[v['log_likelihood'] for v in fit['candidates']] for fit in fitted])[inv]
        soft = softmax(ll, axis=1)
        b = np.array([0., .05, .15, .6, 2.4])
        other = np.exp(-b)/3
        own = 1-2*other
        evidence = [logsumexp(np.log(own[:, None]*soft[None, :, t]+
                    other[:, None]*(1-soft[None, :, t])).sum(1))-np.log(len(b)) for t in range(3)]
        scores.append(evidence)
        fit = fit_source_relationship(c.sum(0))
        concat.append([v['log_likelihood'] for v in fit['candidates']])
    return np.array(scores), np.array(concat)


def one(scenario, rep, args):
    threadpool_limits(1)
    folder = ROOT/args['out']/args['phase']/f'{scenario}.{rep:03d}'
    path = folder/'result.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if not args['strong_control'] or 'profile_soft_MSC' in saved['scores']:
            return saved
    start = time.perf_counter()
    seed = args['seed']+10000*args['scenarios'].index(scenario)+rep
    bank, qlist, restrictions, charts = prepare_bank(cache=ROOT/args['out']/'cache')
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'input.npz').exists():
        with np.load(folder/'input.npz', allow_pickle=False) as z:
            chars = z['chars']
        old = json.loads((folder/'input.json').read_text())
        true_tree, history = old['true_tree'], old['history']
    else:
        chars, true_tree, history = generate(scenario, seed, args.get('loci', 48),
            args.get('length', 250), tuple(args.get('mu_range', (.00012, .0006))))
        np.savez_compressed(folder/'input.npz', chars=chars)
        dump(folder/'input.json', dict(seed=seed, true_tree=true_tree, history=history))
    counts = np.stack([pp.pattern_counts(chars[:, q]) for q in qlist])
    if (folder/'fields.npz').exists():
        with np.load(folder/'fields.npz', allow_pickle=False) as z:
            fields = z['fields']
        meta = json.loads((folder/'field_metadata.json').read_text())
    else:
        lib = CoherentLibrary(order=args['order'], cache=ROOT/args['out']/'library')
        fields, meta = lib.fields(counts)
        np.savez_compressed(folder/'fields.npz', fields=fields)
        dump(folder/'field_metadata.json', meta)
    values = infer_fields(fields, restrictions, charts)
    if args['strong_control']:
        control = folder/'strong_control.npz'
        if control.exists():
            with np.load(control, allow_pickle=False) as z:
                soft_msc, concat = z['soft_msc'], z['concat']
        else:
            soft_msc, concat = strong_control(counts)
            np.savez_compressed(control, soft_msc=soft_msc, concat=concat)
        choose = np.arange(len(qlist))[None, :]
        values['profile_soft_MSC'] = soft_msc[choose, restrictions].sum(1)
        values['local_exhaustive_concat'] = concat[choose, restrictions].sum(1)
    labels = [f'P{i}' for i in range(7)]
    # True topology is accessed only after every candidate has been scored.
    masks = gene_tree_masks(Phylo.read(StringIO(true_tree), 'newick'), labels)
    truth = np.flatnonzero(((masks[None] & (1 << bank.topologies)) > 0).all(1))
    if len(truth) != 1:
        raise ArithmeticError('Expected one scoring reference')
    scores = {m: score_candidates(v, int(truth[0]), bank, labels) for m, v in values.items()}
    result = dict(scenario=scenario, replicate=rep, seed=seed, scores=scores, truth_tree=true_tree,
                  true_parameters_for_scoring_only=history, seconds=time.perf_counter()-start,
                  metadata=meta, composite_temperature=.05)
    np.savez_compressed(folder/'candidate_scores.npz', **values)
    dump(path, result)
    print(scenario, rep, {m: round(s['branch_accuracy'], 3) for m, s in scores.items()},
          'seconds', round(result['seconds'], 1), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results/coherent_history_2026-10-31')
    p.add_argument('--phase', default='development')
    p.add_argument('--scenarios', nargs='+', default=['moderate', 'rapid', 'variable'])
    p.add_argument('--replicates', type=int, default=8)
    p.add_argument('--seed', type=int, default=1631104000)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--order', type=int, default=3)
    p.add_argument('--loci', type=int, default=48)
    p.add_argument('--length', type=int, default=250)
    p.add_argument('--mu-range', type=float, nargs=2, default=[.00012, .0006])
    p.add_argument('--strong-control', action='store_true')
    args = p.parse_args()
    threadpool_limits(1)
    out = ROOT/args.out
    prepare_bank(cache=out/'cache')
    CoherentLibrary(order=args.order, cache=out/'library')
    dump(out/args.phase/'protocol.json', dict(**vars(args), ages=AGES, root_ages=ROOT_AGES,
        mutation_factors=MUTATION_FACTORS, temperature=1/20,
        design='7 tips; all 945 unrooted topologies; explicit outgroup; three generating shapes and continuous ages',
        primary_endpoint='paired branch and whole-tree recovery; true topology never used in fitting',
        source_sha256={f.name: sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')}))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(one, name, rep, vars(args)) for name in args.scenarios for rep in range(args.replicates)]
        rows = [job.result() for job in as_completed(jobs)]
    dump(out/args.phase/'summary.json', dict(cases=rows, means={n: {
        m: {metric: float(np.mean([r['scores'][m][metric] for r in rows if r['scenario'] == n]))
            for metric in ('whole_tree', 'branch_accuracy', 'quartet_accuracy')}
        for m in rows[0]['scores']} for n in args.scenarios}))


if __name__ == '__main__':
    main()
