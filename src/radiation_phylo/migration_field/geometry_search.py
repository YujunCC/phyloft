"""Full regional sequence inference with unknown geometry and topology.

Three balanced rooted backbones are compared. Every candidate re-estimates
demographic nuisance coordinates; the null reference can change backbone.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from .deterministic_quartet import support
from .fourier_quartet import probabilities
from .full_quartet import PATTERNS
from .inference import split_regions, paired_evidence, select_one_se
from .resolution_inference import difference, save

PERMUTATIONS = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))
GEOMETRY_BOUNDS = ((np.log(.15), np.log(3.)), (.02, .85), (.02, .85),
                   (np.log(.0003), np.log(.12)), (np.log(.15), np.log(5.)),
                   (np.log(.15), np.log(5.)))


@dataclass(frozen=True)
class GeometryConfig:
    seed: int = 301301
    maxiter: int = 45
    train_order: int = 3
    train_root: tuple = (6, 8, 3)
    score_order: int = 5
    score_root: tuple = (8, 12, 4)
    audit_order: int = 7
    audit_root: tuple = (10, 16, 5)
    presence_se: float = 2.
    starts: int = 2

    def validate(self):
        if min(self.maxiter, self.starts, self.train_order) < 1:
            raise ValueError('Positive optimization and integration budgets required')
        if not self.train_order <= self.score_order <= self.audit_order:
            raise ValueError('Nondecreasing quadrature orders required')
        if any(len(r) != 3 or min(r) < 1 for r in (self.train_root, self.score_root, self.audit_root)):
            raise ValueError('Three positive root quadrature orders required')
        if any(np.any(np.asarray(a) > b) for a, b in zip(
                (self.train_root, self.score_root), (self.score_root, self.audit_root))):
            raise ValueError('Nondecreasing root orders required')
        if not np.isfinite(self.presence_se) or self.presence_se < 0:
            raise ValueError('Finite nonnegative evidence threshold required')
        return self


def permute_counts(counts, permutation):
    p = tuple(permutation)
    if sorted(p) != list(range(4)):
        raise ValueError('A permutation of four tips required')
    # Equality patterns are invariant to nucleotide relabelling.
    def canonical(row):
        seen = {}
        return tuple(seen.setdefault(int(v), len(seen)) for v in row)
    index = {canonical(row): j for j, row in enumerate(PATTERNS)}
    remap = np.array([index[canonical(row[list(p)])] for row in PATTERNS])
    out = np.empty_like(counts)
    out[:, remap] = counts
    return out


def decode(x, direction='null'):
    x = np.asarray(x, float)
    if len(x) != 6 + (0 if direction == 'null' else 2 if direction == 'both' else 1):
        raise ValueError('Incorrect demographic parameter dimension')
    if not np.isfinite(x).all() or direction not in ('null', 'ab', 'ba', 'both'):
        raise ValueError('Finite parameters and recognized direction required')
    root = np.exp(x[0])
    a, b = root*x[1], root*x[2]
    rates = np.zeros(2)
    if direction == 'both':
        rates[:] = np.exp(x[6:])
    elif direction != 'null':
        rates[0 if direction == 'ab' else 1] = np.exp(x[6])
    width = root - max(a, b)
    return dict(root=float(root), split_a=float(a), split_b=float(b),
                mu=float(np.exp(x[3])), rate_a=float(np.exp(x[4])), rate_b=float(np.exp(x[5])),
                breaks=[float(max(a, b)), float(root)],
                eta_ab=[float(rates[0]*width)], eta_ba=[float(rates[1]*width)])


def encode(spec):
    return np.array([np.log(spec['root']), spec['split_a']/spec['root'],
                     spec['split_b']/spec['root'], np.log(spec['mu']),
                     np.log(spec['rate_a']), np.log(spec['rate_b'])])


class GeometryLikelihood:
    def __init__(self, counts, direction='null', order=3, root_order=(6, 8, 3)):
        c = np.asarray(counts)
        if (c.ndim != 2 or c.shape[1] != 15 or len(c) < 1 or not np.isfinite(c).all()
                or np.any(c < 0) or np.any(c != np.floor(c)) or np.any(c.sum(1) < 1)):
            raise ValueError('Nonempty whole-region integer quartet counts required')
        self.values, self.inverse, self.multiplicity = np.unique(c, axis=0, return_inverse=True, return_counts=True)
        self.constants = gammaln(self.values.sum(1)+1)-gammaln(self.values+1).sum(1)
        self.direction, self.order, self.root_order = direction, order, root_order
        self.regions, self.calls = len(c), 0

    def evaluate(self, x, individual=False):
        spec = decode(x, self.direction)
        children, times, w = support(spec, self.order, self.root_order)
        mass = float(w.sum())
        positive = w > 0
        children, times, w = children[positive], times[positive], w[positive]
        result = np.full(len(self.values), -np.inf)
        # A bounded chunk avoids a regions-by-all-genealogies allocation.
        for lo in range(0, len(w), 8192):
            hi = min(lo+8192, len(w))
            lp = np.log(probabilities(children[lo:hi], times[lo:hi], spec['mu']))
            v = self.values @ lp.T
            result = np.logaddexp(result, logsumexp(v+np.log(w[lo:hi])[None], axis=1))
        result += self.constants
        if not np.isfinite(result).all():
            raise ArithmeticError('Finite complete regional likelihood required')
        self.calls += 1
        self.last_diagnostics = dict(mass=mass, positive_nodes=int(positive.sum()),
                                     order=self.order, root_order=self.root_order)
        return result[self.inverse] if individual else float(result @ self.multiplicity/self.regions)


def initial_geometry(counts):
    # Mutation scale from the training data only; topology is not supplied.
    d = np.mean([np.average(PATTERNS[:, a] != PATTERNS[:, b], weights=np.asarray(counts).sum(0))
                 for a in range(4) for b in range(a+1, 4)])
    mu = np.clip(d/3.2, .001, .07)
    return [np.array([np.log(.8), .16, .24, np.log(mu), 0., 0.]),
            np.array([np.log(1.3), .08, .32, np.log(mu*.85), np.log(2.), np.log(.6)])]


def fit_candidate(counts, direction, config, null=None, fixed_geometry=None):
    began = time.perf_counter()
    l = GeometryLikelihood(counts, direction, config.train_order, config.train_root)
    dimension = 0 if direction == 'null' else 2 if direction == 'both' else 1
    starts = initial_geometry(counts)[:config.starts]
    if null is not None:
        starts = [np.asarray(null['parameters'][:6])]+starts[:max(0, config.starts-1)]
    starts = [np.r_[s, np.full(dimension, np.log(v))] for s, v in zip(starts, (.25, 1.))]
    trials = []
    for start in starts:
        if fixed_geometry is not None:
            base = encode(fixed_geometry)
            if not dimension:
                value = -l.evaluate(base)
                trials.append(dict(parameters=base.tolist(), loss=value, success=True, message='fixed geometry', iterations=0))
                continue
            def objective(v):
                return -l.evaluate(np.r_[base, v])
            point = start[6:]
            bounds = [(np.log(1e-4), np.log(3.))]*dimension
        else:
            objective = lambda v: -l.evaluate(v)
            point = start
            bounds = [*GEOMETRY_BOUNDS, *[(np.log(1e-4), np.log(3.))]*dimension]
        r = minimize(objective, point, method='L-BFGS-B', jac='2-point', bounds=bounds,
                     options=dict(maxiter=config.maxiter, ftol=2e-8, gtol=3e-4, finite_diff_rel_step=1e-5, maxls=20))
        parameters = np.r_[base, r.x] if fixed_geometry is not None else r.x
        trials.append(dict(parameters=parameters.tolist(), loss=float(r.fun), success=bool(r.success),
                           message=str(r.message), iterations=int(r.nit)))
    best = min(trials, key=lambda t: t['loss'])
    result = dict(best)
    result.update(trials=trials, direction=direction, geometry=decode(best['parameters'], direction),
                  complexity=dimension+(0 if fixed_geometry is not None else 6),
                  evaluations=l.calls, seconds=time.perf_counter()-began,
                  fitting_converged=best['success'], success=bool(np.isfinite(best['loss'])))
    return result


def proposal_ranking(chars, train_ids):
    from ..relational_panel import fit_relational_panel
    x = np.asarray(chars)[train_ids].transpose(1, 0, 2).reshape(4, -1)
    panel = fit_relational_panel(x, np.ones(x.shape[1], bool), budget=32)
    a = panel.affinity(x, x)
    scores = [float(a[p[0], p[1]]+a[p[2], p[3]]) for p in PERMUTATIONS]
    return dict(ranking=np.argsort(-np.asarray(scores), kind='stable').tolist(), scores=scores,
                selected_sites=panel.sites.tolist(), eligible_sites=panel.eligible_sites,
                taxonomy_input=False, role='training-only proposal; all three backbones are evaluated')


def infer_geometry(counts, taxa, config=None, chars=None, cache=None, fixed_geometry=None, topologies=None):
    config = (config or GeometryConfig()).validate()
    counts = np.asarray(counts)
    if len(counts) < 32 or len(taxa) != 4 or len(set(taxa)) != 4:
        raise ValueError('Four labels and at least 32 independent regions required in history mode')
    if chars is not None:
        from .full_quartet import pattern_counts
        if np.asarray(chars).shape[:2] != (len(counts), 4) or not np.array_equal(pattern_counts(chars), counts):
            raise ValueError('Proposal characters must match the complete input counts')
    GeometryLikelihood(counts)
    model_files = [Path(__file__), *[Path(__file__).with_name(s) for s in (
        'deterministic_quartet.py', 'fourier_quartet.py', 'full_quartet.py', 'inference.py',
        'field.py', 'semigroup.py', 'resolution_inference.py')],
        Path(__file__).parents[1]/'relational_panel.py', Path(__file__).parents[1]/'reference_transport.py']
    source = hashlib.sha256(b''.join(p.read_bytes() for p in model_files)).hexdigest()
    character_bytes = np.asarray(chars, np.uint8).tobytes() if chars is not None else b''
    signature = hashlib.sha256(counts.astype(np.int64).tobytes()+character_bytes+json.dumps(
        [asdict(config), taxa, source, fixed_geometry, topologies], sort_keys=True).encode()).hexdigest()
    cache = Path(cache) if cache else None
    if cache:
        marker = cache/'signature.json'
        if marker.exists() and json.loads(marker.read_text())['sha256'] != signature:
            raise ValueError('Cache data, model or source differs')
        save(marker, dict(sha256=signature))
    began = time.perf_counter()
    parts = split_regions(len(counts), config.seed)
    if chars is None:
        expanded = np.repeat(PATTERNS, counts[parts['train']].sum(0).astype(int), axis=0).T
        proposals = proposal_ranking(expanded[None], [0])
        proposals['coordinates'] = 'expanded training pattern counts, not original alignment positions'
    else:
        proposals = proposal_ranking(chars, parts['train'])
    order = proposals['ranking'] if topologies is None else list(topologies)
    if not order or any(t not in range(3) for t in order) or len(set(order)) != len(order):
        raise ValueError('Distinct topology indices 0..2 required')
    candidates = []
    permuted = {t: permute_counts(counts, PERMUTATIONS[t]) for t in order}
    for t in order:
        null = None
        for direction in ('null', 'ab', 'ba', 'both'):
            label = f't{t}_{direction}'
            path = cache/(label+'.json') if cache else None
            if path and path.exists():
                fit = json.loads(path.read_text())
            else:
                fit = fit_candidate(permuted[t][parts['train']], direction, config, null, fixed_geometry)
                fit.update(label=label, topology=t, permutation=list(PERMUTATIONS[t]))
                if path:
                    save(path, fit)
            if direction == 'null':
                null = fit
            l = GeometryLikelihood(permuted[t][parts['selection']], direction, config.score_order, config.score_root)
            fit['selection_scores'] = l.evaluate(fit['parameters'], True).tolist()
            fit['selection_diagnostics'] = l.last_diagnostics
            candidates.append(fit)
    selected, eligible = select_one_se(candidates)
    nulls = [c for c in candidates if c['direction'] == 'null']
    best_null, null_eligible = select_one_se(nulls)

    def finalize(pool):
        chosen, compatible = select_one_se(pool)
        local_null, _ = select_one_se([c for c in pool if c['direction'] == 'null'])
        # In full search, nulls include all candidate topologies.
        scores = {}
        diagnostics = {}
        for c in {c['label']: c for c in (chosen, local_null)}.values():
            low = GeometryLikelihood(permuted[c['topology']][parts['calibration']], c['direction'], config.score_order, config.score_root)
            high = GeometryLikelihood(permuted[c['topology']][parts['calibration']], c['direction'], config.audit_order, config.audit_root)
            a = low.evaluate(c['parameters'], True)
            b = high.evaluate(c['parameters'], True)
            scores[c['label']] = (a, b)
            diagnostics[c['label']] = high.last_diagnostics
        a, ah = scores[chosen['label']]
        b, bh = scores[local_null['label']]
        err = float(np.mean(np.abs((ah-bh)-(a-b))))
        evidence = paired_evidence(ah, bh, config.presence_se, err)
        final = chosen if evidence['retained'] else local_null
        return dict(selected=final['label'], candidate=chosen['label'], null=local_null['label'],
                    evidence=evidence, compatible=compatible, diagnostics=diagnostics)

    frozen = finalize(candidates)
    hard = finalize([c for c in candidates if c['topology'] == order[0]])
    if cache:
        save(cache/'selection_frozen.json', dict(joint=frozen, hard_proposal=hard, signature=signature))
    test_scores = {}
    test_diagnostics = {}
    for label in set([frozen['selected'], hard['selected'], best_null['label']]):
        c = next(c for c in candidates if c['label'] == label)
        l = GeometryLikelihood(permuted[c['topology']][parts['test']], c['direction'], config.audit_order, config.audit_root)
        test_scores[label] = l.evaluate(c['parameters'], True).tolist()
        test_diagnostics[label] = l.last_diagnostics
    final = next(c for c in candidates if c['label'] == frozen['selected'])
    return dict(method='joint geometry and balanced-backbone profile search', version='joint-history-0.1',
                regions=len(counts), taxa=list(taxa), config=asdict(config), data_signature=signature,
                source_sha256=source, partitions={k: v.tolist() for k, v in parts.items()}, proposals=proposals,
                candidates=candidates, selected=final, calibration=frozen, hard_proposal=hard,
                compatible=eligible, null_compatible=null_eligible,
                test_scores=test_scores, test_diagnostics=test_diagnostics,
                test_joint_minus_hard=difference(test_scores[frozen['selected']], test_scores[hard['selected']], config.seed+1),
                test_joint_minus_null=difference(test_scores[frozen['selected']], test_scores[best_null['label']], config.seed+2),
                geometry_role='six nuisance coordinates re-estimated in each model' if fixed_geometry is None else 'fixed supplied geometry',
                optimization_converged=all(c['fitting_converged'] for c in candidates),
                seconds=time.perf_counter()-began)
