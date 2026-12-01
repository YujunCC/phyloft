"""Installable adaptive regional inference using the frozen likelihood kernels."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import math
import time
import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from . import __version__
from ._regional_kernels import InternalLibrary, CoherentLibrary, AGES
from .migration_field import partial_patterns as pp
from .regional_backbone import QuartetEvidence, select_quartets, distance_starts
from .adaptive_regional import IncrementalScorer, search, select_completion, split_masks
from .classification_history import starting_trees, nni_search
from .coherent_history import canonical
from .software_io import atomic_json, digest, validate_matrix, code_fingerprint, plain


@dataclass(frozen=True)
class BackboneConfig:
    initial_panels: int = 512
    stages: int = 2
    added_panels: int = 96
    rounds: int = 32
    order: int = 3
    seed: int = 61106
    threads: int = 1
    search_mode: str = 'nni-spr'
    pair_start: bool = False

    def validate(self):
        for k in ('initial_panels', 'rounds', 'order', 'threads'):
            v = getattr(self, k)
            if not isinstance(v, int) or v < 1:
                raise ValueError(f'{k} must be a positive integer')
        if self.stages < 0 or self.added_panels < 0 or self.search_mode not in ('nni', 'nni-spr'):
            raise ValueError('Invalid adaptive/search configuration')


def tree_newick(tree, ids):
    if isinstance(tree, (int, np.integer)):
        return "'" + ids[int(tree)].replace("'", "''") + "'"
    return '(' + ','.join(tree_newick(c, ids) for c in tree) + ')'


def local_prior():
    ages = np.asarray(AGES)
    widths = np.diff(np.r_[0., (ages[1:] + ages[:-1]) / 2, 1.])
    prior = np.log(widths[:, None] * widths[None, :])
    prior[np.tril_indices(len(ages), -1)] = -np.inf
    return prior - logsumexp(prior)


class RegionalEvidence:
    """One atomic checkpoint per quartet, with frozen initial calibration."""
    def __init__(self, regions, folder, *, outgroup=None, order=3):
        self.regions = regions
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.outgroup = outgroup
        self.order = order
        self.internal = None
        self.anchored = None
        self.calibration = None

    def counts(self, quartet):
        return np.stack([pp.pattern_counts(row[np.asarray(quartet)][None])[0] for row in self.regions])

    def fetch(self, quartets, progress=None):
        quartets = np.asarray(quartets, dtype=int).reshape(-1, 4)
        values = np.empty((len(quartets), 3))
        anchored_ids = [i for i, q in enumerate(quartets) if self.outgroup is not None and self.outgroup in q]
        if anchored_ids:
            if self.anchored is None:
                self.anchored = CoherentLibrary(order=self.order, cache=self.folder / 'supports')
            calibration_file = self.folder / 'calibration.json'
            if calibration_file.exists():
                self.calibration = json.loads(calibration_file.read_text(encoding='utf8'))['outgroup_distance']
            # The full initial panel calibrates once, independent of cache hit order.
            counts = np.stack([self.counts(quartets[i]) for i in anchored_ids])
            if self.calibration is None:
                from ._regional_kernels import outgroup_distance
                self.calibration = outgroup_distance(counts)
                atomic_json(calibration_file, dict(outgroup_distance=self.calibration))
            missing = [j for j, i in enumerate(anchored_ids) if not self.path(quartets[i]).exists()]
            if missing:
                fields, _ = self.anchored.fields(counts[missing], calibration_distance=self.calibration)
                result = logsumexp(fields + local_prior()[None, None, :, :, None], axis=(0, 2, 3)) - np.log(len(fields))
                for j, v in zip(missing, result):
                    self.save(quartets[anchored_ids[j]], v)
        for i, q in enumerate(quartets):
            path = self.path(q)
            if path.exists():
                values[i] = np.load(path, allow_pickle=False)
            else:
                if self.internal is None:
                    self.internal = InternalLibrary(self.order)
                values[i] = logsumexp(self.internal.evidence(self.counts(q)), axis=0) - np.log(5.)
                self.save(q, values[i])
            if not np.isfinite(values[i]).all():
                raise ValueError('Non-finite quartet evidence')
            if progress and ((i + 1) % 32 == 0 or i + 1 == len(quartets)):
                progress(f'Quartet evidence: {i+1}/{len(quartets)}')
        return values

    def path(self, q):
        return self.folder / ('q_' + '_'.join(map(str, q)) + '.npy')

    def save(self, q, value):
        path = self.path(q)
        temporary = path.with_suffix('.part.npy')
        np.save(temporary, value, allow_pickle=False)
        temporary.replace(path)


def diversity_starts(trees, limit=5):
    trees = list(dict.fromkeys(canonical(t) for t in trees))
    if len(trees) <= limit:
        return trees
    chosen = [trees.pop(0)]
    while len(chosen) < limit:
        best = max(trees, key=lambda t: (min(len(set(split_masks(t)) ^ set(split_masks(s)))
                                              for s in chosen), str(t)))
        chosen.append(best)
        trees.remove(best)
    return chosen


def fit(regions, ids, *, out, populations=None, outgroup=None, config=None,
        representatives='require-unique', progress=print):
    """Return one global unrooted topology with sample identities preserved.

    Each item in regions is one inherited region (material x position).
    Duplicate population IDs require an explicit best-covered representative policy.
    No population assignment or taxonomic label is inferred by this function.
    """
    config = config or BackboneConfig()
    config.validate()
    ids = list(map(str, ids))
    regions = [validate_matrix(r) for r in regions]
    if not regions or len(ids) < 4 or len(set(ids)) != len(ids) or any(len(r) != len(ids) for r in regions):
        raise ValueError('At least four unique material IDs and matching inherited regions required')
    groups = np.asarray(ids if populations is None else populations).astype(str)
    if groups.shape != (len(ids),):
        raise ValueError('One population identity per material required')
    if representatives not in ('require-unique', 'best-covered'):
        raise ValueError('Unknown representative policy')
    coverage = sum((r < 4).sum(1) for r in regions)
    if np.any(coverage == 0):
        raise ValueError('Completely unobserved materials cannot be placed in a backbone')
    if len(set(groups)) != len(ids) and representatives != 'best-covered':
        raise ValueError('Repeated population IDs: use representatives="best-covered" explicitly, or supply separate observation identities')
    reps = [max(np.flatnonzero(groups == g), key=lambda j: (coverage[j], -int(j)))
            for g in dict.fromkeys(groups)]
    if len(reps) < 4:
        raise ValueError('At least four distinct represented units required')
    if outgroup is not None:
        if outgroup not in ids:
            raise ValueError('Outgroup must name an input material ID')
        index = ids.index(outgroup)
        # Keep the designated observed outgroup as the representative for its unit.
        reps = [i for i in reps if groups[i] != groups[index]] + [index]
    reduced = [r[reps] for r in regions]
    labels = [ids[i] for i in reps]
    n = len(labels)
    out = Path(out)
    protocol = dict(version=__version__, code_fingerprint=code_fingerprint(), configuration=asdict(config), ids=ids,
                    populations=groups, representative_indices=reps, outgroup=outgroup,
                    representatives=representatives, region_shapes=[r.shape for r in regions],
                    dna_sha256=[hashlib.sha256(r.tobytes()).hexdigest() for r in regions])
    protocol = json.loads(json.dumps(protocol, default=lambda a: a.tolist() if isinstance(a, np.ndarray) else int(a)))
    out.mkdir(parents=True, exist_ok=True)
    protocol_file = out / 'protocol.json'
    if protocol_file.exists() and json.loads(protocol_file.read_text(encoding='utf8')) != protocol:
        raise ValueError('Input or configuration changed; choose a new output directory')
    atomic_json(protocol_file, protocol)
    final = out / 'result.json'
    if final.exists():
        return json.loads(final.read_text(encoding='utf8'))
    start = time.perf_counter()
    provider = RegionalEvidence(reduced, out / 'evidence_cache', outgroup=n-1 if outgroup else None, order=config.order)
    with threadpool_limits(config.threads):
        quartets = select_quartets(n, budget=config.initial_panels, seed=config.seed, outgroup=n-1)
        evidence = QuartetEvidence(n, quartets, provider.fetch(quartets, progress), n-1)
        starts = starting_trees(np.concatenate(reduced, axis=1))
        if config.pair_start:
            from .study_history import fit_study, StudyConfig, source_distances
            from .partitioned_contact import PartitionedCountData
            pair = fit_study([(r,) for r in reduced], ids=labels, out=out / 'pair_start',
                             rate_groups=[(0,)] * len(reduced), config=StudyConfig(max_contacts=0), progress=progress)
            starts = [canonical(pair['backbone']['history']['tree']),
                      *distance_starts(source_distances(PartitionedCountData.from_partitions(
                          [(r,) for r in reduced], rate_groups=[(0,)] * len(reduced))))]
        scorer = IncrementalScorer(evidence)
        def run_search(e, candidates, filename):
            cache_file = filename.with_name(filename.stem + '.scored_candidates.json')
            if filename.exists():
                row = json.loads(filename.read_text(encoding='utf8'))
                if not cache_file.exists():
                    raise ValueError('Search checkpoint is incomplete; use a new output directory')
                saved = json.loads(cache_file.read_text(encoding='utf8'))
                scorer.cache = {canonical(r['tree']): float(r['score']) for r in saved}
                return row
            if config.search_mode == 'nni':
                row = nni_search(e, candidates, rounds=config.rounds)
                scorer.score_many([canonical(t) for t in [row['tree'], *row.get('elite_trees', []), *row['ties']]])
            else:
                row, _ = search(e, candidates, scorer=scorer, rounds=config.rounds)
            atomic_json(cache_file, [dict(tree=t, score=v) for t, v in scorer.cache.items()])
            atomic_json(filename, row)
            return row
        prediction = run_search(evidence, starts, out / 'initial_prediction.json')
        traces = []
        for stage in range(config.stages):
            if len(evidence.quartets) == math.comb(n, 4):
                break
            folder = out / f'stage_{stage+1}'
            folder.mkdir(exist_ok=True)
            selection_file = folder / 'selection.json'
            if selection_file.exists():
                row = json.loads(selection_file.read_text(encoding='utf8'))
                extra = np.asarray(row['quartets'], int).reshape(-1, 4)
                metadata = row['metadata']
            else:
                extra, metadata = select_completion(evidence,
                    [canonical(prediction['tree']), *map(canonical, prediction['ties']),
                     *map(canonical, prediction.get('elite_trees', []))],
                    budget=config.added_panels, seed=config.seed * 10 + 1 + stage)
                atomic_json(selection_file, dict(quartets=extra, metadata=metadata))
            if not len(extra):
                break
            # Rehydrate the scored candidates when recovering a completed search stage.
            scorer.score_many([canonical(prediction['tree']), *map(canonical, prediction.get('elite_trees', []))])
            scorer.append(extra, provider.fetch(extra, progress))
            evidence = scorer.evidence
            ranked = sorted(scorer.cache, key=lambda t: (-scorer.cache[t], str(t)))
            continued = diversity_starts([ranked[0], canonical(prediction['tree']), *ranked[:24]])
            prediction = run_search(evidence, continued, folder / 'prediction.json')
            traces.append(dict(stage=stage+1, panels=len(evidence.quartets), selection=metadata))
            atomic_json(out / 'checkpoint.json', dict(completed_stage=stage+1, panels=len(evidence.quartets)))
    np.savez_compressed(out / 'evidence.npz', quartets=evidence.quartets, log_evidence=evidence.log_evidence)
    selected = tree_newick(prediction['tree'], labels) + ';'
    ties = [tree_newick(t, labels) + ';' for t in prediction['ties']]
    result = dict(method='adaptive regional lineage integration', version=__version__,
                  ids=labels, all_input_ids=ids, populations=[str(groups[i]) for i in reps],
                  representative_indices=reps, unrepresented_input_indices=[i for i in range(len(ids)) if i not in reps],
                  representative_policy=representatives, outgroup=outgroup,
                  rooting='unrooted topology; no biological root inferred',
                  branch_lengths='not estimated', independent_regions=len(regions),
                  quartets=len(evidence.quartets), stages=traces,
                  score=prediction['score'], tree=prediction['tree'], newick=selected,
                  ties=ties, search_trace=prediction['trace'],
                  search_mode=config.search_mode, pair_start=config.pair_start,
                  configuration=asdict(config), taxonomy_input=False,
                  seconds=time.perf_counter()-start, protocol_digest=digest(protocol))
    (out / 'backbone.nwk').write_text(selected + '\n', encoding='utf8')
    (out / 'competing_trees.nwk').write_text('\n'.join(ties) + '\n', encoding='utf8')
    result = plain(result)
    atomic_json(final, result)
    return result
