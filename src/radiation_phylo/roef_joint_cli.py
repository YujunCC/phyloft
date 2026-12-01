"""Fit and apply ROEF boundary-marginalized, jointly conditioned source models."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .transfer_units_cli import read_fasta, dump
from .boundary_source_pipeline import fit_crossfit_boundary, BOUNDARY_STRATEGIES
from .boundary_source_io import save_boundary_source, load_boundary_source
from .source_affinity import contrast_affinity, family_priors


def paired(labels, path):
    names, values = read_fasta(path)
    if set(names) != set(labels):
        raise ValueError('Paired FASTA inputs must have identical unique material IDs')
    lookup = {name: i for i, name in enumerate(names)}
    return values[[lookup[name] for name in labels]]


def fit(args):
    threadpool_limits(args.threads)
    labels, x = read_fasta(args.discovery)
    y = paired(labels, args.confirmation)
    meta = json.loads(Path(args.metadata).read_text(encoding='utf8')) if args.metadata else {}
    blocks = {}
    for i, label in enumerate(labels):
        blocks.setdefault(str(meta.get(label, {}).get('block', label)), []).append(i)
    reps = np.array([max(ids, key=lambda i: ((x[i]<4).sum()+(y[i]<4).sum(), -i)) for ids in blocks.values()])
    reliable = np.ones(x.shape[1], bool)
    if args.reliable:
        value = np.asarray(json.loads(Path(args.reliable).read_text(encoding='utf8')))
        if value.shape != reliable.shape or not np.isin(value, [0, 1]).all():
            raise ValueError('Supply one reliable boolean per discovery alignment position')
        reliable = value.astype(bool)
    fitted = fit_crossfit_boundary(x[reps], y[reps], lambda _: reliable,
        seed=args.seed, folds=args.folds, max_sites=args.max_sites)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_boundary_source(out/'model.npz', fitted)
    old, family = fitted.fitted.original, fitted.fitted.family
    units = []
    for k, (ids, d) in enumerate(zip(family.groups, family.descriptions)):
        panels = [old.panels['adaptive'][i] for i in ids]
        union = np.unique(np.concatenate(panels)) if panels else np.empty(0, int)
        units.append({'family': f'B{k+1:03d}',
            'core': [labels[i] for i in reps[d['core']]],
            'fringe': [labels[i] for i in reps[d['envelope'] & ~d['core']]],
            'boundaries': [{'candidate': int(i), 'members': [labels[j] for j in reps[old.models[i].members]],
                            'panel_0based': old.panels['adaptive'][i].tolist()} for i in ids],
            'union_panel_0based': union.tolist(), 'union_sites': len(union),
            'family_weight': float(family.weights[k+1]),
            'composition_coefficient': float(fitted.fitted.composition.weights[k]),
            'structured_coefficient': float(fitted.fitted.structured.weights[k])})
    dump(out/'fit.json', {'method': 'ROEF 1.2 joint source research model',
        'training_ids': [labels[i] for i in reps], 'discovery_columns': x.shape[1],
        'confirmation_columns': y.shape[1], 'strategy_order': ['pooled']+list(BOUNDARY_STRATEGIES),
        'strategy_weights': fitted.weights, 'baseline_strategy_weights': fitted.baseline_weights,
        'inner_folds': fitted.inner_folds, 'optimization': fitted.optimization, 'families': units,
        'reliability_scope': 'fixed supplied mask; study benchmarks recalculate masks within training folds',
        'taxonomy_input': False})
    print('ROEF joint-source model saved to', out)


def predict(args):
    threadpool_limits(args.threads)
    model = load_boundary_source(args.model)
    record = json.loads(Path(args.model).with_name('fit.json').read_text(encoding='utf8'))
    labels, x = read_fasta(args.discovery)
    if x.shape[1] != record['discovery_columns']:
        raise ValueError('New sequences must retain the fitted discovery alignment coordinates')
    y = paired(labels, args.confirmation) if args.confirmation else np.full((len(x), record['confirmation_columns']), 4, np.uint8)
    if y.shape[1] != record['confirmation_columns']:
        raise ValueError('New confirmation sequences must retain fitted coordinates')
    prediction = model.predict(x, y)
    associations = []
    for k, unit in enumerate(record['families']):
        panel = unit['union_panel_0based']
        for i, label in enumerate(labels):
            observed = int((x[i, panel]<4).sum())
            p = float(prediction['membership']['family'][i, k])
            decision = 'unknown' if observed < 2 else ('associated' if p >= .75 else ('excluded' if p <= .25 else 'unknown'))
            associations.append({'sample': label, 'family': unit['family'], 'association_probability': p,
                                 'observed_panel_sites': observed, 'decision': decision})
    scores = []
    if args.confirmation:
        scores = [{'sample': label, **{key: float(prediction[key][i]) for key in
            ['gain', 'blind_gain', 'transfer_gain', 'baseline_gain', 'baseline_transfer_gain']}}
                  for i, label in enumerate(labels)]
    neighbors = []
    family = model.fitted.family
    if family.groups:
        ref = np.stack([d['membership'] for d in family.descriptions], axis=1)
        affinity, known = contrast_affinity(ref, prediction['membership']['family'],
            model.fitted.structured.weights, family_priors(model.fitted.original.models, family))
        # A query with no observed discovery positions always remains unknown.
        known &= (x < 4).sum(1) >= 2
        for i, label in enumerate(labels):
            order = np.argsort(-affinity[i], kind='stable')[:3] if known[i] else []
            neighbors.append({'sample': label, 'strategy': 'structured contrast coordinates',
                'references': [{'material': record['training_ids'][j], 'similarity': float(affinity[i, j])} for j in order]})
    dump(args.out, {'samples': labels, 'associations': associations, 'confirmation_scores': scores,
                    'reference_neighbors': neighbors,
                    'strategy_weights': model.weights, 'unit_significance_assigned': False,
                    'taxon_labels_assigned': False})
    print('Joint-source predictions saved to', args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    f = sub.add_parser('fit')
    f.add_argument('--discovery', required=True)
    f.add_argument('--confirmation', required=True)
    f.add_argument('--metadata')
    f.add_argument('--reliable')
    f.add_argument('--out', required=True)
    f.add_argument('--seed', type=int, default=129030)
    f.add_argument('--folds', type=int, default=3)
    f.add_argument('--max-sites', type=int, default=32)
    f.add_argument('--threads', type=int, default=1)
    f.set_defaults(func=fit)
    f = sub.add_parser('predict')
    f.add_argument('--discovery', required=True)
    f.add_argument('--confirmation')
    f.add_argument('--model', required=True)
    f.add_argument('--out', required=True)
    f.add_argument('--threads', type=int, default=1)
    f.set_defaults(func=predict)
    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
