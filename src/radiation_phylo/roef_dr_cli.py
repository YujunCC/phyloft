"""Fit and query the frozen ROEF-DR method from NPZ or paired aligned FASTA."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from .dual_residual import fit, save_model, load_model, predictive_marginal, validate_pair, METHOD_VERSION
from .transfer_units_cli import read_fasta, dump
from .roef_joint_cli import paired


def inputs(args, training):
    if args.data:
        if args.discovery or args.confirmation:
            raise ValueError('Choose NPZ input or FASTA input')
        with np.load(args.data, allow_pickle=False) as data:
            x = data['x']
            y = data['y'] if 'y' in data else None
            labels = data['ids'].astype(str).tolist() if 'ids' in data else [str(i) for i in range(len(x))]
    else:
        if not args.discovery:
            raise ValueError('Supply --data or --discovery')
        labels, x = read_fasta(args.discovery)
        y = paired(labels, args.confirmation) if args.confirmation else None
    if len(labels) != len(x) or len(set(labels)) != len(labels):
        raise ValueError('Unique material IDs matching input rows required')
    if training and y is None:
        raise ValueError('Training requires both DNA sources')
    return labels, x, y


def fit_command(args):
    start = time.perf_counter()
    labels, x, y = inputs(args, True)
    x, y = validate_pair(x, y)
    meta = json.loads(Path(args.metadata).read_text(encoding='utf8')) if args.metadata else {}
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(str(meta.get(label, {}).get('block', label)), []).append(i)
    reps = np.array([max(ids, key=lambda i: ((x[i] < 4).sum() + (y[i] < 4).sum(), -i))
        for ids in groups.values()], int)
    mask = np.ones(x.shape[1], bool)
    if args.reliable:
        value = np.asarray(json.loads(Path(args.reliable).read_text(encoding='utf8')))
        if value.shape != mask.shape or not np.isin(value, [0, 1]).all():
            raise ValueError('One boolean source reliability flag per alignment column required')
        mask = value.astype(bool)
    model = fit(x[reps], y[reps], lambda ids: mask, progress=print)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_model(out / 'model.npz', model)
    dump(out / 'fit.json', dict(method='ROEF-DR', version=METHOD_VERSION,
        training_ids=[labels[i] for i in reps], discovery_columns=x.shape[1], confirmation_columns=y.shape[1],
        excluded_duplicate_rows=len(x) - len(reps), weights=model.weights, optimization=model.optimization,
        seconds=time.perf_counter()-start, taxonomy_input=False,
        score_scope='training-variable target alignment columns; unknown target calls integrated',
        source_reliability='supplied fixed mask for baseline panels; residual source kernels use all variable positions'))
    print('Saved', out / 'model.npz')


def predict_command(args):
    model = load_model(args.model)
    labels, x, y = inputs(args, False)
    reference = model.baseline.baseline.transports[0]
    if x.ndim != 2 or x.shape[1] != reference.discovery.shape[1]:
        raise ValueError('Query must retain training source alignment coordinates')
    observed_target = y is not None
    if y is None:
        y = np.full((len(x), reference.confirmation.shape[1]), 4, np.uint8)
    if y.ndim != 2 or y.shape[1] != reference.confirmation.shape[1]:
        raise ValueError('Query must retain training target alignment coordinates')
    x, y = validate_pair(x, y)
    margins = predictive_marginal(model, x)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'probabilities.npz', ids=np.asarray(labels),
        sites=margins['sites'], probabilities=margins['probabilities'], alphabet=np.array(list('ACGT')))
    scores = model.predict(x, y) if observed_target else None
    dump(out / 'predictions.json', dict(method='ROEF-DR', version=METHOD_VERSION,
        target_sites_0based=margins['sites'], samples=[dict(id=label, source_observed=int((x[i] < 4).sum()),
        scores={k:float(v[i]) for k,v in scores.items()} if scores else {}) for i,label in enumerate(labels)]))
    print('Saved', out / 'probabilities.npz')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name, func in [('fit', fit_command), ('predict', predict_command)]:
        p = sub.add_parser(name)
        p.add_argument('--data'); p.add_argument('--discovery'); p.add_argument('--confirmation')
        p.add_argument('--out', required=True); p.add_argument('--threads', type=int, default=1)
        if name == 'fit':
            p.add_argument('--metadata'); p.add_argument('--reliable')
        else:
            p.add_argument('--model', required=True)
        p.set_defaults(func=func)
    args = parser.parse_args()
    with threadpool_limits(args.threads):
        args.func(args)


if __name__ == '__main__': main()
