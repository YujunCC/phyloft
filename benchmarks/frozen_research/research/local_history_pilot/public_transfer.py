"""Chromosome-held-out Heliconius transfer check of the multi-tip local field."""
from pathlib import Path
from io import StringIO
import json
import sys
import time
import numpy as np
from scipy.special import logsumexp
from Bio import Phylo
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from coherent import AGES, CoherentLibrary, prepare_bank, infer_fields
from study import dump
from external import public as run_external
from radiation_phylo.migration_field import partial_patterns as pp
from radiation_phylo.robust_backbone import gene_tree_masks, tree_newick

OUT = ROOT/'results/coherent_history_2026-10-31'
SOURCE = ROOT/'results/local_history_pilot_2026-10-31/heliconius/input.npz'


def main():
    threadpool_limits(1)
    start = time.perf_counter()
    dest = OUT/'public_transfer'
    dest.mkdir(exist_ok=True)
    with np.load(SOURCE, allow_pickle=False) as z:
        chars, chromosome, taxa = z['chars'], z['chromosome'], z['taxa'].tolist()
    outgroup = taxa.index('Etal')
    order = [i for i in range(7) if i != outgroup]+[outgroup]
    chars, taxa = chars[:, order], [taxa[i] for i in order]
    train = np.flatnonzero(chromosome % 2 == 0)
    test_chromosomes = sorted(set(chromosome[chromosome % 2 == 1].tolist()))
    subsets = [train]+[np.flatnonzero(chromosome == c) for c in test_chromosomes]
    bank, qs, restrictions, charts = prepare_bank(cache=OUT/'cache')
    counts = np.stack([pp.pattern_counts(chars[:, q]) for q in qs])
    # The primary grid is unchanged from simulation confirmation. The extended
    # grid checks the much deeper empirical outgroup as a specified sensitivity.
    all_results = {}
    for label, roots in [('primary', (.8, 2., 5.)), ('deep_outgroup', (.8, 2., 5., 12.5, 32.))]:
        cache = dest/(label+'_fields.npz')
        if cache.exists():
            with np.load(cache, allow_pickle=False) as z:
                fields = z['fields']
        else:
            lib = CoherentLibrary(roots=roots, cache=OUT/'library')
            fields, meta = lib.fields(counts, train, subsets=subsets)
            np.savez_compressed(cache, fields=fields)
            dump(dest/(label+'_metadata.json'), meta)
        values = infer_fields(fields[0], restrictions, charts)
        np.savez_compressed(dest/(label+'_tree_scores.npz'), **values)
        best = {m: int(v.argmax()) for m, v in values.items()}
        all_results[label] = dict(roots=roots, trees={m: tree_newick(bank, i, taxa) for m, i in best.items()},
                                 best_indices=best)
        print(label, all_results[label]['trees'], flush=True)
    train_folder = dest/'train_external/heliconius'
    train_folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(train_folder/'input.npz', chars=chars[train], taxa=np.array(taxa))
    if not (train_folder/'external/result.json').exists():
        run_external(dest/'train_external')
    external = json.loads((train_folder/'external/result.json').read_text())
    method_trees = {f'{label}:{m}': t for label, r in all_results.items() for m, t in r['trees'].items()}
    method_trees.update({'external:'+k: v for k, v in external['trees'].items()})
    widths = np.diff(np.r_[0., (np.array(AGES)[1:]+np.array(AGES)[:-1])/2, 1.])
    prior = np.log(widths[:, None]*widths[None, :])
    prior[np.tril_indices(len(AGES), -1)] = -np.inf
    prior -= logsumexp(prior)
    checks = {}
    for grid in all_results:
        with np.load(dest/(grid+'_fields.npz'), allow_pickle=False) as z:
            fields = z['fields']
        rows = {}
        for method, tree in method_trees.items():
            masks = gene_tree_masks(Phylo.read(StringIO(tree), 'newick'), taxa)
            matches = np.flatnonzero(((masks[None] & (1 << bank.topologies)) > 0).all(1))
            per_chr = []
            for b in range(1, len(fields)):
                candidate_scores = []
                for t in matches:
                    value = 0.
                    for q, code in enumerate(restrictions[t]):
                        a = fields[0, :, q, :, :, code]+prior[None]
                        value += logsumexp(a+fields[b, :, q, :, :, code])-logsumexp(a)
                    candidate_scores.append(value/len(qs))
                per_chr.append(float(np.mean(candidate_scores)))
            rows[method] = dict(chromosome_scores=per_chr, mean_score=float(np.mean(per_chr)),
                                compatible_trees=len(matches))
        checks[grid] = rows
    dump(dest/'result.json', dict(taxa=taxa, outgroup='Etal', train_chromosomes=sorted(set(chromosome[train].tolist())),
         test_chromosomes=test_chromosomes, train_loci=len(train), test_loci=len(chars)-len(train),
         results=all_results, external_trees=external['trees'], heldout_checks=checks,
         score='1/20 composite sequence prediction; every history evaluated with the same training-fitted local field',
         scope='Empirical transfer and held-out fit, not historical recovery truth; each chromosome is one test block',
         seconds=time.perf_counter()-start))
    print('public transfer complete', time.perf_counter()-start, flush=True)


if __name__ == '__main__':
    main()
