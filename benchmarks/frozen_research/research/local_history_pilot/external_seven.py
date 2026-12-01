"""Actual multi-tip external comparisons on the saved, identical DNA panels."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import StringIO
import argparse
import json
import re
import sys
import time
import numpy as np
from Bio import Phylo
from Bio.Phylo.BaseTree import Tree, Clade

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from external import run, write_fasta, IQ, ASTRAL, CASTER
from coherent import prepare_bank, score_candidates
from study import dump
from radiation_phylo.robust_backbone import gene_tree_masks


def topology_tree(path):
    # ASTRAL can emit nan branch estimates on very weak data. Bio.Phylo reads
    # these tokens as tip names; sanitize lengths while preserving topology.
    raw = Path(path).read_text()
    clean, replacements = re.subn(r':\s*[+-]?(?:nan|inf)(?=\s*[,);])', ':0.0', raw, flags=re.I)
    return Phylo.read(StringIO(clean), 'newick'), replacements


def one(folder):
    folder = Path(folder)
    dest = folder/'external_seven'
    if (dest/'result.json').exists():
        saved = json.loads((dest/'result.json').read_text())
        if 'IQTREE_ASTRAL_raw' in saved['scores']:
            return saved
        saved['times']['ASTRAL_raw'] = run([ASTRAL, '-t', '1', '-i', dest/'genes.treefile',
            '-o', dest/'astral_raw.nwk', '--seed', '1631104'], dest/'run_astral_raw')
        bank, _, _, _ = prepare_bank(cache=folder.parents[1]/'cache')
        labels = [f'P{i}' for i in range(7)]
        base = json.loads((folder/'result.json').read_text())
        masks = gene_tree_masks(Phylo.read(StringIO(base['truth_tree']), 'newick'), labels)
        truth = int(np.flatnonzero(((masks[None] & (1 << bank.topologies)) > 0).all(1))[0])
        parsed, replacements = topology_tree(dest/'astral_raw.nwk')
        pred = gene_tree_masks(parsed, labels)
        allowed = ((pred[None] & (1 << bank.topologies)) > 0).all(1)
        saved['scores']['IQTREE_ASTRAL_raw'] = score_candidates(allowed.astype(float), truth, bank, labels)
        saved.setdefault('nonfinite_lengths_for_topology_parsing', {})['IQTREE_ASTRAL_raw'] = replacements
        dump(dest/'result.json', saved)
        return saved
    dest.mkdir(exist_ok=True)
    start = time.perf_counter()
    with np.load(folder/'input.npz', allow_pickle=False) as z:
        chars = z['chars']
    labels = [f'P{i}' for i in range(7)]
    dna = dest/'dna'
    dna.mkdir(exist_ok=True)
    paths = []
    for i, x in enumerate(chars):
        path = dna/f'locus{i:03d}.fa'
        write_fasta(path, labels, x)
        paths.append(path)
    (dest/'fasta_list.txt').write_text('\n'.join(p.resolve().as_posix() for p in paths)+'\n')
    write_fasta(dest/'concat.fa', labels, np.concatenate(chars, axis=1))
    times = {}
    times['genes_fast'] = run([IQ, '-S', dna, '-m', 'JC', '--fast', '--keep-ident', '-T', '1',
        '--seed', '1631104', '--prefix', dest/'genes', '--quiet', '-redo'], dest/'run_genes')
    trees = list(Phylo.parse(dest/'genes.treefile', 'newick'))
    if len(trees) != len(chars):
        raise ArithmeticError('Gene tree/alignment order mismatch')
    stars, collapsed = 0, 0
    for j, (tree, x) in enumerate(zip(trees, chars)):
        informative = False
        for column in x.T:
            counts = np.bincount(column[column < 4], minlength=4)
            if (counts >= 2).sum() >= 2:
                informative = True
                break
        if not informative:
            trees[j] = Tree(root=Clade(clades=list(tree.get_terminals())), rooted=False)
            stars += 1
        else:
            before = len(tree.get_nonterminals())
            tree.collapse_all(lambda n: not n.is_terminal() and n.branch_length is not None and n.branch_length <= 1e-6)
            collapsed += before-len(tree.get_nonterminals())
    Phylo.write(trees, dest/'collapsed.nwk', 'newick')
    times['ASTRAL'] = run([ASTRAL, '-t', '1', '-i', dest/'collapsed.nwk', '-o', dest/'astral.nwk',
                          '--seed', '1631104'], dest/'run_astral')
    times['ASTRAL_raw'] = run([ASTRAL, '-t', '1', '-i', dest/'genes.treefile', '-o', dest/'astral_raw.nwk',
                          '--seed', '1631104'], dest/'run_astral_raw')
    times['CASTER'] = run([CASTER, '-t', '1', '-f', 'list', '-i', dest/'fasta_list.txt',
                          '-o', dest/'caster.nwk', '--seed', '1631104'], dest/'run_caster')
    times['concat_fast'] = run([IQ, '-s', dest/'concat.fa', '-m', 'JC', '--fast', '--keep-ident',
        '-T', '1', '--seed', '1631104', '--prefix', dest/'concat_fast', '--quiet', '-redo'], dest/'run_concat_fast')
    # Default tree search provides a stronger concatenation comparison.
    times['concat_search'] = run([IQ, '-s', dest/'concat.fa', '-m', 'JC', '--keep-ident',
        '-T', '1', '--seed', '1631104', '--prefix', dest/'concat_search', '--quiet', '-redo'], dest/'run_concat_search')
    bank, _, _, _ = prepare_bank(cache=folder.parents[1]/'cache')
    # All external computations are finished before the scoring reference is read.
    base = json.loads((folder/'result.json').read_text())
    masks = gene_tree_masks(Phylo.read(StringIO(base['truth_tree']), 'newick'), labels)
    truth = int(np.flatnonzero(((masks[None] & (1 << bank.topologies)) > 0).all(1))[0])
    scores, replaced_lengths = {}, {}
    for method, path in [('IQTREE_concat_fast', dest/'concat_fast.treefile'),
                         ('IQTREE_concat_search', dest/'concat_search.treefile'),
                         ('IQTREE_ASTRAL_collapsed', dest/'astral.nwk'),
                         ('IQTREE_ASTRAL_raw', dest/'astral_raw.nwk'), ('CASTER', dest/'caster.nwk')]:
        tree, replacements = topology_tree(path)
        replaced_lengths[method] = replacements
        pred = gene_tree_masks(tree, labels)
        allowed = ((pred[None] & (1 << bank.topologies)) > 0).all(1)
        if not allowed.any():
            raise ArithmeticError(f'No tree agrees with {method}')
        scores[method] = score_candidates(allowed.astype(float), truth, bank, labels)
    result = dict(scenario=base['scenario'], replicate=base['replicate'], seed=base['seed'],
                  scores=scores, times=times, seconds=time.perf_counter()-start,
                  collapsed_stars=stars, zero_edges_collapsed=collapsed,
                  substitution_model='JC; same generating substitution family as inference',
                  gene_search='IQ-TREE fast search; uninformative loci and zero edges collapsed',
                  concat_search='IQ-TREE default search, plus separately recorded fast search')
    result['nonfinite_lengths_for_topology_parsing'] = replaced_lengths
    dump(dest/'result.json', result)
    print(folder.name, {m: round(s['branch_accuracy'], 3) for m, s in scores.items()},
          'seconds', round(result['seconds'], 1), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results/coherent_history_2026-10-31')
    p.add_argument('--phase', default='validation')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--limit', type=int, default=9999)
    args = p.parse_args()
    folders = [f for f in sorted((ROOT/args.out/args.phase).glob('*.[0-9][0-9][0-9]'))
               if (f/'result.json').exists() and int(f.name.split('.')[-1]) < args.limit]
    rows, failures = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(one, f): f for f in folders}
        for job in as_completed(jobs):
            try:
                rows.append(job.result())
            except Exception as exc:
                failures.append(dict(folder=str(jobs[job]), error=str(exc)))
    dump(ROOT/args.out/args.phase/'external_seven_summary.json', dict(cases=rows, failures=failures))


if __name__ == '__main__':
    main()
