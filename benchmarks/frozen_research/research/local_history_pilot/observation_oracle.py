"""Replay identical DNA to expose the perfect-gene-topology observation gap."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import StringIO
import json
import sys
import numpy as np
from Bio import Phylo
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from coherent import generate, prepare_bank, score_candidates
from study import dump
from radiation_phylo.robust_backbone import gene_tree_masks

OUT = ROOT/'results/coherent_history_2026-10-31'


def one(folder):
    threadpool_limits(1)
    folder = Path(folder)
    path = folder/'observation_oracle.json'
    if path.exists():
        return json.loads(path.read_text())
    base = json.loads((folder/'result.json').read_text())
    record = {}
    chars, tree, history = generate(base['scenario'], base['seed'], genealogy_record=record)
    with np.load(folder/'input.npz', allow_pickle=False) as z:
        if not np.array_equal(chars, z['chars']):
            raise ArithmeticError('Genealogy recording changed the DNA or random stream')
    labels = [f'P{i}' for i in range(7)]
    bank, _, _, _ = prepare_bank(cache=OUT/'cache')
    lookup = {tuple(row): i for i, row in enumerate(bank.topologies)}
    ids = []
    for raw in record['trees']:
        gene = Phylo.read(StringIO(raw), 'newick')
        for tip in gene.get_terminals():
            old = int(tip.name[1:])
            tip.name = f'P{record["order"].index(old)}'
        masks = gene_tree_masks(gene, labels)
        codes = np.where(masks == 1, 0, np.where(masks == 2, 1, 2))
        ids.append(lookup[tuple(codes)])
    known = bank.topologies[ids]
    counts = np.stack([(known == t).sum(0) for t in range(3)], axis=1)
    b = np.array([0., .03, .1, .3, .6, 1.2, 2.4, 4.8, 9.6])
    other = np.exp(-b)/3
    own = 1-2*other
    local = np.stack([logsumexp(counts[None, :, t]*np.log(own[:, None])+
        (len(ids)-counts[None, :, t])*np.log(other[:, None]), axis=0)-np.log(len(b)) for t in range(3)], axis=1)
    choose = np.arange(len(bank.quartets))[None]
    scores = dict(perfect_gene_MSC=local[choose, bank.topologies].sum(1),
                  perfect_gene_ASTRAL_score=counts[choose, bank.topologies].sum(1))
    masks = gene_tree_masks(Phylo.read(StringIO(tree), 'newick'), labels)
    truth = int(np.flatnonzero(((masks[None] & (1 << bank.topologies)) > 0).all(1))[0])
    result = dict(scenario=base['scenario'], replicate=base['replicate'], seed=base['seed'], identical_DNA_verified=True,
        scores={m: score_candidates(v, truth, bank, labels) for m, v in scores.items()},
        scope='Privileged true gene topologies from the exact original simulations; observation diagnostic, not an estimator from DNA')
    dump(path, result)
    return result


def main():
    folders = sorted((OUT/'complete_confirmation').glob('*.[0-9][0-9][0-9]'))
    dump(OUT/'observation_oracle_protocol.json', dict(design='All180 fresh cases; exact replay must reproduce every DNA call before using recorded genealogies',
         question='How much relation recovery is lost between actual short DNA regions and perfectly observed gene topologies?',
         distinction='No claim that genealogy-oracle accuracy is achievable from the current DNA'))
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(one, f) for f in folders]
        rows = [j.result() for j in as_completed(jobs)]
    dump(OUT/'observation_oracle_summary.json', dict(cases=rows, means={n: {
        m: {k: float(np.mean([r['scores'][m][k] for r in rows if r['scenario'] == n]))
            for k in ('branch_accuracy', 'whole_tree')} for m in rows[0]['scores']}
        for n in sorted({r['scenario'] for r in rows})}))
    print('oracle complete', len(rows), flush=True)


if __name__ == '__main__':
    main()
