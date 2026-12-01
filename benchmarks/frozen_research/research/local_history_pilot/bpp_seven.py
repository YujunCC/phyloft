"""Small unknown-species-tree BPP comparison; two chains and mixing diagnostics."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import StringIO
import json
import re
import subprocess
import sys
import time
import numpy as np
from Bio import Phylo

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from coherent import prepare_bank, outgroup_distance, score_candidates
from study import dump
from radiation_phylo.migration_field import partial_patterns as pp
from radiation_phylo.robust_backbone import gene_tree_masks

OUT = ROOT/'results/coherent_history_2026-10-31'
EXE = ROOT/'tools/bpp/bpp-4.8.7-win-x86_64/bpp.exe'
SAMPLES = 12000


def ess(x):
    x = np.asarray(x, float)
    if x.var() < 1e-20:
        return float(len(x))
    x = x-x.mean()
    fft = np.fft.rfft(x, n=2*len(x))
    ac = np.fft.irfft(fft*np.conjugate(fft))[:len(x)]
    ac /= ac[0]
    # Initial positive sequence of paired autocorrelations.
    total = 0.
    for i in range(1, len(ac)-1, 2):
        pair = ac[i]+ac[i+1]
        if pair <= 0:
            break
        total += pair
    return float(len(x)/(1+2*total))


def one(folder):
    folder = Path(folder)
    dest = folder/'bpp_comparison'
    if (dest/'result.json').exists():
        return json.loads((dest/'result.json').read_text())
    with np.load(folder/'input.npz', allow_pickle=False) as z:
        chars = z['chars']
    bank, qs, _, _ = prepare_bank(cache=OUT/'cache')
    labels = [f'P{i}' for i in range(7)]
    lookup = {tuple(row): i for i, row in enumerate(bank.topologies)}
    distance = outgroup_distance(np.stack([pp.pattern_counts(chars[:, q]) for q in qs]))
    chains, runs = [], []
    starting = ['(((P0,P1),(P2,P3)),((P4,P5),P6));', '((((((P5,P3),P1),P4),P0),P2),P6);']
    for chain in range(2):
        work = dest/f'chain{chain}'
        work.mkdir(parents=True, exist_ok=True)
        lines = []
        letters = np.array(list('ACGTN'))
        for x in chars:
            lines.append(f'7 {x.shape[1]}')
            lines.extend(f'P{i}^P{i} '+''.join(row) for i, row in enumerate(letters[x]))
            lines.append('')
        (work/'sequences.phy').write_text('\n'.join(lines), encoding='ascii')
        (work/'imap.txt').write_text('\n'.join(f'P{i} P{i}' for i in range(7))+'\n')
        ctl = '\n'.join([f'seed = {1631160000+chain*999+int(folder.name.split(".")[-1])}',
            'seqfile = sequences.phy', 'Imapfile = imap.txt', 'jobname = analysis',
            'speciesdelimitation = 0', 'speciestree = 1 0.4 0.2 0.1', 'speciesmodelprior = 1',
            'species&tree = 7 '+' '.join(labels), ' 1 1 1 1 1 1 1', starting[chain],
            'usedata = 1', f'nloci = {len(chars)}', 'cleandata = 0',
            f'thetaprior = gamma 2 {6/distance}', f'tauprior = gamma 2 {4/distance}',
            'finetune = 1', 'print = 1 0 0 0', 'burnin = 5000', 'sampfreq = 2',
            f'nsample = {SAMPLES}', 'threads = 1', 'model = JC69', ''])
        (work/'run.ctl').write_text(ctl)
        if not (work/'finished.json').exists():
            start = time.perf_counter()
            with (work/'console.txt').open('wb') as f:
                run = subprocess.run([str(EXE), '--cfile', 'run.ctl'], cwd=work, input=b'',
                    stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW, timeout=600)
            record = dict(exit_code=run.returncode, seconds=time.perf_counter()-start)
            dump(work/'finished.json', record)
        else:
            record = json.loads((work/'finished.json').read_text())
        if record['exit_code'] != 0:
            raise RuntimeError(str(work/'console.txt'))
        runs.append(record)
        lines = (work/'analysis.mcmc.txt').read_text().splitlines()[-SAMPLES:]
        if len(lines) != SAMPLES:
            raise ArithmeticError('Incomplete BPP tree samples')
        ids = []
        for line in lines:
            tree = Phylo.read(StringIO(re.sub(r'\s*#[^:;,()]+', '', line)), 'newick')
            masks = gene_tree_masks(tree, labels)
            codes = np.where(masks == 1, 0, np.where(masks == 2, 1, 2))
            ids.append(lookup[tuple(codes)])
        chains.append(np.array(ids))
        print(folder.name, 'BPP chain', chain, 'seconds', round(record['seconds'], 1), flush=True)
    frequencies = np.array([np.bincount(c, minlength=len(bank.topologies))/len(c) for c in chains])
    mass = frequencies.mean(0)
    splits = sorted(set(bank.splits.ravel().tolist()))
    stats = []
    for split in splits:
        has = (bank.splits == split).any(1)
        indicators = np.array([has[c].astype(float) for c in chains])
        w = np.var(indicators, axis=1, ddof=1).mean()
        between = SAMPLES*np.var(indicators.mean(1), ddof=1)
        rh = float(np.sqrt(((SAMPLES-1)/SAMPLES*w+between/SAMPLES)/w)) if w > 0 else 1.
        stats.append(dict(split=split, mass=float(indicators.mean()), rhat=rh,
                          ess=[ess(x) for x in indicators]))
    base = json.loads((folder/'result.json').read_text())
    masks = gene_tree_masks(Phylo.read(StringIO(base['truth_tree']), 'newick'), labels)
    truth = int(np.flatnonzero(((masks[None] & (1 << bank.topologies)) > 0).all(1))[0])
    relevant = [r for r in stats if .05 < r['mass'] < .95]
    adequate = all(r['rhat'] < 1.05 and min(r['ess']) >= 100 for r in relevant)
    result = dict(scenario=base['scenario'], replicate=base['replicate'], phase=folder.parent.name,
        scores=dict(BPP_unrooted_MAP=score_candidates(mass, truth, bank, labels)), runs=runs,
        split_mixing=stats, adequate_split_mixing=adequate,
        chain_topology_total_variation=float(np.abs(frequencies[0]-frequencies[1]).sum()/2),
        prior='Gamma2 theta mean=d_out/3, root tau mean=d_out/2; all ancestral Ne free; tree topology unknown',
        scope='Eight-panel closest-model diagnostic; two finite chains, not a large accuracy benchmark')
    dump(dest/'result.json', result)
    return result


def main():
    folders = [OUT/'validation'/f'{n}.{i:03d}' for n in ('moderate', 'rapid', 'variable') for i in range(2)]
    folders += [OUT/'ample'/f'rapid.{i:03d}' for i in range(2)]
    dump(OUT/'bpp_protocol.json', dict(selection='First two panels per validation scenario and first two ample rapid panels, eight total',
        samples_per_chain=SAMPLES, chains=2, burnin=5000, sampling_frequency=2,
        starting_trees='Two fixed different trees; no truth supplied; unrooted MAP after marginalizing roots'))
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(one, f) for f in folders]
        rows = [j.result() for j in as_completed(jobs)]
    dump(OUT/'bpp_summary.json', dict(cases=rows))


if __name__ == '__main__':
    main()
