"""Actually run existing IQ-TREE, ASTRAL and CASTER executables on saved inputs."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from io import StringIO
from itertools import combinations
import argparse
import json
import subprocess
import sys
import time
import numpy as np
from Bio import Phylo
from Bio.Phylo.BaseTree import Tree, Clade

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
from study import dump
IQ=ROOT/'tools/iqtree/iqtree-2.4.0-Windows/bin/iqtree2.exe'
ASTRAL=ROOT/'tools/aster/astral.exe'
CASTER=ROOT/'tools/aster/caster-site.exe'


def run(command,prefix):
    start=time.perf_counter()
    with prefix.with_suffix('.log').open('w',encoding='utf8') as f:
        r=subprocess.run(list(map(str,command)),stdout=f,stderr=subprocess.STDOUT,
                         creationflags=subprocess.CREATE_NO_WINDOW,timeout=180)
    row=dict(command=list(map(str,command)),exit_code=r.returncode,seconds=time.perf_counter()-start)
    dump(prefix.with_suffix('.command.json'),row)
    if r.returncode:raise RuntimeError(str(prefix.with_suffix('.log')))
    return row['seconds']


def write_fasta(path,labels,x):
    letters=np.array(list('ACGTN'))
    path.write_text(''.join('>'+n+'\n'+''.join(s)+'\n' for n,s in zip(labels,letters[x])),encoding='ascii')


def relationship(tree,labels):
    chosen=set(labels)
    sides=[]
    for node in tree.get_nonterminals():
        side={t.name for t in node.get_terminals()} & chosen
        if len(side)==2:sides.append(side)
    for side in sides:
        for k,pair in enumerate(({labels[0],labels[1]},{labels[0],labels[2]},{labels[1],labels[2]})):
            if side==pair or chosen-side==pair:return k
    return None


def one(folder):
    folder=Path(folder);dest=folder/'external'
    if (dest/'result.json').exists():
        saved=json.loads((dest/'result.json').read_text())
        if 'IQTREE_ASTRAL_collapsed' in saved['scores']:return saved
    dest.mkdir(parents=True,exist_ok=True);dna=dest/'dna';dna.mkdir(exist_ok=True)
    with np.load(folder/'input.npz',allow_pickle=False) as z:chars=z['chars']
    # The internal simulator stores unmutated sites as A; randomize nucleotide
    # labels jointly across tips at each position. This is an exact JC symmetry,
    # preserves every equality pattern, and supplies ordinary stationary base
    # composition to tools which reject a single observed alphabet state.
    if folder.parent.name!='stress':
        offset=np.random.default_rng(831104).integers(0,4,size=(len(chars),1,chars.shape[2]))
        chars=np.where(chars<4,(chars+offset)%4,4).astype(np.uint8)
    substitution='HKY' if folder.name.startswith('HKY_composition') else 'JC'
    labels=['A','B','C','O'];paths=[];ml_chars=[]
    all_dna=dest/'all_dna';all_dna.mkdir(exist_ok=True)
    for i,a in enumerate(chars):
        all_path=all_dna/f'locus{i:03d}.fa';write_fasta(all_path,labels,a);paths.append(all_path)
        # Entirely absent tips offer no four-tip topology. Omit this locus for
        # hard gene-tree estimation; linked likelihood still uses its partial calls.
        if (a<4).sum(1).min()<1:continue
        p=dna/f'locus{i:03d}.fa';write_fasta(p,labels,a);ml_chars.append(a)
    (dest/'fasta_list.txt').write_text('\n'.join(p.resolve().as_posix() for p in paths)+'\n')
    concat=dest/'concat.fa';write_fasta(concat,labels,np.concatenate(chars,axis=1))
    times={}
    prefix=dest/'genes'
    times['gene_ML']=run([IQ,'-S',dna,'-m',substitution,'--fast','--keep-ident','-T','1',
                         '--seed','831104','--prefix',prefix,'--quiet','-redo'],dest/'run_genes')
    times['ASTRAL']=run([ASTRAL,'-t','1','-i',dest/'genes.treefile','-o',dest/'astral.nwk',
                         '--seed','831104'],dest/'run_astral')
    trees=list(Phylo.parse(dest/'genes.treefile','newick'))
    if len(trees)!=len(ml_chars):raise ValueError('IQ-TREE locus ordering/number differs')
    # IQ-TREE returns arbitrary binary resolutions for zero internal edges.
    # Preserve these as unresolved before the stronger summary-tree comparison.
    from radiation_phylo.migration_field.full_quartet import PATTERNS
    from radiation_phylo.migration_field import partial_patterns as pp
    informative=np.array([len(set(p)-{4})==2 and sorted([sum(p==v) for v in set(p)-{4}])==[2,2]
                          for p in pp.PATTERNS_WITH_MISSING])
    unresolved=0
    for j,(tree,a) in enumerate(zip(trees,ml_chars)):
        c=pp.pattern_counts(a[None])[0]
        if c[informative].sum()==0:
            trees[j]=Tree(root=Clade(clades=list(tree.get_terminals())),rooted=False);unresolved+=1
        else:tree.collapse_all(lambda node:not node.is_terminal() and node.branch_length is not None and node.branch_length<=1e-6)
    Phylo.write(trees,dest/'collapsed.nwk','newick')
    times['ASTRAL_collapsed']=run([ASTRAL,'-t','1','-i',dest/'collapsed.nwk','-o',dest/'astral_collapsed.nwk',
                         '--seed','831104'],dest/'run_astral_collapsed')
    times['CASTER']=run([CASTER,'-t','1','-f','list','-i',dest/'fasta_list.txt',
                         '-o',dest/'caster.nwk','--seed','831104'],dest/'run_caster')
    times['concat_ML']=run([IQ,'-s',concat,'-m',substitution,'--fast','--keep-ident','-T','1',
                           '--seed','831104','--prefix',dest/'concat','--quiet','-redo'],dest/'run_concat')
    truth=json.loads((folder/'result.json').read_text())['truth']
    scores={}
    for name,path in [('IQTREE_concat',dest/'concat.treefile'),('IQTREE_ASTRAL',dest/'astral.nwk'),
                      ('IQTREE_ASTRAL_collapsed',dest/'astral_collapsed.nwk'),('CASTER',dest/'caster.nwk')]:
        code=relationship(Phylo.read(path,'newick'),labels)
        scores[name]=dict(best=code,correct=1/3 if code is None else float(code==truth))
    r=dict(folder=folder.name,truth=truth,scores=scores,times=times,used_loci=len(ml_chars),all_loci=len(chars),
           collapsed_uninformative_loci=unresolved,substitution_model=substitution)
    dump(dest/'result.json',r);print(folder.name,scores,flush=True);return r


def public(out):
    folder=out/'heliconius';dest=folder/'external';dest.mkdir(parents=True,exist_ok=True)
    dna=dest/'dna';dna.mkdir(exist_ok=True)
    with np.load(folder/'input.npz',allow_pickle=False) as z:chars=z['chars'];taxa=z['taxa'].tolist()
    paths=[]
    for i,a in enumerate(chars):
        p=dna/f'locus{i:03d}.fa';write_fasta(p,taxa,a);paths.append(p)
    (dest/'fasta_list.txt').write_text('\n'.join(p.resolve().as_posix() for p in paths)+'\n')
    write_fasta(dest/'concat.fa',taxa,np.concatenate(chars,axis=1))
    times={}
    # JC is matched to the prototype; GTR+G4 probes substitution-model sensitivity.
    for model,label in [('JC','jc'),('GTR+G4','gtr')]:
        times[label+'_genes']=run([IQ,'-S',dna,'-m',model,'--fast','--keep-ident','-T','1',
            '--seed','831104','--prefix',dest/(label+'_genes'),'--quiet'],dest/('run_'+label+'_genes'))
        times[label+'_ASTRAL']=run([ASTRAL,'-t','1','-i',dest/(label+'_genes.treefile'),
            '-o',dest/(label+'_astral.nwk'),'--seed','831104'],dest/('run_'+label+'_astral'))
        times[label+'_concat']=run([IQ,'-s',dest/'concat.fa','-m',model,'--fast','--keep-ident','-T','1',
            '--seed','831104','--prefix',dest/(label+'_concat'),'--quiet'],dest/('run_'+label+'_concat'))
    times['CASTER']=run([CASTER,'-t','1','-f','list','-i',dest/'fasta_list.txt',
                         '-o',dest/'caster.nwk','--seed','831104'],dest/'run_caster')
    trees={p.stem:p.read_text().strip() for p in dest.glob('*.nwk')}
    trees.update({p.stem:p.read_text().strip() for p in dest.glob('*concat.treefile')})
    dump(dest/'result.json',dict(taxa=taxa,loci=len(chars),times=times,trees=trees))


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/local_history_pilot_2026-10-31')
    p.add_argument('--phase',default='confirmation');p.add_argument('--per-scenario',type=int,default=30)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--public',action='store_true');a=p.parse_args()
    out=ROOT/a.out
    if a.public:public(out);return
    folders=sorted((out/a.phase).glob('*.[0-9][0-9][0-9]'))
    folders=[f for f in folders if int(f.name.split('.')[-1])<a.per_scenario]
    rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs={pool.submit(one,f):f for f in folders}
        for job in as_completed(jobs):
            try:rows.append(job.result())
            except Exception as e:failures.append(dict(folder=str(jobs[job]),error=str(e)))
    dump(out/a.phase/'external_summary.json',dict(cases=rows,failures=failures))


if __name__=='__main__':main()
