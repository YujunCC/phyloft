"""Frozen, matched-input external comparison of the existing global fast method."""
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
from io import StringIO
from itertools import product
from html import escape
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

import msprime
import networkx as nx
import numpy as np
import psutil
from Bio import Phylo
from threadpoolctl import threadpool_limits

from radiation_phylo.study_history import StudyConfig, fit_study, plain
from radiation_phylo.multiscale_contact import population_chart, history_record, restore_history, ContactEpoch
from radiation_phylo.coherent_history import canonical, nodes, leaves
from radiation_phylo.global_event_smc import Pulse, active_branches, network_graph
from radiation_phylo.study_history_cli import encode_dna
from radiation_phylo.integrated_study import collect_candidates
from radiation_phylo.partitioned_contact import PartitionedCountData
from radiation_phylo.study_history import SparseContactObjective
from radiation_phylo.population_contact_fit import select_regions
from network_parser import parse_network, contract, displayed_keys

ROOT = Path(__file__).resolve().parents[2]
if ROOT.name == 'source_snapshot':
    ROOT = ROOT.parent.parent.parent
OUT = Path(os.environ.get('RADIATION_FAST_COMPARE_OUT', str(ROOT/'results/fast_comparison_2026-11-05')))
IQ = ROOT/'tools/iqtree/iqtree-2.4.0-Windows/bin/iqtree2.exe'
ASTRAL = ROOT/'tools/aster/astral.exe'
CASTER = ROOT/'tools/aster/caster-site.exe'
JAVA = ROOT/'tools/java17/zulu17.68.203-ca-jre17.0.20.1-win_x64/bin/java.exe'
PN = ROOT/'tools/phylonet/PhyloNet-3.8.5.jar'
CFG = StudyConfig(max_contacts=2)
PRIMARY = ('CASTER', 'ASTRAL_raw', 'IQTREE_JC')
SCENARIOS = ('rapid_short', 'rapid_long', 'normal', 'rates_missing', 'HKY', 'terminal', 'ancestral', 'double')


def atomic_json(path,value):
    """Windows readers can briefly deny replacement; retry the committed rename."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.part')
    with temp.open('w',encoding='utf8') as stream:
        json.dump(plain(value),stream,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        stream.flush(); os.fsync(stream.fileno())
    for attempt in range(20):
        try: os.replace(temp,path); return
        except PermissionError:
            if attempt==19: raise
            time.sleep(.05+.02*attempt)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def design():
    return [dict(name=f'n{n}_{s}_r{r:02}', n=n, scenario=s, rep=r,
                 loci=192 if s == 'rapid_long' else 96,
                 bp=400 if s == 'rapid_long' else 160,
                 panel='primary' if s.startswith('rapid') else 'network' if s in ('terminal','ancestral','double') else 'stress',
                 network_panel=s in ('terminal','ancestral','double') or (s in ('rapid_short','normal') and r<2))
            for r in range(8) for s in SCENARIOS for n in (12,24)
            if r < (8 if s.startswith('rapid') else 4)]


def make_case(spec, folder):
    """Fresh random topologies/labels, stationary bases, two lineages per deme."""
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    if (folder/'input_ready.json').exists():
        if read(folder/'input_ready.json')['sha256'] != file_hash(folder/'input.npz'):
            raise RuntimeError('Prepared DNA changed')
        return
    n=spec['n']; scenario=spec['scenario']; rep=spec['rep']
    rng=np.random.default_rng(889731019 + n*100003 + SCENARIOS.index(scenario)*1009 + rep*7919)
    perm=rng.permutation(n-1).tolist(); current=list(perm); ages={i:0. for i in range(n)}
    rapid=scenario.startswith('rapid') or scenario in ('terminal','ancestral','double')
    low, high=(.035,.14) if rapid else (.25,.65)
    def merge(a,b):
        t=canonical((a,b)); ages[t]=max(ages[a],ages[b])+float(rng.uniform(low,high)); return t
    if rep%2==0:
        while len(current)>1:
            rng.shuffle(current); current=[merge(current[j],current[j+1]) if j+1<len(current) else current[j]
                                          for j in range(0,len(current),2)]
    else:
        while len(current)>1:
            a,b=sorted(rng.choice(len(current),2,replace=False),reverse=True)
            first=current.pop(int(a)); second=current.pop(int(b)); current.append(merge(first,second))
    ingroup=current[0]; tree=canonical((ingroup,n-1)); ages[tree]=ages[ingroup]+4.
    chart=population_chart(tree,[ages[t] for t in nodes(tree) if not isinstance(t,int)])
    parent={int(ch):int(p) for chs,p in zip(chart.children,chart.parents) for ch in chs}
    height={i:0. for i in range(n)}; height.update({int(p):float(t) for p,t in zip(chart.parents,chart.ages)})
    events=[]
    if scenario in ('terminal','double'):
        r,d=map(int,rng.choice(n-1,2,replace=False)); t=.24*min(height[parent[r]],height[parent[d]])
        events.append(Pulse(1<<r,1<<d,t,float(rng.uniform(.28,.46))))
    if scenario in ('ancestral','double'):
        candidates=[i for i,m in enumerate(chart.masks) if 1<m.bit_count()<=max(3,n//3) and not m&(1<<(n-1)) and i in parent]
        rng.shuffle(candidates)
        for r in candidates:
            t=height[r]+.42*(height[parent[r]]-height[r]); rm=chart.masks[r]
            donors=[i for i in active_branches(chart,t) if not chart.masks[i]&rm and not chart.masks[i]&(1<<(n-1))]
            if donors:
                d=int(rng.choice(donors)); events.append(Pulse(rm,chart.masks[d],t,float(rng.uniform(.28,.46)))); break
        else: raise RuntimeError('No legal ancestral contact')
    network_graph(chart,events)
    dem=msprime.Demography()
    for i in range(2*n-1): dem.add_population(name=f'p{i}',initial_size=.5)
    for children,t,p in zip(chart.children,chart.ages,chart.parents):
        dem.add_population_split(time=float(t),derived=[f'p{int(i)}' for i in children],ancestral=f'p{int(p)}')
    lookup={m:i for i,m in enumerate(chart.masks)}
    for e in events:
        dem.add_mass_migration(time=e.time,source=f'p{lookup[e.recipient_mask]}',dest=f'p{lookup[e.donor_mask]}',proportion=e.gamma)
    dem.sort_events(); arrays=[]; rates=[]
    frequencies=np.array([.4,.1,.1,.4]) if scenario=='HKY' else np.full(4,.25)
    model=msprime.HKY(kappa=4.,equilibrium_frequencies=frequencies) if scenario=='HKY' else msprime.JC69()
    for j in range(spec['loci']):
        ts=msprime.sim_ancestry(samples=[msprime.SampleSet(2,population=f'p{i}',ploidy=1) for i in range(n)],
            ploidy=1,demography=dem,sequence_length=spec['bp'],recombination_rate=0,random_seed=int(rng.integers(1,2**30)))
        sigma=.8 if scenario=='rates_missing' else .15
        rate=.014*np.exp(rng.normal(0,sigma)-sigma*sigma/2); rates.append(rate)
        mt=msprime.sim_mutations(ts,rate=rate,model=model,random_seed=int(rng.integers(1,2**30)))
        reference=rng.choice(list('ACGT'),spec['bp'],p=frequencies)
        for site in mt.sites(): reference[int(site.position)]=site.ancestral_state
        dna=encode_dna(np.array([list(s) for s in mt.alignments(reference_sequence=''.join(reference))]))
        if not np.all(dna<4): raise ArithmeticError('Invariant base reconstruction failed')
        if scenario=='rates_missing':
            dna[rng.random(dna.shape)<.18]=4
            # Entire missing locus/material observations, shared by all tools.
            dna[rng.random(len(dna))<.04]=4
        arrays.append(dna)
    target=folder/'input.npz'; temp=folder/'input.partial.npz'
    np.savez_compressed(temp,dna=np.array(arrays),ids=np.array([f'U{i}' for i in range(2*n)])); os.replace(temp,target)
    atomic_json(folder/'populations.json',{f'U{i}':f'p{i//2}' for i in range(2*n)})
    atomic_json(folder/'metadata.json',dict(**spec,outgroup=f'p{n-1}',outgroup_observations=[f'U{2*n-2}',f'U{2*n-1}'],
        gene_model='GTR+G4' if scenario=='HKY' else 'JC',topology_shape='balanced' if rep%2==0 else 'random_merger'))
    atomic_json(folder/'truth.json',dict(history=history_record(chart,tuple(ContactEpoch(e.time,((e.recipient_mask,e.donor_mask,e.gamma),)) for e in events)),
        n=n,events=len(events),rates=rates))
    atomic_json(folder/'input_ready.json',dict(sha256=file_hash(target),spec=spec))


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'protocol.json').exists():
        paths=list((ROOT/'src/radiation_phylo').rglob('*.py')) + [p for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.md')]
        paths += [ROOT/'tests/test_fast_comparison.py',ROOT/'pyproject.toml']
        paths=[p for p in paths if p.exists()]
        protocol=dict(created=time.strftime('%Y-%m-%d %H:%M:%S'),cases=design(),independent_datasets=80,
            primary_datasets=32,configuration=asdict(CFG),primary_controls=PRIMARY,
            primary_metric='Unrooted population split F1 of full-data no-event fast backbone on rapid pure-tree panel',
            superiority_rule='All three primary gains >=0.02, paired stratified bootstrap lower bound >0, Holm p<.05, >=95% success; stronger auxiliary controls reported',
            primary_statistics='20000 stratum-paired bootstrap; 100000 paired sign flips; 3-way Holm',
            root='Known outgroup available to all; root-independent primary evaluation',
            phyloNet=dict(restarts=10,failures=500,kept=5,caps=[0,1,2],seconds_per_cap=1200),
            sources={str(p.relative_to(ROOT)):file_hash(p) for p in paths},
            tools={str(p.relative_to(ROOT)):file_hash(p) for p in (IQ,ASTRAL,CASTER,JAVA,PN)},
            truth_access='DNA estimation outputs committed before separate evaluation reads truth',
            guide='None: no ROEF; no joint SMC; no supplied classification or topology',
            cpu='At most two concurrent single-thread jobs; Java heap capped 2 GB')
        for p in paths:
            dest=OUT/'source_snapshot'/p.relative_to(ROOT); dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(p,dest)
        shutil.copyfile(Path(__file__).with_name('PROTOCOL.md'),OUT/'PROTOCOL.md')
        atomic_json(OUT/'protocol.json',protocol)
    verify(inputs=False)
    for i,spec in enumerate(read(OUT/'protocol.json')['cases']):
        make_case(spec,OUT/'cases'/spec['name'])
        atomic_json(OUT/'STATUS.json',dict(status='preparing',datasets_ready=i+1,total_datasets=80,updated=time.strftime('%Y-%m-%d %H:%M:%S')))
    atomic_json(OUT/'input_hashes.json',{p.parent.name:file_hash(p) for p in (OUT/'cases').glob('*/input.npz')})
    previous=ROOT/'results/final_integration_2026-11-04/input_hashes.json'
    if previous.exists() and set(read(previous).values()) & set(read(OUT/'input_hashes.json').values()):
        raise RuntimeError('Confirmation DNA reused')
    frozen=OUT/'source_snapshot/research/fast_comparison/background.py'
    def q(s): return "'"+str(s).replace("'","''")+"'"
    resume=f"$env:RADIATION_FAST_COMPARE_OUT = {q(OUT)}\n$env:PYTHONPATH = {q(OUT/'source_snapshot/src')}\n& {q(sys.executable)} {q(frozen)} launch --workers 2\n"
    (OUT/'resume.ps1').write_text(resume,encoding='utf8')
    summarize(); atomic_json(OUT/'STATUS.json',dict(status='prepared',total_datasets=80))
    print('PREPARED',OUT,flush=True)


def verify(inputs=True):
    protocol=read(OUT/'protocol.json')
    for rel,h in protocol['sources'].items():
        if file_hash(OUT/'source_snapshot'/rel)!=h: raise RuntimeError('Frozen source changed: '+rel)
    for rel,h in protocol['tools'].items():
        if file_hash(ROOT/rel)!=h: raise RuntimeError('External binary changed: '+rel)
    if inputs:
        for name,h in read(OUT/'input_hashes.json').items():
            if file_hash(OUT/'cases'/name/'input.npz')!=h: raise RuntimeError('DNA changed: '+name)


def input_data(folder):
    with np.load(folder/'input.npz') as z: dna=z['dna']; ids=z['ids'].astype(str).tolist()
    return dna,ids,read(folder/'populations.json'),read(folder/'metadata.json')


def as_population_record(row):
    answer=dict(row); answer['history']=row.get('population_history',row['history']); answer.pop('population_history',None)
    return answer


def fast_job(folder):
    dna,ids,mapping,meta=input_data(folder); work=folder/'fast_native'; result_path=work/'result.json'
    start=time.perf_counter()
    result=read(result_path) if result_path.exists() else fit_study([(a,) for a in dna],ids=ids,
        population_ids=[mapping[i] for i in ids],rate_groups=[(0,)]*len(dna),out=work,config=CFG,progress=print)
    records=collect_candidates(result,work,limit=100000)
    def events(r): return sum(len(e['routes']) for e in r['history'].get('contacts',[]))
    caps={str(h):max([r for r in records if events(r)<=h],key=lambda r:r['score']) for h in (0,1,2)}
    atomic_json(folder/'fast.prediction.json',dict(backbone=as_population_record(result['backbone']),
        native=as_population_record(result['selected']),caps=caps,seconds=result['seconds'],
        invocation_seconds=time.perf_counter()-start,roef_used=result['roef_used'],
        quadrature_audit=result['numerical_audit'],population_labels=result['population_labels'],
        candidate_counts={str(h):sum(events(r)==h for r in records) for h in (0,1,2)}))


def fast_cv_job(folder):
    dna,ids,mapping,meta=input_data(folder); start=time.perf_counter(); rng=np.random.default_rng(611297)
    order=rng.permutation(len(dna)); a=int(.75*len(dna)); train=order[:a]; val=order[a:]
    work=folder/'fast_cv'; path=work/'result.json'
    result=read(path) if path.exists() else fit_study([(dna[j],) for j in train],ids=ids,
        population_ids=[mapping[i] for i in ids],rate_groups=[(0,)]*len(train),out=work,config=CFG,progress=print)
    validation_start=time.perf_counter()
    records=collect_candidates(result,work,limit=12)
    data=PartitionedCountData.from_partitions([(dna[j],) for j in val],rate_groups=[(0,)]*len(val))
    objective=SparseContactObjective(data,np.array(result['observation_to_population']),quadrature=CFG.audit_quadrature)
    scores=[]; complexity=[]
    for row in records:
        c,e=restore_history(row['history']); scores.append(objective.score(c,e,np.array(row['rates']),np.array(row['sigmas']),pointwise=True))
        complexity.append(sum(len(x.routes) for x in e))
    selected,selection=select_regions(np.array(scores),complexity)
    atomic_json(folder/'fast_cv.prediction.json',dict(native=records[selected],seconds=result['seconds']+time.perf_counter()-validation_start,
        selection=selection,selected=selected,train=train,validation=val,candidates=records,scores=scores,roef_used=False))


def run_process(command,folder,prefix,timeout):
    saved=folder/(prefix+'.command.json')
    if saved.exists() and read(saved)['status']=='success': return read(saved)
    start=time.perf_counter(); peak=0.; command=list(map(str,command))
    with (folder/(prefix+'.log')).open('w',encoding='utf8') as log:
        process=subprocess.Popen(command,cwd=folder,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW)
        status='running'
        while process.poll() is None:
            try:
                p=psutil.Process(process.pid); rss=sum(x.memory_info().rss for x in [p]+p.children(recursive=True) if x.is_running())
                peak=max(peak,rss)
            except (psutil.NoSuchProcess,psutil.AccessDenied): pass
            if time.perf_counter()-start>timeout:
                try:
                    p=psutil.Process(process.pid)
                    for child in p.children(recursive=True): child.kill()
                    p.kill()
                except psutil.NoSuchProcess: pass
                status='timeout'; break
            time.sleep(.1)
        if status!='timeout': status='success' if process.returncode==0 else 'failed'
    result=dict(status=status,returncode=process.poll(),seconds=time.perf_counter()-start,peak_rss_gb=peak/1024**3,command=command)
    atomic_json(saved,result)
    return result


def checked(command,work,prefix,timeout=900):
    result=run_process(command,work,prefix,timeout)
    if result['status']!='success': raise RuntimeError(str(work/(prefix+'.command.json'))+': '+result['status'])
    return result


def write_fasta(path,ids,dna):
    alphabet=np.array(list('ACGTN'))
    Path(path).write_text(''.join('>'+name+'\n'+''.join(alphabet[row])+'\n' for name,row in zip(ids,dna)),encoding='ascii')


def observed_locus_input(work,j,ids,dna):
    """ML programs reject all-N rows; omit only observations absent at this locus."""
    present=np.any(dna<4,axis=1)
    if present.all(): return work/'genes'/f'g{j:03}.fa',ids
    directory=work/'genes_observed'; directory.mkdir(exist_ok=True)
    path=directory/f'g{j:03}.fa'; labels=[name for name,keep in zip(ids,present) if keep]
    if len(labels)<4: raise ValueError('Fewer than four observed lineages at locus '+str(j))
    write_fasta(path,labels,dna[present])
    return path,labels


def tree_text(tree):
    buf=StringIO(); Phylo.write(tree,buf,'newick'); return buf.getvalue().strip()


def inputs_job(folder):
    dna,ids,mapping,meta=input_data(folder); work=folder/'external'; work.mkdir(exist_ok=True)
    start=time.perf_counter(); gene_dir=work/'genes'; gene_dir.mkdir(exist_ok=True)
    paths=[]
    for j,a in enumerate(dna):
        path=gene_dir/f'g{j:03}.fa'; write_fasta(path,ids,a); paths.append(path)
    write_fasta(work/'concat.fa',ids,np.concatenate(dna,axis=1))
    (work/'fasta_list.txt').write_text('\n'.join(p.resolve().as_posix() for p in paths)+'\n',encoding='ascii')
    (work/'mapping.txt').write_text(''.join(f'{i} {mapping[i]}\n' for i in ids),encoding='ascii')
    atomic_json(work/'inputs.json',dict(seconds=time.perf_counter()-start,loci=len(dna),observations=len(ids)))


def genes_job(folder):
    dna,ids,mapping,meta=input_data(folder); work=folder/'external'; genes=[]; collapsed=[]; rooted=[]
    times=[]; root_fallbacks=0; collapsed_edges=0; omitted_outgroup_loci=0; empty_observations=0
    for j in range(len(dna)):
        path,observed=observed_locus_input(work,j,ids,dna[j])
        # Individual locus checkpoints survive interruption and are reused.
        command=[IQ,'-s',path,'-m',meta['gene_model'],'-nt','1','-seed',882301+j,'-keep-ident','-quiet','-redo']
        result=checked(command,work,f'gene_{j:03}',120); times.append(result)
        t=Phylo.read(str(path)+'.treefile','newick')
        found={x.name for x in t.get_terminals()}
        absent=set(ids)-found
        if found!=set(observed) or any(np.any(dna[j,ids.index(name)]<4) for name in absent):
            raise ValueError('Gene tree dropped an observed sequence or changed labels')
        empty_observations+=len(absent)
        genes.append(tree_text(t)); weak=Phylo.read(StringIO(genes[-1]),'newick')
        weak_nodes=[node for node in weak.get_nonterminals() if node is not weak.root and node.branch_length is not None and node.branch_length<=1e-6]
        collapsed_edges+=len(weak_nodes)
        weak.collapse_all(lambda node:node is not weak.root and node.branch_length is not None and node.branch_length<=1e-6)
        collapsed.append(tree_text(weak))
        outgroup=[x for x in t.get_terminals() if x.name in meta['outgroup_observations']]
        if not outgroup:
            omitted_outgroup_loci+=1
            continue
        ancestor=t.common_ancestor(outgroup)
        if set(x.name for x in ancestor.get_terminals())==set(meta['outgroup_observations']): t.root_with_outgroup(outgroup)
        else: t.root_with_outgroup(outgroup[0]); root_fallbacks+=1
        rooted.append(tree_text(t))
        if (j+1)%24==0: print('GENES',j+1,'/',len(dna),flush=True)
    for name,texts in [('genes.nwk',genes),('genes_collapsed.nwk',collapsed),('genes_rooted.nwk',rooted)]:
        (work/name).write_text('\n'.join(texts)+'\n',encoding='ascii')
    atomic_json(work/'gene_manifest.json',dict(seconds=sum(t['seconds'] for t in times),loci=len(genes),
        peak_rss_gb=max(t['peak_rss_gb'] for t in times),root_fallbacks=root_fallbacks,collapsed_edges=collapsed_edges,
        omitted_outgroup_loci=omitted_outgroup_loci,empty_observations=empty_observations))


def external_tree_job(folder,method):
    dna,ids,mapping,meta=input_data(folder); work=folder/'external'
    preprocessing=read(work/'inputs.json')['seconds']; extra=0.
    if method=='caster':
        path=work/'caster.nwk'; command=[CASTER,'-i',work/'fasta_list.txt','-f','list','-a',work/'mapping.txt',
            '-o',path,'-t','1','-R','--seed','882387','--root',meta['outgroup']]
    elif method=='astral':
        results={}; manifest=read(work/'gene_manifest.json')
        for label,source in [('raw','genes.nwk'),('collapsed','genes_collapsed.nwk')]:
            path=work/f'astral_{label}.nwk'
            command=[ASTRAL,'-i',work/source,'-a',work/'mapping.txt','-o',path,'-t','1','-R',
                '--seed','882387','--root',meta['outgroup'],'--genelength',str(dna.shape[2])]
            state=checked(command,work,'astral_'+label)
            state.update(tree=path.read_text().strip(),total_seconds=preprocessing+manifest['seconds']+state['seconds'],
                peak_rss_gb=max(state['peak_rss_gb'],manifest['peak_rss_gb']))
            results[label]=state
        atomic_json(folder/'astral.prediction.json',results); return
    else:
        model='JC' if method=='iqtree_jc' else 'GTR+G4'; prefix=work/method; path=Path(str(prefix)+'.treefile')
        command=[IQ,'-s',work/'concat.fa','-m',model,'--prefix',prefix,'-nt','1','-seed','882387','-keep-ident','-quiet','-redo']
    state=checked(command,work,method)
    state.update(tree=path.read_text().strip(),total_seconds=preprocessing+extra+state['seconds'])
    atomic_json(folder/(method+'.prediction.json'),state)


def phylonet_job(folder,cap):
    dna,ids,mapping,meta=input_data(folder); work=folder/'external'; target=work/f'pn_h{cap}'; target.mkdir(exist_ok=True)
    genes=(work/'genes_rooted.nwk').read_text(encoding='ascii').splitlines()
    # Same allele map as ASTRAL and CASTER; no species tree supplied.
    pops=list(dict.fromkeys(mapping.values()))
    alleles=';'.join(p+':'+','.join(i for i in ids if mapping[i]==p) for p in pops)
    text='#NEXUS\nBEGIN TREES;\n'+''.join(f'Tree g{i} = {g}\n' for i,g in enumerate(genes))+'END;\nBEGIN PHYLONET;\n'
    text+=f'InferNetwork_MPL (g0-g{len(genes)-1}) {cap} -a <{alleles}> -x 10 -n 5 -m 500 -pl 1 -rs 882387;\nEND;\n'
    path=target/'input.nex'; path.write_text(text,encoding='ascii')
    state=run_process([JAVA,'-Xmx2g','-jar',PN,path],target,'phylonet',1200)
    log=(target/'phylonet.log').read_text(encoding='utf8',errors='replace')
    found=re.findall(r'^\s*(\([^\n]+;)\s*$',log,re.M)
    if state['status']=='success' and not found:
        state['status']='invalid_output'; state['error']='No extended Newick network returned'
    if found:
        state['network']=found[0]
        # Do not silently accept missing/misspelled populations.
        graph=parse_network(re.sub(r'\bp(\d+)\b',lambda m:'U'+m.group(1),found[0]))
        expected={str(i) for i in range(meta['n'])}
        actual={d['label'] for v,d in graph.nodes(data=True) if graph.out_degree(v)==0}
        if actual!=expected: raise ValueError('PhyloNet population labels differ: '+str(actual))
    manifest=read(work/'gene_manifest.json')
    state.update(total_seconds=read(work/'inputs.json')['seconds']+manifest['seconds']+state['seconds'],
                 peak_rss_gb=max(state['peak_rss_gb'],manifest['peak_rss_gb']))
    atomic_json(folder/f'phylonet_h{cap}.prediction.json',state)
    if state['status']!='success': raise RuntimeError('PhyloNet '+state['status'])


def job(name,method):
    folder=OUT/'cases'/name; target=folder/f'{method}.DONE.json'
    if target.exists() and read(target)['status']=='success': return read(target)
    start=time.perf_counter()
    try:
        if method=='inputs': inputs_job(folder)
        elif method=='fast': fast_job(folder)
        elif method=='fast_cv': fast_cv_job(folder)
        elif method=='genes': genes_job(folder)
        elif method.startswith('phylonet_h'): phylonet_job(folder,int(method[-1]))
        else: external_tree_job(folder,method)
        state=dict(status='success',case=name,method=method,seconds=time.perf_counter()-start)
    except Exception:
        state=dict(status='failed',case=name,method=method,seconds=time.perf_counter()-start,error=traceback.format_exc())
    atomic_json(target,state); print(json.dumps(state),flush=True); return state


def history_graph(record):
    c,epochs=restore_history(record)
    g=network_graph(c,[Pulse(r,d,e.time,x) for e in epochs for r,d,x in e.routes if x>1e-8])
    for v in g: g.nodes[v]['label']=str(g.nodes[v]['leaf']) if g.nodes[v].get('leaf') is not None else '*'
    return contract(g)


def split_key(group,all_labels):
    a=frozenset(group); b=frozenset(all_labels)-a
    if min(len(a),len(b))<2: return None
    return tuple(sorted(a)) if (len(a),tuple(sorted(a)))<=(len(b),tuple(sorted(b))) else tuple(sorted(b))


def graph_splits(g):
    labels={d['label'] for v,d in g.nodes(data=True) if g.out_degree(v)==0 and d['label']!='*'}
    answer=set()
    for v in g:
        group={g.nodes[x]['label'] for x in nx.descendants(g,v)|{v} if g.out_degree(x)==0 and g.nodes[x]['label']!='*'}
        key=split_key(group,labels)
        if key is not None: answer.add(key)
    return frozenset(answer)


def newick_splits(text,n,observation_projection=None):
    # Some ASTRAL length estimates are nonfinite; topology remains usable.
    text=re.sub(r':(?:-?nan|-?inf)(?=[,);\[])',':0',text,flags=re.I)
    tree=Phylo.read(StringIO(text),'newick')
    if observation_projection is not None:
        wanted={f'U{2*i+observation_projection}' for i in range(n)}
        if not wanted<={v.name for v in tree.get_terminals()}: raise ValueError('Observation projection incomplete')
        for leaf in list(tree.get_terminals()):
            if leaf.name not in wanted: tree.prune(leaf)
        for leaf in tree.get_terminals(): leaf.name='p'+str(int(leaf.name[1:])//2)
    expected={f'p{i}' for i in range(n)}; found={v.name for v in tree.get_terminals()}
    if found!=expected or len(tree.get_terminals())!=n: raise ValueError('Population coverage differs: '+str(found))
    answer=set(); labels=set(map(str,range(n)))
    for node in tree.find_clades():
        key=split_key({x.name[1:] for x in node.get_terminals()},labels)
        if key is not None: answer.add(key)
    return frozenset(answer)


def tree_metrics(found,wanted):
    tp=len(found&wanted); f1=2*tp/max(len(found)+len(wanted),1)
    return dict(split_f1=f1,split_recall=tp/max(len(wanted),1),
        normalized_rf=(len(found-wanted)+len(wanted-found))/max(len(found)+len(wanted),1),
        exact_tree=found==wanted,predicted_splits=len(found))


def displayed_unrooted(g):
    hybrids=[v for v in g if g.in_degree(v)>1]; result=set()
    for keep in product(*[list(g.predecessors(v)) for v in hybrids]):
        t=g.copy()
        for v,p in zip(hybrids,keep): t.remove_edges_from((q,v) for q in list(t.predecessors(v)) if q!=p)
        result.add(graph_splits(t))
    return frozenset(result)


def major_endpoints(g):
    """Endpoint sets on the backbone retaining each larger-inheritance edge."""
    t=g.copy(); pulse_edges=[]
    for v in g:
        if g.in_degree(v)<=1: continue
        parents=list(g.predecessors(v)); values=[]
        for p in parents:
            edge=g[p][v]; value=edge.get('gamma',edge.get('inheritance')); values.append(value)
        if len(parents)!=2: return None
        if values[0] is None and values[1] is not None: values[0]=1-values[1]
        if values[1] is None and values[0] is not None: values[1]=1-values[0]
        if any(x is None for x in values): return None
        minor=parents[int(np.argmin(values))]; t.remove_edge(minor,v); pulse_edges.append((minor,v))
    def descendants(v):
        return frozenset(t.nodes[x]['label'] for x in nx.descendants(t,v)|{v} if t.out_degree(x)==0 and t.nodes[x]['label']!='*')
    return {(descendants(v),descendants(p)) for p,v in pulse_edges}


def network_metrics(g,target):
    own=major_endpoints(g); wanted=major_endpoints(target)
    result=dict(exact_network=nx.is_isomorphic(g,target,node_match=lambda a,b:a['label']==b['label']),
        exact_rooted_displayed=displayed_keys(g)==displayed_keys(target),
        exact_unrooted_displayed=displayed_unrooted(g)==displayed_unrooted(target),
        events=sum(g.in_degree(v)>1 for v in g))
    if own is not None and wanted is not None:
        unordered=lambda a:{frozenset(pair) for pair in a}
        result.update(endpoint_recall=len(own&wanted)/max(len(wanted),1),
            endpoint_precision=len(own&wanted)/max(len(own),1),
            undirected_endpoint_recall=len(unordered(own)&unordered(wanted))/max(len(wanted),1))
    return result


def evaluate_case(folder):
    # Called separately by the supervisor only after prediction files exist.
    truth=read(folder/'truth.json'); meta=read(folder/'metadata.json'); target=history_graph(truth['history'])
    c,_=restore_history(truth['history']); wanted=graph_splits(history_graph(history_record(c))); rows=[]
    base=dict(case=folder.name,scenario=meta['scenario'],n=meta['n'],rep=meta['rep'],panel=meta['panel'],true_events=truth['events'])
    def add(method,**kwargs): rows.append(dict(**base,method=method,**kwargs))
    def successful(method):
        p=folder/f'{method}.DONE.json'
        return p.exists() and read(p)['status']=='success'
    if successful('fast'):
        r=read(folder/'fast.prediction.json')
        for label,record in [('fast_backbone',r['backbone']),('fast_native',r['native'])]+[(f'fast_cap{h}',row) for h,row in r['caps'].items()]:
            graph=history_graph(record['history']); cc,_=restore_history(record['history'])
            add(label,**tree_metrics(graph_splits(history_graph(history_record(cc))),wanted),**network_metrics(graph,target),seconds=r['seconds'])
    if successful('fast_cv'):
        r=read(folder/'fast_cv.prediction.json'); cc,_=restore_history(r['native']['history']); g=history_graph(r['native']['history'])
        add('fast_cv',**tree_metrics(graph_splits(history_graph(history_record(cc))),wanted),**network_metrics(g,target),seconds=r['seconds'])
    for method,label in [('caster','CASTER'),('iqtree_jc','IQTREE_JC'),('iqtree_gtr','IQTREE_GTR')]:
        if not successful(method): continue
        row=read(folder/f'{method}.prediction.json'); projection=0 if method.startswith('iqtree') else None
        metrics=tree_metrics(newick_splits(row['tree'],meta['n'],projection),wanted)
        if projection is not None: metrics['second_projection_f1']=tree_metrics(newick_splits(row['tree'],meta['n'],1),wanted)['split_f1']
        add(label,**metrics,seconds=row['total_seconds'])
    if successful('astral'):
        for label,row in read(folder/'astral.prediction.json').items():
            add('ASTRAL_'+label,**tree_metrics(newick_splits(row['tree'],meta['n']),wanted),seconds=row['total_seconds'])
    for cap in (0,1,2):
        if not successful(f'phylonet_h{cap}'): continue
        row=read(folder/f'phylonet_h{cap}.prediction.json')
        graph=parse_network(re.sub(r'\bp(\d+)\b',lambda m:'U'+m.group(1),row['network']))
        metrics=network_metrics(graph,target)
        if cap==0: metrics.update(tree_metrics(graph_splits(graph),wanted))
        add(f'PhyloNet_h{cap}',**metrics,seconds=row['total_seconds'])
    return rows


def paired_comparisons(rows):
    chosen=[r for r in rows if r['panel']=='primary']; by={(r['case'],r['method']):r for r in chosen}; answer=[]
    for method in (*PRIMARY,'ASTRAL_collapsed','IQTREE_GTR','PhyloNet_h0'):
        cases=sorted({r['case'] for r in chosen if (r['case'],'fast_backbone') in by and (r['case'],method) in by})
        if not cases: continue
        differences=np.array([by[c,'fast_backbone']['split_f1']-by[c,method]['split_f1'] for c in cases])
        strata={}
        for i,c in enumerate(cases): strata.setdefault((by[c,method]['n'],by[c,method]['scenario']),[]).append(i)
        rng=np.random.default_rng(761903); means=np.zeros(20000)
        for ix in strata.values(): means+=rng.choice(differences[ix],(20000,len(ix)),replace=True).sum(1)/len(cases)
        statistic=abs(differences.sum()); exceed=0
        for j in range(100):
            null=(rng.choice([-1,1],(1000,len(cases)))*differences).sum(1)
            exceed+=int(np.sum(abs(null)>=statistic-1e-12))
        answer.append(dict(control=method,datasets=len(cases),expected=32,mean_gain=float(differences.mean()),
            interval95=np.quantile(means,[.025,.975]),p=(exceed+1)/100001.,
            wins=int(np.sum(differences>1e-10)),ties=int(np.sum(abs(differences)<=1e-10)),losses=int(np.sum(differences< -1e-10))))
    tests=sorted([r for r in answer if r['control'] in PRIMARY],key=lambda r:r['p']); running=0.
    for j,row in enumerate(tests): running=max(running,min(1.,row['p']*(len(tests)-j))); row['holm_p']=running
    return plain(answer)


def summarize():
    statuses=[]; rows=[]; errors=[]
    for spec in read(OUT/'protocol.json')['cases']:
        folder=OUT/'cases'/spec['name']
        statuses.extend(read(p) for p in folder.glob('*.DONE.json'))
        if not (folder/'truth.json').exists(): continue
        # Reuse unchanged per-case evaluation to keep frequent reports cheap.
        fingerprint={p.name:file_hash(p) for p in folder.glob('*.prediction.json')}
        fingerprint.update({p.name:file_hash(p) for p in folder.glob('*.DONE.json')})
        cache=folder/'evaluation.json'
        if cache.exists() and read(cache).get('fingerprint')==fingerprint:
            value=read(cache); rows.extend(value['rows']); errors.extend(value.get('errors',[])); continue
        try: result=evaluate_case(folder); local_errors=[]
        except Exception: result=[]; local_errors=[dict(case=spec['name'],error=traceback.format_exc())]
        atomic_json(cache,dict(fingerprint=fingerprint,rows=result,errors=local_errors)); rows.extend(result); errors.extend(local_errors)
    primary_fingerprint=sha256(json.dumps([(r['case'],r['method'],r.get('split_f1')) for r in rows if r['panel']=='primary'],sort_keys=True).encode()).hexdigest()
    previous=read(OUT/'comparison.json') if (OUT/'comparison.json').exists() else {}
    pairs=previous['paired'] if previous.get('primary_fingerprint')==primary_fingerprint else paired_comparisons(rows)
    summaries=[]
    for panel in ('primary','stress','network'):
        for method in sorted({r['method'] for r in rows}):
            group=[r for r in rows if r['panel']==panel and r['method']==method]
            if not group: continue
            subset=method in ('fast_cv','PhyloNet_h1','PhyloNet_h2')
            expected=sum(c['panel']==panel and (not subset or c['network_panel']) for c in read(OUT/'protocol.json')['cases'])
            s=dict(panel=panel,method=method,datasets=len(group),planned_datasets=expected,
                   median_seconds=float(np.median([r['seconds'] for r in group])))
            for key in ('split_f1','exact_tree','exact_network','exact_unrooted_displayed','endpoint_recall','undirected_endpoint_recall'):
                values=[r[key] for r in group if key in r]
                if values:
                    s[key]=float(np.mean(values))
                    if key=='split_f1': s['failure_zero_planned_mean']=float(np.sum(values)/max(expected,1))
            eventrows=[r for r in group if 'events' in r]
            if eventrows: s['returned_event_fraction']=float(np.mean([r['events']>0 for r in eventrows]))
            summaries.append(s)
    complete_primary=len(pairs)>=3 and all(next((r['datasets'] for r in pairs if r['control']==m),0)==32 for m in PRIMARY)
    meets=complete_primary and all(r['mean_gain']>=.02 and r['interval95'][0]>0 and r.get('holm_p',1)<.05 for r in pairs if r['control'] in PRIMARY)
    conclusion='主比较尚未齐全' if not complete_primary else '达到预先指定的主准确性改善标准' if meets else '未达到预先指定的主准确性改善标准'
    result=dict(updated=time.strftime('%Y-%m-%d %H:%M:%S'),conclusion=conclusion,primary_complete=complete_primary,
        primary_fingerprint=primary_fingerprint,
        meets_primary_rule=bool(meets),metrics=rows,summaries=summaries,paired=pairs,statuses=statuses,evaluation_errors=errors)
    atomic_json(OUT/'comparison.json',result)
    names=dict(fast_backbone='快速版：无交流骨架',fast_native='快速版：原生网络选择',fast_cv='快速版：独立片段验证',
        fast_cap0='快速版：搜索库上限0',fast_cap1='快速版：搜索库上限1',fast_cap2='快速版：搜索库上限2',CASTER='CASTER-site',
        ASTRAL_raw='IQ-TREE→ASTRAL 原始',ASTRAL_collapsed='IQ-TREE→ASTRAL 折叠',IQTREE_JC='IQ-TREE JC',IQTREE_GTR='IQ-TREE GTR+G4',
        PhyloNet_h0='PhyloNet MPL 上限0',PhyloNet_h1='PhyloNet MPL 上限1',PhyloNet_h2='PhyloNet MPL 上限2')
    fmt=lambda x:'—' if x is None else f'{x:.3f}'
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>全局快速版：独立外部比较</title>
<style>body{font:16px/1.65 system-ui;max-width:1300px;margin:32px auto;padding:16px;color:#18332e;background:#f5f8f6}table{border-collapse:collapse;background:white;width:100%}td,th{padding:8px 12px;border-bottom:1px solid #dce6df;text-align:left}.scroll{overflow:auto}a{color:#076e63}h1,h2{line-height:1.3}.status{padding:16px;background:#e0eee7;border-radius:10px}details{margin:12px 0}</style>
<h1>全局快速历史法：与成熟方法的独立比较</h1>'''
    html+=f'<p class="status">{escape(conclusion)}。更新：{result["updated"]}。已结束 {len(statuses)} 项，成功 {sum(s["status"]=="success" for s in statuses)} 项。</p>'
    html+='<p>80 个新数据集，12／24 个居群，每居群两份观测。快速版独立运行，不调用 ROEF 或联合 SMC。所有方法使用相同序列和居群对应表。<a href="PROTOCOL.md">冻结方案</a> · <a href="STATUS.json">后台状态</a> · <a href="comparison.json">完整结果</a> · <a href="resume.ps1">重启续跑脚本</a></p>'
    html+='<h2>主检验：快速辐射纯树，32 个独立数据集</h2><p>分支 F1 越高越好；差值是快速版减去对照。区间按数据集、在规模×数据量层内配对抽样。基因树估计计入 ASTRAL、PhyloNet 总耗时。</p><div class="scroll"><table><tr><th>对照</th><th>配对数</th><th>F1增益</th><th>95%区间</th><th>Holm p</th><th>胜/平/负</th></tr>'
    for r in pairs:
        html+=f'<tr><td>{names.get(r["control"],r["control"])}</td><td>{r["datasets"]}/32</td><td>{r["mean_gain"]:.3f}</td><td>{r["interval95"][0]:.3f}～{r["interval95"][1]:.3f}</td><td>{fmt(r.get("holm_p"))}</td><td>{r["wins"]}/{r["ties"]}/{r["losses"]}</td></tr>'
    html+='</table></div><p>准确性标准：三个主对照均提高≥0.02，区间下界&gt;0，Holm p&lt;0.05。GTR+G4 和折叠版等辅助对照同时展示。</p>'
    html+='<details><summary>按规模、数据量拆开查看</summary><table><tr><th>居群／数据</th><th>方法</th><th>完成数</th><th>F1</th></tr>'
    for n in (12,24):
        for scenario in ('rapid_short','rapid_long'):
            for method in ('fast_backbone',*PRIMARY,'ASTRAL_collapsed','IQTREE_GTR'):
                group=[r for r in rows if r['n']==n and r['scenario']==scenario and r['method']==method]
                if group: html+=f'<tr><td>{n} / {scenario}</td><td>{names.get(method,method)}</td><td>{len(group)}/8</td><td>{np.mean([r["split_f1"] for r in group]):.3f}</td></tr>'
    html+='</table></details>'
    for panel,title in [('primary','快速辐射纯树'),('stress','普通树与模型偏离'),('network','带交流的全局历史')]:
        html+=f'<h2>{title}</h2><div class="scroll"><table><tr><th>方法</th><th>数据集</th><th>分支F1</th><th>整树正确</th><th>显示树集合正确</th><th>整网正确</th><th>端点召回</th><th>总耗时中位秒</th></tr>'
        for s in summaries:
            if s['panel']!=panel: continue
            html+='<tr><td>'+names.get(s['method'],s['method'])+'</td><td>'+str(s['datasets'])+'</td>'+''.join('<td>'+fmt(s.get(k))+'</td>' for k in ('split_f1','exact_tree','exact_unrooted_displayed','exact_network','endpoint_recall','median_seconds'))+'</tr>'
        html+='</table></div>'
    html+='<p>网络任务同时比较相同交流上限的输出和原生自动选择。PhyloNet 上限1/2返回交流的比例不解释为杂交检测准确率。端点按较大遗传比例所保留的骨架定义，便于跨方法比较。</p>'
    html+='<h2>无交流对照上的事件输出</h2><table><tr><th>方法</th><th>纯树数据集</th><th>输出至少一次交流</th></tr>'
    for method in ('fast_native','fast_cv','PhyloNet_h1','PhyloNet_h2'):
        group=[r for r in rows if r['method']==method and r['true_events']==0 and 'events' in r]
        if group: html+=f'<tr><td>{names[method]}</td><td>{len(group)}</td><td>{sum(r["events"]>0 for r in group)}/{len(group)}</td></tr>'
    html+='</table><h2>失败与资源记录</h2>'
    html+='<table><tr><th>运行步骤</th><th>已结束／成功</th><th>进程树峰值内存中位GB</th></tr>'
    for method in sorted({s['method'] for s in statuses}):
        group=[s for s in statuses if s['method']==method]
        memory=[s['resource_measurement']['peak_process_tree_rss_gb'] for s in group if 'resource_measurement' in s]
        html+=f'<tr><td>{escape(method)}</td><td>{len(group)} / {sum(s["status"]=="success" for s in group)}</td><td>{fmt(float(np.median(memory)) if memory else None)}</td></tr>'
    html+='</table><p>comparison.json 同时保留成功数据均值，以及把全计划未完成／失败项计为零的保守均值。</p>'
    for state in statuses:
        if state['status']!='success': html+=f'<p>{escape(state["case"]+" / "+state["method"]+"："+state["status"])}</p>'
    for error in errors: html+='<pre>'+escape(error['case']+'\n'+error['error'])+'</pre>'
    html+='<p>逐任务资源、命令、候选检查点保存在 cases 和 logs。最多两个低优先级重任务，每任务一线程；关闭对话后继续。电脑关机后运行 resume.ps1 续跑。</p></html>'
    temp=OUT/'report.partial.html'; temp.write_text(html,encoding='utf8'); os.replace(temp,OUT/'report.html')
    return result


def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['prepare','job','summarize'])
    p.add_argument('--case'); p.add_argument('--method'); args=p.parse_args()
    with threadpool_limits(1):
        if args.command=='prepare': prepare()
        elif args.command=='summarize': summarize()
        else: job(args.case,args.method)


if __name__=='__main__': main()
