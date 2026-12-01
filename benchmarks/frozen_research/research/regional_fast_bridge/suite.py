"""Independent, fixed-configuration test of the regional/global search bridge."""
from pathlib import Path
from html import escape
import argparse
import json
import shutil
import sys
import time
import traceback

import msprime
import numpy as np
from threadpoolctl import threadpool_limits

from experiment import (ROOT,CODE_ROOT,OUT,common,raw_evidence,distances,
    distance_starts,search_backbone,canonical,read,dump,newick,evaluate)
from radiation_phylo.coherent_history import nodes
from radiation_phylo.multiscale_contact import population_chart,history_record
from radiation_phylo.study_history import StudyConfig

common.CFG=StudyConfig(max_contacts=0)
atomic_json=dump;file_hash=common.file_hash


def design():
    return [dict(name=f'n{n}_{condition}_r{rep:02}',n=n,scenario=condition,rep=rep,loci=48,bp=250,
                 seed=261106431+n*100003+rep*7919+1009*('moderate','rapid','variable').index(condition))
        for rep in range(4) for condition in ('moderate','rapid','variable') for n in (7,12,24)]


def make_case(spec,folder):
    if (folder/'input_ready.json').exists():
        if read(folder/'input_ready.json')['sha256']!=file_hash(folder/'input.npz'):
            raise RuntimeError('Prepared DNA changed')
        return
    folder.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(spec['seed']);n=spec['n']
    current=list(map(int,rng.permutation(n-1)));ages={i:0. for i in range(n)}
    rapid=spec['scenario']=='rapid'
    def merge(a,b):
        t=canonical((a,b))
        gap=rng.uniform(.18,.65) if isinstance(a,int) and isinstance(b,int) else rng.uniform(.07,.22) if rapid else rng.uniform(.2,.65)
        ages[t]=max(ages[a],ages[b])+float(gap);return t
    if spec['rep']%2==0:
        while len(current)>1:
            rng.shuffle(current)
            current=[merge(current[j],current[j+1]) if j+1<len(current) else current[j] for j in range(0,len(current),2)]
    else:
        while len(current)>1:
            a,b=sorted(rng.choice(len(current),2,replace=False),reverse=True)
            first=current.pop(int(a));second=current.pop(int(b));current.append(merge(first,second))
    ingroup=current[0];tree=canonical((ingroup,n-1));ages[tree]=ages[ingroup]+float(rng.uniform(.9,1.9))
    chart=population_chart(tree,[ages[t] for t in nodes(tree) if not isinstance(t,int)])
    alpha=float(np.exp(rng.uniform(np.log(.35),np.log(3.)))) if spec['scenario']=='variable' else 1.
    dem=msprime.Demography()
    for i in range(2*n-1):
        dem.add_population(name=f'p{i}',initial_size=.5/alpha if n<=i<2*n-2 else .5)
    for ch,t,parent in zip(chart.children,chart.ages,chart.parents):
        dem.add_population_split(time=float(t),derived=[f'p{int(i)}' for i in ch],ancestral=f'p{int(parent)}')
    dem.sort_events();mu=float(np.exp(rng.uniform(np.log(.00012),np.log(.0006))));rows=[]
    for ts in msprime.sim_ancestry(samples=[msprime.SampleSet(1,f'p{i}',ploidy=1) for i in range(n)],
            ploidy=1,demography=dem,sequence_length=spec['bp'],recombination_rate=0,
            num_replicates=spec['loci'],random_seed=int(rng.integers(1,2**30))):
        mt=msprime.sim_mutations(ts,rate=mu,model=msprime.JC69(),random_seed=int(rng.integers(1,2**30)))
        reference=rng.choice(list('ACGT'),spec['bp'])
        for site in mt.sites():
            reference[int(site.position)]=site.ancestral_state
        dna=common.encode_dna(np.array([list(s) for s in mt.alignments(reference_sequence=''.join(reference))]))
        rows.append(dna)
    np.savez_compressed(folder/'input.npz',dna=np.array(rows),ids=np.array([f'U{i}' for i in range(n)]))
    dump(folder/'populations.json',{f'U{i}':f'p{i}' for i in range(n)})
    dump(folder/'metadata.json',dict(**spec,outgroup=f'p{n-1}',outgroup_observations=[f'U{n-1}'],gene_model='JC'))
    dump(folder/'truth.json',dict(tree=newick(tree,[f'p{i}' for i in range(n)])+';',history=history_record(chart),mu=mu,alpha=alpha))
    dump(folder/'input_ready.json',dict(sha256=file_hash(folder/'input.npz')))


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'protocol.json').exists():
        paths=list((ROOT/'src/radiation_phylo').rglob('*.py'))
        for d in ('regional_fast_bridge','local_history_pilot','fast_comparison'):
            paths += list((ROOT/'research'/d).glob('*.py'))
        paths += [ROOT/'tests/test_regional_backbone.py',ROOT/'tests/test_regional_bridge.py']
        paths=[p for p in paths if p.exists()]
        protocol=dict(created=time.strftime('%Y-%m-%d %H:%M:%S'),cases=design(),datasets=36,
            independence='Fresh DNA seeds fixed before confirmation; old 180 cases are a separate transfer test',
            inputs='48 independent 250bp loci; 7/12/24 observations with one observation per distinct sampling population',
            marker_model='JC69, constant per-dataset mutation rate; moderate, very short divergence, variable ancestral Ne',
            inference='Sequence-only quartet panel; all quartets at 7/12 tips, fixed 512-panel at 24; global NNI/SPR; pair starts plus 4 distance starts',
            scoring='Integrated linked-region quartet evidence; pair likelihood only proposes, no sum of two scores from the same DNA',
            configuration=dict(quartet_budget=512,rounds=20,source_starts=3,pair=common.asdict(common.CFG)),
            primary='Paired unrooted internal split F1; primary controls original fast and full-search collapsed ASTRAL',
            statistics='20000 condition/size-stratified paired bootstrap; 100000 sign flips; two-control Holm',
            times='Regional end-to-end includes required pair start + new evidence + global search; no cache charged as new computation',
            root='One explicitly designated outgroup; all methods receive same DNA and map',
            truth='Separate truth read only after prediction files committed; estimator never reads it',
            scope='Topology/backbone test, no network accuracy claim; ROEF unchanged',
            sources={str(p.relative_to(ROOT)):file_hash(p) for p in paths},
            tools={str(p.relative_to(ROOT)):file_hash(p) for p in (common.IQ,common.ASTRAL,common.CASTER)})
        for p in paths:
            dest=OUT/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        dump(OUT/'protocol.json',protocol)
    verify(inputs=False)
    for case in design():
        make_case(case,OUT/'cases'/case['name'])
    dump(OUT/'input_hashes.json',{c['name']:file_hash(OUT/'cases'/c['name']/'input.npz') for c in design()})
    previous=ROOT/'results/weak_signal_comparison_2026-11-06/historical_input_hashes.json'
    if previous.exists() and set(read(previous).values())&set(read(OUT/'input_hashes.json').values()):
        raise RuntimeError('Historical input reused')
    def quote(t):return "'"+str(t).replace("'","''")+"'"
    (OUT/'resume.ps1').write_text(f"$env:RADIATION_FAST_COMPARE_OUT = {quote(OUT)}\n$env:PYTHONPATH = {quote(OUT/'source_snapshot/src')}\n& {quote(ROOT/'.venv/Scripts/python.exe')} {quote(OUT/'source_snapshot/research/regional_fast_bridge/background.py')} launch --workers 2\n",encoding='utf8')
    summarize();dump(OUT/'STATUS.json',dict(status='prepared',datasets=36,total=252,finished=0))


def verify(inputs=True):
    p=read(OUT/'protocol.json')
    for rel,h in p['sources'].items():
        if file_hash(OUT/'source_snapshot'/rel)!=h:
            raise RuntimeError('Frozen source changed: '+rel)
    for rel,h in p['tools'].items():
        if file_hash(ROOT/rel)!=h:
            raise RuntimeError('External binary changed')
    if inputs:
        for name,h in read(OUT/'input_hashes.json').items():
            if file_hash(OUT/'cases'/name/'input.npz')!=h:
                raise RuntimeError('DNA changed')


def region_job(folder):
    dna,ids,mapping,meta=common.input_data(folder)
    if len(set(mapping.values()))!=len(ids):
        raise ValueError('This confirmation requires one distinct sampling population per observation')
    fast=read(folder/'fast.prediction.json')
    start=time.perf_counter();evidence,e_meta=raw_evidence(dna,folder/'regional_evidence',budget=512)
    starts=[canonical(fast['backbone']['history']['tree']),*distance_starts(distances(dna))]
    result=search_backbone(evidence,starts)
    result.update(evidence=e_meta,incremental_seconds=time.perf_counter()-start,
                  prediction_tree=newick(result['tree'],[f'p{i}' for i in range(len(ids))])+';')
    result['total_seconds']=fast['seconds']+result['incremental_seconds']
    dump(folder/'region.prediction.json',result)


def job(name,method):
    threadpool_limits(1);folder=OUT/'cases'/name;target=folder/f'{method}.DONE.json'
    if target.exists() and read(target)['status']=='success':
        return read(target)
    start=time.perf_counter()
    try:
        if method=='region':region_job(folder)
        elif method=='fast':common.fast_job(folder)
        elif method=='inputs':common.inputs_job(folder)
        elif method=='genes':common.genes_job(folder)
        elif method in ('astral','caster','iqtree_jc'):common.external_tree_job(folder,method)
        else:raise ValueError(method)
        state=dict(status='success',case=name,method=method,seconds=time.perf_counter()-start)
    except Exception:
        state=dict(status='failed',case=name,method=method,seconds=time.perf_counter()-start,error=traceback.format_exc())
    dump(target,state);print(json.dumps(state),flush=True);return state


def evaluate_case(folder):
    truth=read(folder/'truth.json')['tree'];meta=read(folder/'metadata.json');n=meta['n'];rows=[]
    wanted=common.newick_splits(truth,n)
    for method in ('fast','region','astral','caster','iqtree_jc'):
        done=folder/f'{method}.DONE.json'
        if not done.exists() or read(done)['status']!='success':continue
        pred=read(folder/f'{method}.prediction.json')
        if method=='region':
            values=evaluate(pred,truth,n);seconds=pred['total_seconds']
        elif method=='fast':
            chart,_=common.restore_history(pred['backbone']['history'])
            values=common.tree_metrics(common.graph_splits(common.history_graph(common.history_record(chart))),wanted)
            seconds=pred['seconds']
        elif method=='astral':
            for label,r in pred.items():
                rows.append(dict(case=folder.name,n=n,scenario=meta['scenario'],method='ASTRAL_'+label,
                    **common.tree_metrics(common.newick_splits(r['tree'],n),wanted),seconds=r['total_seconds']))
            continue
        else:
            text=pred['tree']
            if method=='iqtree_jc':
                # Concatenation emits observation labels; the species-tree
                # programs emit population labels using their supplied map.
                from Bio import Phylo
                from io import StringIO
                tree=Phylo.read(StringIO(text),'newick');mapping=read(folder/'populations.json')
                for leaf in tree.get_terminals():
                    leaf.name=mapping[leaf.name]
                text=common.tree_text(tree)
            values=common.tree_metrics(common.newick_splits(text,n),wanted);seconds=pred['total_seconds']
        rows.append(dict(case=folder.name,n=n,scenario=meta['scenario'],method=method,**values,seconds=seconds))
    return rows


def summarize():
    rows=[];errors=[];statuses=[]
    for case in read(OUT/'protocol.json')['cases']:
        folder=OUT/'cases'/case['name'];statuses.extend(read(p) for p in folder.glob('*.DONE.json'))
        if not (folder/'truth.json').exists():continue
        try:rows.extend(evaluate_case(folder))
        except Exception:errors.append(dict(case=case['name'],error=traceback.format_exc()))
    summaries=[]
    for n in (0,7,12,24):
        for method in ('region','fast','ASTRAL_collapsed','ASTRAL_raw','caster','iqtree_jc'):
            r=[x for x in rows if x['method']==method and (n==0 or x['n']==n)]
            if r:
                summaries.append(dict(n=n,method=method,datasets=len(r),split_f1=float(np.mean([v['split_f1'] for v in r])),
                    exact_tree=float(np.mean([v['exact_tree'] for v in r])),median_seconds=float(np.median([v['seconds'] for v in r]))))
    by={(r['case'],r['method']):r for r in rows};paired=[]
    for control in ('fast','ASTRAL_collapsed'):
        cases=sorted(c for c,m in by if m=='region' and (c,control) in by)
        if not cases:continue
        d=np.array([by[c,'region']['split_f1']-by[c,control]['split_f1'] for c in cases]);rng=np.random.default_rng(6110631)
        boot=np.zeros(20000)
        for n in (7,12,24):
            for condition in ('moderate','rapid','variable'):
                index=[i for i,c in enumerate(cases) if by[c,'region']['n']==n and by[c,'region']['scenario']==condition]
                if index:boot+=rng.choice(d[index],(len(boot),len(index)),replace=True).sum(1)/len(d)
        count=0
        for _ in range(100):
            count+=int(np.sum(abs((rng.choice([-1,1],(1000,len(d)))*d).sum(1))>=abs(d.sum())-1e-12))
        paired.append(dict(control=control,datasets=len(d),gain=float(d.mean()),interval95=np.quantile(boot,[.025,.975]).tolist(),
            wins=int(sum(d>1e-10)),ties=int(sum(abs(d)<=1e-10)),losses=int(sum(d< -1e-10)),p=(count+1)/100001))
    tests=sorted(paired,key=lambda r:r['p']);running=0.
    for i,row in enumerate(tests):
        running=max(running,min(1.,row['p']*(len(tests)-i)));row['holm_p']=running
    complete=len(statuses)==252
    result=dict(updated=time.strftime('%Y-%m-%d %H:%M:%S'),complete=complete,rows=rows,summaries=summaries,
        paired=paired,statuses=statuses,evaluation_errors=errors)
    dump(OUT/'confirmation.json',result)
    html='''<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="60"><title>区域积分与全局搜索结合</title><style>body{font:16px system-ui;max-width:1150px;margin:35px auto;line-height:1.65;padding:0 20px}table{border-collapse:collapse;width:100%;margin:16px 0}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}a{color:#14699a}</style><h1>区域积分 × 全局搜索</h1>'''
    html+=f'<p>{"确认完成" if complete else "确认运行中"}；{len(statuses)}/252 项；{result["updated"]}。<a href="protocol.json">冻结实验方案</a> · <a href="confirmation.json">完整结果</a></p>'
    html+='<p>旧180组弱信号数据已完成迁移：新搜索180/180次找回旧35面板穷举的最优分数，分支F1恢复至0.6597（原快速版0.5208）。局部证据从原始DNA重算一致。以下36组是新的独立模拟，覆盖7、12、24个居群；每组48段250bp。区域内保留完整位点模式并积分谱系；距离和快速版只提供起点，全局搜索按区域证据接受变更。</p>'
    names=dict(region='区域积分＋全局搜索',fast='原快速版骨架',ASTRAL_collapsed='ASTRAL完整搜索＋折叠弱枝',ASTRAL_raw='ASTRAL完整搜索',caster='CASTER-site',iqtree_jc='IQ-TREE拼接')
    for n in (0,7,12,24):
        html+=f'<h2>{"全部" if n==0 else str(n)+"个居群"}</h2><table><tr><th>方法</th><th>数据组</th><th>内部枝F1</th><th>整树正确率</th><th>耗时中位秒</th></tr>'
        for r in summaries:
            if r['n']==n:html+=f'<tr><td>{names[r["method"]]}</td><td>{r["datasets"]}/36</td><td>{r["split_f1"]:.4f}</td><td>{r["exact_tree"]:.3f}</td><td>{r["median_seconds"]:.2f}</td></tr>'
        html+='</table>'
    html+='<h2>相同数据的配对比较</h2><table><tr><th>对照</th><th>配对组数</th><th>结合方案的F1增量</th><th>95%区间</th><th>胜/平/负</th></tr>'
    for r in paired:
        html+=f'<tr><td>{names[r["control"]]}</td><td>{r["datasets"]}</td><td>{r["gain"]:.4f}</td><td>{r["interval95"][0]:.4f}～{r["interval95"][1]:.4f}</td><td>{r["wins"]}/{r["ties"]}/{r["losses"]}</td></tr>'
    html+='</table><p>主指标是全局无根骨架恢复；本轮没有拟合交流事件。区域模型分别积分局部时间，全局共享相容拓扑。耗时包含快速版起点、原始DNA证据计算、全局搜索；七材料重放中的0.1秒仅是搜索时间。运行中各方法完成的数据可能不同，应以配对比较判断增益。</p>'
    if errors:html+='<p>评估错误：'+escape(json.dumps(errors,ensure_ascii=False))+'</p>'
    (OUT/'report.html').write_text(html,encoding='utf8')


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','job','summary'))
    p.add_argument('--case');p.add_argument('--method');args=p.parse_args()
    threadpool_limits(1)
    if args.mode=='prepare':prepare()
    elif args.mode=='job':job(args.case,args.method)
    else:summarize()


if __name__=='__main__':main()
