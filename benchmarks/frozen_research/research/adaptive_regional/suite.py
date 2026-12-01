"""Frozen fresh-data comparison of adaptive and uniformly sampled panels."""
from pathlib import Path
import argparse
import importlib.util
import json
import shutil
import sys
import time
import traceback
from html import escape

import numpy as np
from threadpoolctl import threadpool_limits
from experiment import (CODE_ROOT,ROOT,OUT,BASE,bridge,common,read,dump,
    initialize,run_variant,canonical,distance_starts)
from radiation_phylo.study_history import StudyConfig

# The previous benchmark imports its own experiment module by a short name.
# Bind it only during that import, then restore the current adaptive module.
_saved=sys.modules.get('experiment');sys.modules['experiment']=bridge
_spec=importlib.util.spec_from_file_location('prior_regional_suite',CODE_ROOT/'research/regional_fast_bridge/suite.py')
prior=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(prior)
sys.modules['experiment']=_saved
common.CFG=StudyConfig(max_contacts=0)
atomic_json=dump;file_hash=common.file_hash


def design():
    return [dict(name=f'n{n}_{condition}_r{rep:02}',n=n,scenario=condition,rep=rep,loci=48,bp=250,
        seed=361106879+n*100003+rep*7919+1009*('moderate','rapid','variable').index(condition))
        for rep in range(4) for condition in ('moderate','rapid','variable') for n in (7,12,24)]


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'protocol.json').exists():
        paths=list((ROOT/'src/radiation_phylo').rglob('*.py'))
        for d in ('adaptive_regional','regional_fast_bridge','local_history_pilot','fast_comparison'):
            paths+=list((ROOT/'research'/d).glob('*.py'))
        paths += [ROOT/'tests'/p for p in ('test_adaptive_regional.py','test_adaptive_evidence.py','test_regional_backbone.py','test_regional_bridge.py')]
        paths=[p for p in paths if p.exists()]
        protocol=dict(created=time.strftime('%Y-%m-%d %H:%M:%S'),cases=design(),datasets=36,total=264,
            development='Previous r00 datasets in three 24-population conditions; separate from confirmation',
            independence='New simulation seeds frozen before new DNA generation and evaluation',
            configuration=dict(initial_panels=512,adaptive_stages=2,added_per_stage=96,
                edge_replicates=3,candidate_trees=24,rounds=32,pair=common.asdict(common.CFG)),
            panel_design='Greedy coverage of competing topology pairs + witnesses of four incident subtrees; unchanged JC69 linked-region MSC likelihood',
            scoring='Exact changed-split delta; scores and move sets verified against previous complete scoring',
            calibration='Initial outgroup distance remains unchanged when panels are added',
            primary_metric='Unrooted internal split F1 averaged across found tied trees; whole-tree accuracy secondary',
            primary_controls=['fixed','ASTRAL_collapsed'],
            primary_statistics='20000 paired size/condition-stratified bootstrap;100000 sign flips;two-control Holm',
            ablation='24-population uniform additions matched to adaptive panel count and outgroup count, with same two-stage search budget',
            external='ASTRAL full per-locus IQ-TREE search, raw and weak-edge-collapsed; CASTER-site and IQ-TREE concatenation',
            timing='Include DNA evidence, required pair starting tree, panel selection, and all initial/adaptive searches',
            observations='One observation per distinct sampling population; classification names ignored',
            scope='Global backbone; no event-network accuracy inferred from this experiment',
            sources={str(p.relative_to(ROOT)):file_hash(p) for p in paths},
            tools={str(p.relative_to(ROOT)):file_hash(p) for p in (common.IQ,common.ASTRAL,common.CASTER)})
        for p in paths:
            dest=OUT/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        dump(OUT/'protocol.json',protocol)
    verify(inputs=False)
    for c in design():prior.make_case(c,OUT/'cases'/c['name'])
    hashes={c['name']:file_hash(OUT/'cases'/c['name']/'input.npz') for c in design()}
    if set(hashes.values())&set(read(BASE/'input_hashes.json').values()):raise RuntimeError('Historical DNA reused')
    dump(OUT/'input_hashes.json',hashes)
    def quote(t):return "'"+str(t).replace("'","''")+"'"
    (OUT/'resume.ps1').write_text(f"$env:RADIATION_FAST_COMPARE_OUT = {quote(OUT)}\n$env:PYTHONPATH = {quote(OUT/'source_snapshot/src')}\n& {quote(ROOT/'.venv/Scripts/python.exe')} {quote(OUT/'source_snapshot/research/adaptive_regional/background.py')} launch --workers 2\n",encoding='utf8')
    summarize();dump(OUT/'STATUS.json',dict(status='prepared',total=264,finished=0,datasets=36))


def verify(inputs=True):
    protocol=read(OUT/'protocol.json')
    for rel,h in protocol['sources'].items():
        if file_hash(OUT/'source_snapshot'/rel)!=h:raise RuntimeError('Frozen source changed: '+rel)
    for rel,h in protocol['tools'].items():
        if file_hash(ROOT/rel)!=h:raise RuntimeError('External program changed')
    if inputs:
        for name,h in read(OUT/'input_hashes.json').items():
            if file_hash(OUT/'cases'/name/'input.npz')!=h:raise RuntimeError('Input DNA changed')


def regional_job(folder,variant):
    dna,ids,mapping,meta=common.input_data(folder)
    if len(set(mapping.values()))!=len(ids):raise ValueError('Distinct sampling populations required in this benchmark')
    start=time.perf_counter();evidence,e_meta,calibration=initialize(dna,folder/'adaptive')
    fast=read(folder/'fast.prediction.json');pair=canonical(fast['backbone']['history']['tree'])
    starts=[pair,*distance_starts(bridge.distances(dna))]
    target=folder/variant
    result=run_variant(dna,evidence,calibration,starts,target,variant='adaptive' if variant=='region' else 'random',
                       reference=folder/'region')
    # Original evidence time is charged even if this ablation shares its cache.
    result['total_seconds']=fast['seconds']+e_meta['seconds']+result['incremental_seconds']
    result['evidence']=e_meta
    dump(folder/f'{variant}.prediction.json',result)
    if variant=='region':
        fixed=read(target/'initial_prediction.json')
        fixed['total_seconds']=fast['seconds']+e_meta['seconds']+fixed['seconds']
        dump(folder/'fixed.prediction.json',fixed)


def job(name,method):
    threadpool_limits(1);folder=OUT/'cases'/name;target=folder/f'{method}.DONE.json'
    if target.exists() and read(target)['status']=='success':return read(target)
    start=time.perf_counter()
    try:
        if method in ('region','random'):regional_job(folder,method)
        elif method=='fast':common.fast_job(folder)
        elif method=='inputs':common.inputs_job(folder)
        elif method=='genes':common.genes_job(folder)
        elif method in ('astral','caster','iqtree_jc'):common.external_tree_job(folder,method)
        else:raise ValueError(method)
        state=dict(status='success',case=name,method=method,seconds=time.perf_counter()-start)
    except Exception:state=dict(status='failed',case=name,method=method,seconds=time.perf_counter()-start,error=traceback.format_exc())
    dump(target,state);print(json.dumps(state),flush=True);return state


def evaluate_case(folder):
    rows=prior.evaluate_case(folder);meta=read(folder/'metadata.json');n=meta['n']
    truth=read(folder/'truth.json')['tree']
    for method in ('fixed','random'):
        path=folder/f'{method}.prediction.json'
        if not path.exists():continue
        result=read(path);metrics=bridge.evaluate(result,truth,n)
        rows.append(dict(case=folder.name,n=n,scenario=meta['scenario'],method=method,**metrics,seconds=result['total_seconds']))
    return rows


def summarize():
    rows=[];errors=[];statuses=[]
    for case in read(OUT/'protocol.json')['cases']:
        folder=OUT/'cases'/case['name'];statuses.extend(read(p) for p in folder.glob('*.DONE.json'))
        if not (folder/'truth.json').exists():continue
        try:rows.extend(evaluate_case(folder))
        except Exception:errors.append(dict(case=folder.name,error=traceback.format_exc()))
    methods=('region','fixed','random','fast','ASTRAL_collapsed','ASTRAL_raw','caster','iqtree_jc')
    summaries=[]
    for n in (0,7,12,24):
        for method in methods:
            values=[r for r in rows if r['method']==method and (n==0 or r['n']==n)]
            if values:summaries.append(dict(n=n,method=method,datasets=len(values),
                split_f1=float(np.mean([v['split_f1'] for v in values])),
                exact_tree=float(np.mean([v['exact_tree'] for v in values])),
                median_seconds=float(np.median([v['seconds'] for v in values]))))
    by={(r['case'],r['method']):r for r in rows};paired=[]
    for n in (0,24):
        for control in ('fixed','ASTRAL_collapsed','random','caster','iqtree_jc'):
            cases=sorted(c for c,m in by if m=='region' and (c,control) in by and (n==0 or by[c,m]['n']==n))
            if not cases:continue
            d=np.array([by[c,'region']['split_f1']-by[c,control]['split_f1'] for c in cases])
            rng=np.random.default_rng(6110681);boot=np.zeros(20000)
            for nn in (7,12,24):
                for condition in ('moderate','rapid','variable'):
                    idx=[i for i,c in enumerate(cases) if by[c,'region']['n']==nn and by[c,'region']['scenario']==condition]
                    if idx:boot+=rng.choice(d[idx],(len(boot),len(idx)),replace=True).sum(1)/len(d)
            count=0
            for _ in range(100):count+=int(np.sum(abs((rng.choice([-1,1],(1000,len(d)))*d).sum(1))>=abs(d.sum())-1e-12))
            paired.append(dict(n=n,control=control,datasets=len(d),gain=float(d.mean()),
                interval95=np.quantile(boot,[.025,.975]).tolist(),wins=int(sum(d>1e-10)),
                ties=int(sum(abs(d)<=1e-10)),losses=int(sum(d< -1e-10)),p=(count+1)/100001))
    tests=sorted([r for r in paired if r['n']==0 and r['control'] in ('fixed','ASTRAL_collapsed')],key=lambda r:r['p'])
    running=0.
    for i,r in enumerate(tests):running=max(running,min(1.,r['p']*(len(tests)-i)));r['holm_p']=running
    result=dict(complete=len(statuses)==264,updated=time.strftime('%Y-%m-%d %H:%M:%S'),summaries=summaries,
        paired=paired,rows=rows,statuses=statuses,evaluation_errors=errors)
    dump(OUT/'confirmation.json',result)
    html='''<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="60"><title>自适应区域谱系积分</title><style>body{font:16px system-ui;max-width:1200px;margin:35px auto;line-height:1.65;padding:0 18px}table{border-collapse:collapse;width:100%;margin:15px 0}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}a{color:#17658f}</style><h1>区分竞争树的自适应区域积分</h1>'''
    names=dict(region='自适应面板＋增量搜索',fixed='固定面板＋同一增量搜索',random='同等数量随机补充',fast='成对快速版',ASTRAL_collapsed='完整搜索ASTRAL＋折叠弱枝',ASTRAL_raw='完整搜索ASTRAL',caster='CASTER-site',iqtree_jc='拼接IQ-TREE')
    html+=f'<p>{"比较完成" if result["complete"] else "独立比较运行中"}；{len(statuses)}/264项；{result["updated"]}。<a href="protocol.json">冻结方案</a> · <a href="confirmation.json">原始结果</a></p>'
    html+='<p>36组新DNA，7/12/24个居群，48段250bp；原固定面板最多512个，自适应分两轮最多补192个。选择目标是区分搜索中发现的竞争拓扑，并补足内部分支四邻域的证据。序列观测积分模型保持原样；不使用模拟真值和现有分类。另在24居群上以同样数量、同样外群比例的随机新增面板作对照。</p>'
    for n in (0,7,12,24):
        html+=f'<h2>{"全部" if n==0 else str(n)+"居群"}</h2><table><tr><th>方法</th><th>已完成数据组</th><th>内部枝F1</th><th>整树恢复</th><th>端到端中位秒</th></tr>'
        for r in summaries:
            if r['n']==n:html+=f'<tr><td>{names[r["method"]]}</td><td>{r["datasets"]}</td><td>{r["split_f1"]:.4f}</td><td>{r["exact_tree"]:.3f}</td><td>{r["median_seconds"]:.2f}</td></tr>'
        html+='</table>'
    html+='<h2>数据组配对差值</h2><p>正数表示自适应方法更好；运行中各方法完成数据不同，以配对数据判断。主比较为总体相对固定面板、强化ASTRAL；其余为辅助分析。</p><table><tr><th>范围</th><th>对照</th><th>配对组数</th><th>F1差值</th><th>95%区间</th><th>胜/平/负</th></tr>'
    for r in paired:
        html+=f'<tr><td>{"全部" if r["n"]==0 else "24居群"}</td><td>{names[r["control"]]}</td><td>{r["datasets"]}</td><td>{r["gain"]:.4f}</td><td>{r["interval95"][0]:.4f}～{r["interval95"][1]:.4f}</td><td>{r["wins"]}/{r["ties"]}/{r["losses"]}</td></tr>'
    html+='</table><p>本轮评价覆盖全部观测材料的无根骨架。材料按采样居群映射，本轮每个居群一份材料；物种／变种标签不参与推断。ROEF联系与交流事件模型保留原有模块。</p>'
    if errors:html+='<pre>'+escape(json.dumps(errors,ensure_ascii=False,indent=2))+'</pre>'
    (OUT/'report.html').write_text(html,encoding='utf8')


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','job','summary'))
    p.add_argument('--case');p.add_argument('--method');args=p.parse_args();threadpool_limits(1)
    if args.mode=='prepare':prepare()
    elif args.mode=='job':job(args.case,args.method)
    else:summarize()


if __name__=='__main__':main()
