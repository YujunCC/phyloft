"""Replay unchanged global fast inference on the old seven-tip weak-signal task."""
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
from io import StringIO
from html import escape
import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import time
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

CODE_ROOT=Path(__file__).resolve().parents[2]
ROOT=CODE_ROOT.parent.parent.parent if CODE_ROOT.name=='source_snapshot' else CODE_ROOT
OUT=Path(os.environ.get('RADIATION_FAST_COMPARE_OUT',str(ROOT/'results/weak_signal_comparison_2026-11-06')))
OLD=ROOT/'results/coherent_history_2026-10-31/complete_confirmation'
sys.path.insert(0,str(CODE_ROOT/'research/fast_comparison'))
spec=importlib.util.spec_from_file_location('fast_comparison_reused',CODE_ROOT/'research/fast_comparison/suite.py')
common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
common.OUT=OUT
atomic_json=common.atomic_json
read=common.read
file_hash=common.file_hash
CFG=common.CFG
NAMES=dict(fast='快速版骨架',fast_native='快速版原生网络的骨架',region20='20面板区域积分',region35='35面板区域积分',
    soft35='35面板软MSC',ASTRAL_full_raw='ASTRAL：完整基因树搜索',ASTRAL_full_collapsed='ASTRAL：完整搜索＋折叠弱枝',
    ASTRAL_old_raw='旧ASTRAL：fast基因树',ASTRAL_old_collapsed='旧ASTRAL：fast＋折叠',
    IQTREE='IQ-TREE默认拼接搜索',CASTER='CASTER-site')
CONTROLS=('ASTRAL_full_raw','ASTRAL_full_collapsed','region35')


def design():
    return [dict(name=f'{scenario}.{rep:03}',scenario=scenario,rep=rep,n=7,loci=48,bp=250)
        for rep in range(60) for scenario in ('moderate','rapid','variable')]


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    if not (OUT/'protocol.json').exists():
        paths=list((ROOT/'src/radiation_phylo').rglob('*.py'))
        paths+=list((ROOT/'research/fast_comparison').glob('*.py'))
        paths+=[p for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.md')]
        paths+=[ROOT/'tests/test_weak_signal_comparison.py']
        paths=[p for p in paths if p.exists()]
        protocol=dict(created=time.strftime('%Y-%m-%d %H:%M:%S'),cases=design(),datasets=180,
            data_status='Retrospective transfer on previously evaluated seven-tip confirmation DNA; no tuning or new-data confirmation claim',
            inputs='Same 48 independent 250bp regions, seven observations/units, same explicit P6 outgroup',
            fast_configuration=asdict(CFG),fast='Unchanged previous global fast estimator, no ROEF or supplied topology',
            primary='Paired unrooted internal split F1; whole-tree accuracy secondary; average across tied old candidates retained',
            primary_controls=CONTROLS,statistics='20000 condition-stratified dataset-paired bootstrap; 100000 sign flips; three-control Holm correction',
            external='IQ-TREE full per-locus JC search, all observed lineages; ASTRAL-IV -R raw and collapsed <=1e-6. Gene time included.',
            historical_controls='Replay saved 20/35 panel and soft-MSC scores and old external scores; preserve original tie averaging',
            truth_access='Estimators read DNA, identifiers and one-to-one sampling map only; evaluation reads separate truth file after prediction',
            sources={str(p.relative_to(ROOT)):file_hash(p) for p in paths},
            tools={str(p.relative_to(ROOT)):file_hash(p) for p in (common.IQ,common.ASTRAL)},
            resource='At most two single-thread low-priority workers; checkpoint candidates and each gene; independent pythonw watchdog')
        for p in paths:
            dest=OUT/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(p,dest)
        shutil.copyfile(Path(__file__).with_name('PROTOCOL.md'),OUT/'PROTOCOL.md')
        atomic_json(OUT/'protocol.json',protocol)
    verify(inputs=False)
    original_hashes={};hashes={}
    for spec in design():
        source=OLD/spec['name'];folder=OUT/'cases'/spec['name'];folder.mkdir(exist_ok=True,parents=True)
        original_hashes[spec['name']]=file_hash(source/'input.npz')
        if not (folder/'input.npz').exists():
            with np.load(source/'input.npz') as z:dna=z['chars']
            if dna.shape!=(48,7,250):raise ValueError('Unexpected historical DNA dimensions')
            np.savez_compressed(folder/'input.npz',dna=dna,ids=np.array([f'U{i}' for i in range(7)]))
        else:
            with np.load(source/'input.npz')as z:old_dna=z['chars']
            with np.load(folder/'input.npz')as z:new_dna=z['dna']
            if not np.array_equal(old_dna,new_dna):raise ValueError('Converted DNA changed')
        atomic_json(folder/'populations.json',{f'U{i}':f'p{i}' for i in range(7)})
        atomic_json(folder/'metadata.json',dict(**spec,panel='weak',outgroup='p6',outgroup_observations=['U6'],gene_model='JC'))
        truth=read(source/'input.json')
        atomic_json(folder/'truth.json',dict(tree=re.sub(r'\bP(\d+)\b',lambda m:'p'+m.group(1),truth['true_tree'])))
        full=read(source/'complete_quartets/result.json');external=read(source/'external_seven/result.json')
        references={}
        for tag,key in [('region20','anchored_only'),('region35','all_quartets_root_averaged'),('soft35','soft_MSC_all_quartets')]:
            references[tag]=dict(scores=full['scores'][key],origin=str(source/'complete_quartets/result.json'))
        for tag,key in [('ASTRAL_old_raw','IQTREE_ASTRAL_raw'),('ASTRAL_old_collapsed','IQTREE_ASTRAL_collapsed'),
                        ('IQTREE','IQTREE_concat_search'),('CASTER','CASTER')]:
            references[tag]=dict(scores=external['scores'][key],origin=str(source/'external_seven/result.json'))
        atomic_json(folder/'historical_references.json',references)
        hashes[spec['name']]={name:file_hash(folder/name) for name in ('populations.json','metadata.json','truth.json','historical_references.json')}
        hashes[spec['name']]['input.npz']=file_hash(folder/'input.npz')
    atomic_json(OUT/'input_hashes.json',hashes);atomic_json(OUT/'historical_input_hashes.json',original_hashes)
    def q(p):return "'"+str(p).replace("'","''")+"'"
    (OUT/'resume.ps1').write_text(f"$env:RADIATION_FAST_COMPARE_OUT = {q(OUT)}\n$env:PYTHONPATH = {q(OUT/'source_snapshot/src')}\n& {q(ROOT/'.venv/Scripts/python.exe')} {q(OUT/'source_snapshot/research/weak_signal_comparison/background.py')} launch --workers 2\n",encoding='utf8')
    atomic_json(OUT/'STATUS.json',dict(status='prepared',datasets=180,total=720,finished=0))
    summarize();print('PREPARED',OUT,flush=True)


def verify(inputs=True):
    protocol=read(OUT/'protocol.json')
    for rel,h in protocol['sources'].items():
        if file_hash(OUT/'source_snapshot'/rel)!=h:raise RuntimeError('Frozen source changed: '+rel)
    for rel,h in protocol['tools'].items():
        if file_hash(ROOT/rel)!=h:raise RuntimeError('External binary changed')
    if inputs:
        for name,manifest in read(OUT/'input_hashes.json').items():
            for rel,h in manifest.items():
                if file_hash(OUT/'cases'/name/rel)!=h:raise RuntimeError('Frozen experiment input changed: '+name+'/'+rel)


def job(name,method):
    folder=OUT/'cases'/name;target=folder/f'{method}.DONE.json'
    if target.exists() and read(target)['status']=='success':return read(target)
    start=time.perf_counter()
    try:
        if method=='fast':common.fast_job(folder)
        elif method=='inputs':common.inputs_job(folder)
        elif method=='genes':common.genes_job(folder)
        elif method=='astral':common.external_tree_job(folder,'astral')
        else:raise ValueError(method)
        state=dict(status='success',case=name,method=method,seconds=time.perf_counter()-start)
    except Exception:state=dict(status='failed',case=name,method=method,seconds=time.perf_counter()-start,error=traceback.format_exc())
    atomic_json(target,state);print(json.dumps(state),flush=True);return state


def evaluate_case(folder):
    truth=read(folder/'truth.json');meta=read(folder/'metadata.json');wanted=common.newick_splits(truth['tree'],7)
    rows=[]
    def append(method,**values):rows.append(dict(case=folder.name,scenario=meta['scenario'],method=method,**values))
    for tag,row in read(folder/'historical_references.json').items():
        score=row['scores'];append(tag,split_f1=score['branch_accuracy'],exact_tree=score['whole_tree'],
            ties=score['ties'],historical=True,seconds=None)
    def success(method):
        path=folder/f'{method}.DONE.json'
        return path.exists() and read(path)['status']=='success'
    if success('fast'):
        row=read(folder/'fast.prediction.json')
        for method,key in [('fast','backbone'),('fast_native','native')]:
            history=row[key]['history'];chart,events=common.restore_history(history)
            found=common.graph_splits(common.history_graph(common.history_record(chart)))
            append(method,**common.tree_metrics(found,wanted),seconds=row['seconds'],
                events=sum(len(e.routes) for e in events),historical=False,
                quadrature_max_difference=max(abs(a['difference']) for a in row['quadrature_audit']))
    if success('astral'):
        for label,row in read(folder/'astral.prediction.json').items():
            append('ASTRAL_full_'+label,**common.tree_metrics(common.newick_splits(row['tree'],7),wanted),
                seconds=row['total_seconds'],historical=False)
    return rows


def paired(rows):
    by={(r['case'],r['method']):r for r in rows};answer=[]
    for method in (*CONTROLS,'region20','soft35','ASTRAL_old_raw','ASTRAL_old_collapsed','IQTREE','CASTER'):
        cases=sorted(c for c,m in by if m=='fast' and (c,method) in by)
        if not cases:continue
        d=np.array([by[c,'fast']['split_f1']-by[c,method]['split_f1'] for c in cases]);rng=np.random.default_rng(691107)
        boot=np.zeros(20000)
        for condition in ('moderate','rapid','variable'):
            index=[i for i,c in enumerate(cases) if by[c,'fast']['scenario']==condition]
            if index:boot+=rng.choice(d[index],(len(boot),len(index)),replace=True).sum(1)/len(d)
        count=0
        for k in range(100):count+=int(np.sum(abs((rng.choice([-1,1],(1000,len(d)))*d).sum(1))>=abs(d.sum())-1e-12))
        answer.append(dict(control=method,datasets=len(d),mean_gain=float(d.mean()),interval95=np.quantile(boot,[.025,.975]).tolist(),
            wins=int(np.sum(d>1e-10)),ties=int(np.sum(abs(d)<=1e-10)),losses=int(np.sum(d< -1e-10)),p=(count+1)/100001))
    tests=sorted([r for r in answer if r['control'] in CONTROLS],key=lambda r:r['p']);running=0.
    for i,row in enumerate(tests):running=max(running,min(1.,row['p']*(len(tests)-i)));row['holm_p']=running
    return answer


def summarize():
    protocol=read(OUT/'protocol.json');rows=[];statuses=[];errors=[]
    for spec in protocol['cases']:
        folder=OUT/'cases'/spec['name']
        if not (folder/'historical_references.json').exists():continue
        statuses.extend(read(p) for p in folder.glob('*.DONE.json'))
        fingerprint={p.name:file_hash(p) for p in folder.glob('*.prediction.json')}
        fingerprint.update({p.name:file_hash(p) for p in folder.glob('*.DONE.json')})
        saved=folder/'evaluation.json'
        if saved.exists() and read(saved)['fingerprint']==fingerprint:
            evaluation=read(saved)
        else:
            try:evaluation=dict(rows=evaluate_case(folder),errors=[])
            except Exception:evaluation=dict(rows=[],errors=[dict(case=folder.name,error=traceback.format_exc())])
            evaluation['fingerprint']=fingerprint;atomic_json(saved,evaluation)
        rows.extend(evaluation['rows']);errors.extend(evaluation['errors'])
    fingerprint=sha256(json.dumps([(r['case'],r['method'],r['split_f1']) for r in rows],sort_keys=True).encode()).hexdigest()
    previous=read(OUT/'comparison.json') if (OUT/'comparison.json').exists() else {}
    comparisons=previous['paired'] if previous.get('fingerprint')==fingerprint else paired(rows)
    summaries=[]
    for condition in ('all','moderate','rapid','variable'):
        for method in NAMES:
            group=[r for r in rows if r['method']==method and (condition=='all' or r['scenario']==condition)]
            if not group:continue
            times=[r['seconds'] for r in group if r['seconds'] is not None]
            summaries.append(dict(condition=condition,method=method,datasets=len(group),split_f1=float(np.mean([r['split_f1'] for r in group])),
                exact_tree=float(np.mean([r['exact_tree'] for r in group])),median_seconds=float(np.median(times)) if times else None))
    complete=all(next((r['datasets'] for r in comparisons if r['control']==m),0)==180 for m in CONTROLS)
    result=dict(updated=time.strftime('%Y-%m-%d %H:%M:%S'),complete=complete,fingerprint=fingerprint,paired=comparisons,
        summaries=summaries,metrics=rows,statuses=statuses,evaluation_errors=errors,
        scope='Retrospective matched-DNA transfer; frozen unchanged fast method; no parameter selection on these outcomes')
    atomic_json(OUT/'comparison.json',result)
    fmt=lambda v:'—' if v is None else f'{v:.3f}'
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>快速版与区域积分：同一弱信号任务</title>
<style>body{font:16px/1.7 system-ui;max-width:1200px;margin:30px auto;padding:16px;background:#f5f8f6;color:#18332e}table{border-collapse:collapse;background:white;width:100%}td,th{padding:8px 12px;text-align:left;border-bottom:1px solid #dbe5df}.scroll{overflow:auto}a{color:#076e63}.status{padding:15px;background:#e0eee7;border-radius:10px}</style>
<h1>快速版能否胜任20／35面板的弱信号任务？</h1>'''
    html+=f'<p class="status">{"比较完成" if complete else "比较运行中"}；{result["updated"]}。结束 {len(statuses)}/720 项，成功 {sum(r["status"]=="success" for r in statuses)} 项。</p>'
    html+='<p>同一180组七材料DNA，每组48×250bp，低突变率、短分化枝与祖先大小变化。当前快速法保持上一轮实现和参数，不使用ROEF或真实树。ASTRAL重新使用完整基因树ML搜索和-R搜索强度；原20／35面板及旧外部结果完整保留。<a href="PROTOCOL.md">方案</a> · <a href="STATUS.json">状态</a> · <a href="comparison.json">全部结果</a></p>'
    for condition,title in [('all','全部180组'),('moderate','部分可辨分化'),('rapid','极短分化'),('variable','祖先群体大小变化')]:
        html+=f'<h2>{title}</h2><table><tr><th>方法</th><th>已完成数据</th><th>分支F1</th><th>整树正确率</th><th>总耗时中位秒</th></tr>'
        for s in summaries:
            if s['condition']==condition:html+=f'<tr><td>{NAMES[s["method"]]}</td><td>{s["datasets"]}</td><td>{s["split_f1"]:.3f}</td><td>{s["exact_tree"]:.3f}</td><td>{fmt(s["median_seconds"])}</td></tr>'
        html+='</table>'
    html+='<h2>相同数据集的配对差值</h2><p>正数表示快速版更好。区间按条件分层，以整组数据为单位配对重采样。未完成时仅供查看进度。</p><div class="scroll"><table><tr><th>对照</th><th>配对数据</th><th>快速版F1增益</th><th>95%区间</th><th>Holm p</th><th>胜/平/负</th></tr>'
    for row in comparisons:
        lo,hi=row['interval95'];html+=f'<tr><td>{NAMES[row["control"]]}</td><td>{row["datasets"]}/180</td><td>{row["mean_gain"]:.3f}</td><td>{lo:.3f}～{hi:.3f}</td><td>{fmt(row.get("holm_p"))}</td><td>{row["wins"]}/{row["ties"]}/{row["losses"]}</td></tr>'
    html+='</table></div><p>这是对已打开历史数据的固定方法迁移测试。旧积分方法若有并列候选，沿用原试验的平均评分，不挑选有利树。旧积分耗时因缓存和共享库口径不同，此处不填入。</p><h2>原生交流输出与数值复核</h2>'
    fast=[r for r in rows if r['method']=='fast_native']
    if fast:html+=f'<p>全部为无交流模拟；快速版在 {sum(r["events"]>0 for r in fast)}/{len(fast)} 组中返回交流。48→96点积分复核的最大分数变化为 {max(r["quadrature_max_difference"] for r in fast):.4g}。</p>'
    for r in statuses:
        if r['status']!='success':html+=f'<p>{escape(r["case"]+" / "+r["method"]+"："+r["status"])}</p>'
    for error in errors:html+='<pre>'+escape(error['case']+'\n'+error['error'])+'</pre>'
    html+='<p>检查点、实际命令与逐数据评分保存在cases和logs。关闭对话后继续运行，电脑重启后运行resume.ps1。</p></html>'
    temp=OUT/'report.partial.html';temp.write_text(html,encoding='utf8');os.replace(temp,OUT/'report.html')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','job','summarize']);p.add_argument('--case');p.add_argument('--method');a=p.parse_args()
    with threadpool_limits(1):
        if a.command=='prepare':prepare()
        elif a.command=='job':job(a.case,a.method)
        else:summarize()


if __name__=='__main__':main()
