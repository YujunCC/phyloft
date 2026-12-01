"""One-call experimental source-relation and population-history inference."""
import argparse
from html import escape
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .unified_history import SourceBatch, UnifiedConfig, fit, fit_paired_panel


def json_text(obj):
    def encode(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    return json.dumps(obj, ensure_ascii=False, indent=2, default=encode)


def timed_newick(history, labels):
    """The inferred scaffold's branch lengths are coalescent-time differences."""
    from .coherent_history import nodes
    tree = history['tree']; n = len(labels)
    ages = {}; cursor = 0
    for t in nodes(tree):
        if isinstance(t, int): continue
        ages[str(t)] = float(history['ages'][cursor]); cursor += 1
    def render(t, parent=None):
        if isinstance(t, int):
            body = "'" + labels[t].replace("'", "''") + "'"; age = 0.
        else:
            age = ages[str(t)]; body = '(' + ','.join(render(ch, age) for ch in t) + ')'
        return body + ('' if parent is None else ':' + format(parent-age, '.9g'))
    return render(tree) + ';'


def report_html(result, title='统一联系—历史原型'):
    """Self-contained common-history and posterior-source views."""
    payload = dict(material_ids=result['material_ids'], candidates=[dict(history=r['history'],event=r['event'],
        gamma=r['fit']['gamma'],rho=r['fit']['rho']) for r in result['candidates']],selected=result['selected'],
        source_ids=result['source_relations']['source_ids'],posterior=result['source_relations']['posterior'],
        ess=result['source_relations']['effective_genealogies'],resolution=result['resolution'],
        test_conditioning=result['test_conditioning'],search=result['search'],guide=result['guide']['kind'])
    data = json_text(payload).replace('<', '\\u003c')
    return '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'''+escape(title)+'''</title>
<style>body{font:16px/1.65 system-ui,sans-serif;max-width:1200px;margin:30px auto;padding:0 22px;color:#243442;background:#f7f8fa}h1{font-size:26px}.box{background:white;border:1px solid #d7e0e7;border-radius:9px;padding:18px;margin:16px 0}select{font-size:15px;padding:6px;max-width:390px}svg{width:100%;min-height:360px}label{margin-right:18px}.small{font-size:14px;color:#546474}text{font:14px system-ui,sans-serif}code{font-size:13px}summary{cursor:pointer}</style>
<h1>'''+escape(title)+'''</h1><p>共同历史图决定分化骨架和交流；来源联系显示同一历史下、各份 DNA 支持的基因亲缘。</p>
<div class="box"><label>历史候选 <select id="history"></select></label><label>来源联系 <select id="source"><option value="-1">关闭</option></select></label><div class="small" id="status"></div><svg id="plot" viewBox="0 0 1100 570" role="img" aria-label="推断的共同历史与来源联系"></svg><p class="small">灰线：推断骨架，横向距离表示拟合的时间。橙色箭头：所选候选的交流事件，方向从供体到接收方。蓝色弧线：所选来源后验中最强的三对基因联系，弧线粗细表示联系强度。两者分别回答历史事件与该来源的亲缘关系。来源后验对应程序最终选中的历史；查看其他候选时关闭来源叠加。</p></div>
<div class="box"><b>结果范围</b><p id="scope"></p><p id="resolution"></p><p id="guide" class="small"></p><details><summary>查看完整推断对象</summary><pre id="raw" style="white-space:pre-wrap;max-height:400px;overflow:auto"></pre></details></div>
<script>const d='''+data+''';const h=document.getElementById('history'),s=document.getElementById('source'),svg=document.getElementById('plot');
for(let i=0;i<d.candidates.length;i++){let o=document.createElement('option');o.value=i;o.textContent=(i===d.selected?'最终选择 · ':'候选 '+i+' · ')+(d.candidates[i].event?'含一次交流':'树');h.append(o)}h.value=d.selected;
for(let i=0;i<d.source_ids.length;i++){let o=document.createElement('option');o.value=i;o.textContent=d.source_ids[i];s.append(o)}
document.getElementById('scope').textContent='覆盖 '+d.material_ids.length+' 个输入采样单位、'+d.source_ids.length+' 个独立遗传来源；搜索 0 或 1 次交流。当前版本保持材料为独立末端，尚未联合推断材料所属居群。';
document.getElementById('resolution').textContent='候选集合的交流判断：'+({'supported':'保留候选全部包含交流','tree_retained':'保留候选均为树','unresolved':'树与交流图均被保留','few_sources_unresolved':'独立来源较少，尚不能确定交流','insufficient_validation_sources':'独立验证来源不足，未计算历史候选置信集合'}[d.resolution.contact_presence]||d.resolution.contact_presence);
document.getElementById('guide').textContent='搜索引导：'+d.guide+'；预测检验：'+d.test_conditioning;
document.getElementById('raw').textContent=JSON.stringify(d,null,2);
function draw(){let k=+h.value,c=d.candidates[k],a=c.history.ages,ix=0,n=d.material_ids.length,m=new Map(),list=[],order=[];
function leafOrder(t){if(Number.isInteger(t))order.push(t);else{leafOrder(t[0]);leafOrder(t[1])}}leafOrder(c.history.tree);
function build(t){if(Number.isInteger(t)){let v={id:t,mask:1<<t,age:0,y:65+80*order.indexOf(t)};m.set(v.mask,v);return v}let l=build(t[0]),r=build(t[1]),v={mask:l.mask|r.mask,age:a[ix++],y:(l.y+r.y)/2,l,r};m.set(v.mask,v);list.push(v);return v}let root=build(c.history.tree),x=t=>60+520*(1-t/root.age),out='<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#c76b15"/></marker></defs>';
for(let v of list){out+=`<path d="M${x(v.age)},${v.l.y} V${v.r.y}" stroke="#657986" fill="none" stroke-width="2"/>`;for(let q of [v.l,v.r])out+=`<path d="M${x(v.age)},${q.y} H${x(q.age)}" stroke="#657986" fill="none" stroke-width="2"/>`}
for(let i=0;i<n;i++){let y=m.get(1<<i).y,parts=d.material_ids[i].split(' · ');out+=`<circle cx="580" cy="${y}" r="4" fill="#354c5b"/><text x="596" y="${y+5}"><tspan>${esc(parts[0])}</tspan>${parts.length>1?'<tspan x="596" dy="18" fill="#61727e">'+esc(parts.slice(1).join(' · '))+'</tspan>':''}</text>`}
if(c.event){let r=m.get(c.event.recipient_mask),q=m.get(c.event.donor_mask),xx=x(c.event.time),yy=(q.y+r.y)/2+18;out+=`<path d="M${xx},${q.y} L${xx},${r.y}" stroke="#c76b15" stroke-width="3" marker-end="url(#arrow)"/><rect x="${xx-71}" y="${yy-15}" width="65" height="22" fill="white" opacity=".95"/><text x="${xx-68}" y="${yy}" fill="#a9540d">γ=${c.gamma.toFixed(2)}</text>`}
let source=+s.value;if(k!==d.selected){source=-1;s.disabled=true}else s.disabled=false;
if(source>=0){let mat=d.posterior[source],pairs=[],placed=[];for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)pairs.push([mat[i][j],i,j]);pairs.sort((a,b)=>b[0]-a[0]);for(let [v,i,j]of pairs.slice(0,3)){let yi=m.get(1<<i).y,yj=m.get(1<<j).y,yy=(yi+yj)/2;while(placed.some(z=>Math.abs(z-yy)<16))yy+=18;placed.push(yy);out+=`<path d="M1020,${yi} Q${1050+15*Math.abs(j-i)},${(yi+yj)/2} 1020,${yj}" fill="none" stroke="#3487ab" opacity=".7" stroke-width="${1+8*v}"><title>${esc(d.material_ids[i])} ↔ ${esc(d.material_ids[j])}: ${v.toFixed(3)}</title></path><text x="1025" y="${yy}" text-anchor="end">${v.toFixed(2)}</text>`}}
for(let i=0;i<=4;i++){let age=root.age*i/4;out+=`<text x="${x(age)-12}" y="530">${age.toFixed(2)}</text>`}out+='<text x="60" y="558">时间（相对共祖单位；不是年份）</text>';svg.innerHTML=out;
document.getElementById('status').textContent=(k===d.selected?'程序最终选中的历史':'查看备选历史')+(source>=0?'；来源后验有效谱系数约 '+d.ess[source].toFixed(1):'');}
function esc(t){return String(t).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')}h.onchange=draw;s.onchange=draw;draw();</script></html>'''


def read_npz(path):
    with np.load(path, allow_pickle=False) as a:
        if 'dna' in a:
            dna = a['dna']
            batches = [SourceBatch('genome', (dna,), tuple(f'locus{i}' for i in range(len(dna))))]
            n = dna.shape[1]
        elif 'cp' in a and 'ITS' in a:
            n = len(a['cp'])
            # All four plastid markers occupy ONE independently inherited row.
            raw = [a[k][None] for k in sorted(a.files) if k.startswith('cp_raw_')]
            cp = tuple(raw) if raw else (a['cp'][None],)
            batches = [SourceBatch('plastid', cp, ('plastid',), clock='plastid'),
                       SourceBatch('ITS', (a['ITS'][None],), ('ITS',), clock='ITS')]
        else:
            raise ValueError('NPZ needs dna[source,material,position] or cp/ITS[material,position]')
        key = 'material_ids' if 'material_ids' in a else 'ids'
        ids = a[key].astype(str).tolist() if key in a else [f'unit{i}' for i in range(n)]
    return batches, ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True); p.add_argument('--out', required=True)
    p.add_argument('--mode', choices=['distance','one_way','feedback'], default='one_way')
    p.add_argument('--budget', type=int, default=32); p.add_argument('--power', type=int, default=11)
    p.add_argument('--evaluation-power', type=int, default=15); p.add_argument('--threads', type=int, default=1)
    p.add_argument('--outgroup', type=int); p.add_argument('--seed', type=int, default=370103)
    p.add_argument('--target-ids', nargs='+', help='Explicit 4..6 historical target IDs within a paired cp/ITS reference cohort; trains actual ROEF-DR internally')
    args = p.parse_args(); batches, labels = read_npz(args.data)
    cfg = UnifiedConfig(mode=args.mode,proposal_budget=args.budget,power=args.power,
        evaluation_power=args.evaluation_power,seed=args.seed)
    with threadpool_limits(args.threads):
        if args.target_ids:
            with np.load(args.data, allow_pickle=False) as a:
                if 'cp' not in a or 'ITS' not in a:
                    raise ValueError('--target-ids requires a paired cp/ITS reference NPZ')
                if any(s not in labels for s in args.target_ids):
                    raise ValueError('Unknown historical target ID')
                ix = [labels.index(s) for s in args.target_ids]
                r = fit_paired_panel(a['cp'], a['ITS'], ix, material_ids=labels,
                                    outgroup=args.outgroup, config=cfg, progress=print)
        else:
            r = fit(batches,material_ids=labels,outgroup=args.outgroup,config=cfg,progress=print)
    dest=Path(args.out); dest.mkdir(parents=True,exist_ok=False)
    (dest/'result.json').write_text(json_text(r),encoding='utf8')
    chosen=r['candidates'][r['selected']]
    (dest/'scaffold.nwk').write_text(timed_newick(chosen['history'],r['material_ids']),encoding='utf8')
    (dest/'report.html').write_text(report_html(r),encoding='utf8')
    print('Saved',dest/'report.html')


if __name__ == '__main__': main()
