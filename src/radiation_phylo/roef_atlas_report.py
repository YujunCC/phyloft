"""Standalone interactive evidence atlas; names are added after all fitting."""
from pathlib import Path
import json
import numpy as np
import networkx as nx


def summarize_atlas(atlas, alternate=None):
    metadata=atlas.get('metadata',[dict(reviewed_name=i,voucher='',study='') for i in atlas['ids']])
    units=[];edges=[];source_counts={};unresolved=[]
    for source,result in atlas['sources'].items():
        source_counts[source]=dict(materials=len(result['active']),populations=len(set(atlas['populations'][i] for i in result['active'])),
            unresolved=len(result.get('unresolved',[])),variable_sites=result.get('variable_sites',0))
        alt=(alternate or {}).get('sources',{}).get(source,{})
        alt_edges={(e['a'],e['b']):e for e in alt.get('edges',[])}
        for e in result['edges']:
            other=alt_edges.get((e['a'],e['b']))
            consistent=other is not None if alternate is not None else None
            support=min(e['stability'] or 0,other['stability'] or 0) if other else (0 if alternate else e['stability'] or 0)
            edges.append({**e,'alignment_agreement':consistent,'joint_stability':support,
                'robust':bool(e['status']=='repeatable' and (alternate is None or (other and other['status']=='repeatable')))})
        for u in result['units']:
            best=None;jaccard=0.
            for v in alt.get('units',[]):
                a,b=set(u['members']),set(v['members']);score=len(a&b)/max(1,len(a|b))
                if score>jaccard:best=v;jaccard=score
            stable=u['status']=='repeatable' and (alternate is None or (jaccard>=.75 and best['status']=='repeatable'))
            units.append({**u,'robust':stable,'alternate_stability':best['stability'] if best else None,
                'alignment_jaccard':jaccard if alternate else None,
                'features':[{**atlas.get('coordinates',{}).get(source,[{}]*(j+1))[j],
                    'column_0based':j,'state':'ACGT'[int(np.argmax(np.array(p)-np.array(q)))]}
                    for j,p,q in zip(u['sites'],u['foreground'],u['background'])]})
        unresolved.extend(dict(source=source,**v) for v in result.get('unresolved',[]))
    names=sorted(set(r['reviewed_name'] for r in metadata))
    taxonomy=[]
    for name in names:
        ids=[i for i,r in enumerate(metadata) if r['reviewed_name']==name]
        related=[u['id'] for u in units if set(u['members'])&set(ids)]
        assigned={i for u in units if u['robust'] for i in u['members']}
        pops=set(atlas['populations'][i] for i in ids)
        taxonomy.append(dict(name=name,materials=ids,populations=len(pops),units=related,
            stable_core=sum(i in assigned for i in ids),
            action='单一采集块：保留名称，尚不能核验内部边界' if len(pops)<2 else
                   ('可检查核心成员与其余材料的差异' if set(ids)&assigned else '逐来源核对：现有特征未形成稳定完整单元')))
    # Spring-layout coordinates are for display, not genetic distances or times.
    # All reciprocal candidate edges participate, including edges hidden by filters.
    graph=nx.Graph();graph.add_nodes_from(range(len(metadata)))
    for e in edges:
        if e['reciprocal']:graph.add_edge(e['a'],e['b'],weight=.3+e['joint_stability'])
    active=[i for i in graph if graph.degree(i)]
    layout={}
    if active:
        pos=nx.spring_layout(graph.subgraph(active),seed=3791,iterations=90,weight='weight')
        for i,p in pos.items():layout[i]=[80+620*(float(p[0])+1)/2,60+520*(float(p[1])+1)/2]
    rest=[i for i in graph if i not in layout]
    for j,i in enumerate(rest):layout[i]=[760+(j%10)*19,45+(j//10)*22]
    return dict(metadata=metadata,ids=atlas['ids'],populations=atlas['populations'],sources=source_counts,
        units=units,edges=edges,unresolved=unresolved,taxonomy=taxonomy,layout=layout,
        stable_units=sum(u['robust'] for u in units),stable_directed_edges=sum(e['robust'] for e in edges),
        material_count=len(metadata),population_count=len(set(atlas['populations'])))


def write_report(atlas,path,*,alternate=None,benchmark=None):
    data=summarize_atlas(atlas,alternate);data['benchmark']=benchmark
    packed=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(TEMPLATE.replace('__DATA__',packed),encoding='utf8')
    return data


TEMPLATE=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ROEF · 分类证据图谱</title><style>
:root{--ink:#172c30;--muted:#607574;--line:#dce5de;--paper:#f6f8f2;--green:#258c73;--purple:#8450a8}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.65 'Microsoft YaHei',sans-serif}header,main{max-width:1460px;margin:auto;padding:26px 38px}header{padding-bottom:10px}h1{font-size:31px;letter-spacing:-1px;margin:10px 0}h2{font-size:21px;margin:0 0 12px}h3{font-size:16px;margin:12px 0}p{margin:10px 0}.eyebrow{letter-spacing:3px;color:var(--green);font-size:12px}.muted,small{color:var(--muted)}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:20px 0}.card,.panel{border:1px solid var(--line);border-radius:14px;background:white;padding:19px}.num{font-size:29px;font-weight:650}.tabs{display:flex;gap:8px;border-bottom:1px solid var(--line);padding-bottom:12px;flex-wrap:wrap}button,select,input{font:inherit;border:1px solid var(--line);border-radius:8px;background:white;padding:7px 11px;color:var(--ink)}button{cursor:pointer}button.on{background:var(--ink);color:white}input[type=search]{width:290px}label{white-space:nowrap;font-size:13px}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:16px 0}.grid{display:grid;grid-template-columns:minmax(0,2.4fr) minmax(300px,1fr);gap:18px}.details{max-height:720px;overflow:auto}svg{width:100%;min-height:500px}svg text{font-family:'Microsoft YaHei',sans-serif;font-size:12px}.legend span{margin-right:17px;font-size:12px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}.cp{background:var(--green)}.ITS{background:var(--purple)}.tag{display:inline-block;padding:2px 8px;border-radius:6px;background:#edf2ed;font-size:12px;margin:3px}.candidate{background:#f7eedb;color:#82612b}.good{background:#e2f2e9;color:#17624d}table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:10px 8px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted);font-weight:500}.scroll{overflow:auto}.list{display:grid;gap:12px}.unit{cursor:pointer}.unit:hover{border-color:var(--green)}.hidden{display:none}.facts{border-left:3px solid var(--green);padding-left:14px;margin:16px 0}a{color:var(--green)}.click{cursor:pointer;text-decoration:underline;text-underline-offset:3px}.members{line-height:1.9}footer{color:var(--muted);font-size:12px;padding:24px 0}.warn{background:#fcf4e5;padding:14px;border-radius:9px}@media(max-width:900px){header,main{padding:18px}.grid{grid-template-columns:1fr}.cards{grid-template-columns:repeat(2,1fr)}h1{font-size:25px}.details{max-height:none}input[type=search]{width:100%}}
</style><header><div class="eyebrow">ROEF / CLASSIFICATION EVIDENCE ATLAS</div><h1>联系、遗传单元与分类核验</h1><p class="muted">以材料记录证据，以已知居群／凭证块控制重复，以物种和变种名称核验结果。</p><div class="cards" id="cards"></div></header>
<main><nav class="tabs"><button class="on" data-tab="map">全局联系</button><button data-tab="units">遗传单元</button><button data-tab="taxonomy">分类核验</button><button data-tab="validation">方法与验证</button><button id="download">导出全部证据</button></nav>
<section id="map"><div class="controls"><input id="search" type="search" placeholder="搜索种名、变种、凭证或材料 ID"><select id="source"><option value="all">所有遗传来源</option><option value="cp">叶绿体</option><option value="ITS">ITS</option></select><label><input type="checkbox" id="stable" checked>仅显示跨比对可重复联系</label><label><input type="checkbox" id="allnodes" checked>保留全部材料</label></div>
<div class="grid"><div class="panel"><div class="legend"><span><i class="dot cp"></i>叶绿体联系</span><span><i class="dot ITS"></i>ITS 联系</span><span>灰点：当前没有可显示的区分性联系</span></div><svg id="network" viewBox="0 0 990 640" role="img" aria-label="全部材料的来源联系图"></svg><small>距离仅用于网络排版，没有遗传距离或时间刻度。连线显示来源内联系，交流方向未编码。右侧点阵按目录排列。切换来源或隐藏候选线时，位置保持不变；判断联系请查看连线和材料详情。</small></div><aside class="panel details" id="detail"></aside></div></section>
<section id="units" class="hidden"><p>单元由 DNA 发现，可以相互重叠。核心成员在未测诊断碱基取任意状态时，仍达到该签名的关联阈值；兼容材料目前仅部分匹配。</p><div class="list" id="unitlist"></div></section>
<section id="taxonomy" class="hidden"><p>名称来自已审定清单，拟合时不读取。此表给出逐个名称需要核验的问题，保留到变种层级。</p><div class="panel scroll"><table><thead><tr><th>审定名</th><th>材料／采集块</th><th>关联单元</th><th>分类工作建议</th></tr></thead><tbody id="taxbody"></tbody></table></div></section>
<section id="validation" class="hidden"><div class="panel"><h2>这次改变了什么</h2><div class="facts">完整来源证据负责判断联系；稀疏位点负责解释。单来源材料保留在图谱中。缺失造成的“分不开”以未分辨集合呈现，不再自动生成强联系。</div><p>缺口及其相邻位置按材料处理，其他材料在同列的正常碱基继续参与。瓦苇两套比对的第一套中，保留的叶绿体可变位置由43增至243，ITS由19增至103。48组独立的人工缺口观测压力测试中，高缺口条件的未见居群检索由54.3%增至76.3%；低缺口条件相近。这项测试检验观测删失，不模拟真实插缺演化。</p><p>同一来源内的多个片段共享一个来源身份。叶绿体和 ITS 各自建立参考联系，一个材料可以有不同的来源邻域。材料级参考保留细节；种名和变种名只在结果生成后注释。</p><p><b>可重复：</b>在64次重拟合中，整块留出查询材料所在的凭证／产地块，训练侧删除20%位置。联系在可比较的重拟合中至少80%再次进入近邻集合，至少有8次可比较，并在第二套比对中也满足条件。单元还需重发现的成员 Jaccard ≥ 0.75。</p><p><b>候选：</b>有当前数据的局部特征或联系，但未通过上述全部重复性要求。重复率衡量处理和材料变化下的稳定性；两套比对来自相同序列。</p><p><b>未分辨：</b>当前观测不足以把一小组参考从其余可比参考中明显区分出来。可以展开查看并列材料，也可以检查还缺哪些诊断位置。</p><h3>新居群验证：96组独立模拟</h3><div id="bench"></div><p>每组24个不同采样居群，18个训练、6个测试；真分组只用于评分。条件包含清晰分化、快速辐射、渐渗和高缺失。渐渗条件这里评价祖先单元检索，不评价交流事件恢复。</p><div class="warn">32位点新面板相对旧面板的平均增益尚未通过主要检验。完整证据版本优于普通距离，但已有参考模型也达到同等水平；本轮的重点成果是可用的全材料分类辅助输出与缺失证据处理。</div><h3>解释范围</h3><p>参考权重表示当前序列对参考模型的支持。单元表示来源内可重复特征组合。对物种边界的正式修改，还要结合形态、地理、花期和材料身份核验。凭证或产地信息不全时，软件只知道观测块，不能替代真实居群调查。</p></div></section>
<footer>独立单文件报告 · 所有交互在本机进行 · 历史推断模型已冻结，未参与本图谱拟合。</footer></main>
<script>const DATA=__DATA__;
const $=id=>document.getElementById(id),esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const nm=i=>DATA.metadata[i].reviewed_name.replace(/^Haworthia /,'H. '),label=i=>nm(i)+' · '+(DATA.metadata[i].voucher||DATA.ids[i]);
const link=i=>'<span class="click" data-material="'+i+'">'+esc(label(i))+'</span>';
let selected=null;const palette=['#258c73','#8450a8','#ca8746','#4b7cba','#a9556c'];const colors=Object.fromEntries(Object.keys(DATA.sources).map((s,i)=>[s,palette[i%palette.length]]));
$('source').innerHTML='<option value="all">所有遗传来源</option>'+Object.keys(DATA.sources).map(s=>'<option value="'+esc(s)+'">'+esc(s)+'</option>').join('');
$('cards').innerHTML=[[DATA.material_count,'材料观测'],[DATA.population_count,'凭证／已知产地块'],[Object.keys(DATA.sources).length,'主要遗传来源'],[DATA.stable_units,'跨比对可重复局部单元']].map(v=>'<div class="card"><div class="num">'+v[0]+'</div><small>'+v[1]+'</small></div>').join('');
function overview(){return '<h2>从一个材料开始</h2><p>点击点或搜索凭证，查看它的来源邻域、单元归属、实际诊断位点和未分辨集合。</p>'+Object.entries(DATA.sources).map(([s,v])=>'<p><span class="tag">'+esc(s)+'</span>'+v.materials+'份观测 / '+v.populations+'个采集块；'+v.variable_sites+'个可靠可变位置。'+v.unresolved+'份观测尚缺区分性联系。</p>').join('')+'<div class="facts">同一个名称下，不同材料可显示不同来源联系。分类核验表覆盖所有审定名。</div>';}
function draw(){const query=$('search').value.toLowerCase(),source=$('source').value,stable=$('stable').checked;
 const matches=new Set(DATA.ids.map((_,i)=>i).filter(i=>(label(i)+' '+DATA.ids[i]).toLowerCase().includes(query)));
 const edges=DATA.edges.filter(e=>(source==='all'||e.source===source)&&(!stable||e.robust));const linked=new Set(edges.flatMap(e=>[e.a,e.b]));
 let html='<text x="760" y="24" fill="#607574">其余材料 / 目录排列</text>';
 for(const e of edges){const a=DATA.layout[e.a],b=DATA.layout[e.b],focus=selected===null||e.a===selected||e.b===selected;
  if(e.a>e.b&&edges.some(v=>v.source===e.source&&v.a===e.b&&v.b===e.a))continue;
  html+='<line x1="'+a[0]+'" y1="'+a[1]+'" x2="'+b[0]+'" y2="'+b[1]+'" stroke="'+colors[e.source]+'" stroke-opacity="'+(focus?.55:.09)+'" stroke-width="'+(e.robust?1.8:.8)+'" '+(e.robust?'':'stroke-dasharray="3 3"')+'/>';}
 for(let i=0;i<DATA.ids.length;i++){if(!$('allnodes').checked&&!linked.has(i))continue;const p=DATA.layout[i],hit=matches.has(i),focus=query?hit:(selected===null||selected===i||edges.some(e=>e.a===selected&&e.b===i||e.b===selected&&e.a===i));
  html+='<circle data-material="'+i+'" cx="'+p[0]+'" cy="'+p[1]+'" r="'+(selected===i?7:query&&hit?5:3.3)+'" fill="'+(selected===i?'#d88337':linked.has(i)?'#254a43':'#bac5be')+'" opacity="'+(focus?1:.18)+'" style="cursor:pointer"><title>'+esc(label(i))+'</title></circle>';
  if(selected===i||(query&&hit&&matches.size<12))html+='<text x="'+(p[0]+8)+'" y="'+(p[1]-7)+'" fill="#172c30">'+esc(nm(i))+'</text>';}
 $('network').innerHTML=html;
 if(query&&matches.size){$('detail').innerHTML='<h3>找到 '+matches.size+' 份材料</h3><div class="members">'+[...matches].map(link).join('<br>')+'</div>';}else if(selected===null)$('detail').innerHTML=overview();}
function show(i){selected=Number(i);$('search').value='';switchTab('map');draw();const r=DATA.metadata[selected];
 let h='<h2>'+esc(nm(selected))+'</h2><p>'+esc(r.voucher||DATA.ids[selected])+'</p><small>'+esc(r.study)+' · '+esc(DATA.populations[selected])+'</small><p>'+esc(r.wild_locality||'没有可用的精细野外地点')+'</p>';
 const us=DATA.units.filter(u=>u.members.includes(selected)||u.compatible_members.includes(selected));h+='<h3>局部单元</h3>'+(us.length?us.map(u=>'<p><span class="tag '+(u.robust?'good':'candidate')+'">'+u.id+'</span>'+(u.members.includes(selected)?'核心成员':'部分兼容；缺失位置仍可改变判断')+'</p>').join(''):'<p>未识别到有足够诊断证据的单元归属。</p>');
 for(const source of Object.keys(DATA.sources)){const es=DATA.edges.filter(e=>e.a===selected&&e.source===source);h+='<h3>'+source+' 联系</h3>';
  if(es.length)h+=es.map(e=>'<p>'+link(e.b)+'<br><small>'+e.shared_variable_sites+'个共同可变位置；重复 '+e.hits+'/'+e.eligible+'；相对富集 '+e.relative_enrichment.toFixed(1)+'倍</small><br><span class="tag '+(e.robust?'good':'candidate')+'">'+(e.robust?'跨比对可重复':'候选联系')+'</span></p>').join('');
  else {const u=DATA.unresolved.find(v=>v.query===selected&&v.source===source);h+=u?'<p>未分辨：'+u.available_variable_sites+'个已测可靠可变位置，'+u.references.length+'份并列参考。</p><details><summary>展开参考集合</summary>'+u.references.map(link).join('<br>')+'</details>':'<p>没有足够的来源观测。</p>';}}
 h+='<details><summary>凭证与序列登录号</summary><p>'+esc(DATA.ids[selected])+'</p><p>'+esc(r.accessions||'')+'</p></details>';$('detail').innerHTML=h;}
function switchTab(tab){document.querySelectorAll('main>section').forEach(s=>s.classList.toggle('hidden',s.id!==tab));document.querySelectorAll('[data-tab]').forEach(b=>b.classList.toggle('on',b.dataset.tab===tab));}
document.addEventListener('click',e=>{const m=e.target.closest('[data-material]');if(m)show(m.dataset.material);const t=e.target.closest('[data-tab]');if(t)switchTab(t.dataset.tab);});
for(const id of ['search','source','stable','allnodes'])$(id).addEventListener(id==='search'?'input':'change',draw);
$('unitlist').innerHTML=DATA.units.map(u=>'<article class="panel"><h2>'+u.id+' <span class="tag '+(u.robust?'good':'candidate')+'">'+(u.robust?'跨比对可重复':'候选')+'</span></h2><p>'+u.population_count+'个采集块；'+u.sites.length+'个诊断位置。两比对重复率：'+Math.round(u.stability*100)+'% / '+(u.alternate_stability===null?'—':Math.round(u.alternate_stability*100)+'%')+'。</p><h3>核心材料</h3><div class="members">'+u.members.map(link).join('<br>')+'</div>'+(u.compatible_members.length?'<h3>仅部分兼容</h3><p>'+u.compatible_members.map(link).join('<br>')+'</p>':'')+'<details><summary>诊断位置及缺失证据区间</summary><p>'+u.features.map(f=>esc(f.marker||u.source)+':'+(f.alignment_column_1based||f.column_0based+1)+' '+f.state).join(' · ')+'</p><table><tr><th>材料</th><th>已测</th><th>诊断分数范围</th></tr>'+u.evidence_bounds.map(v=>'<tr><td>'+link(v.material)+'</td><td>'+v.calls+'/'+u.sites.length+'</td><td>'+v.lower.toFixed(2)+' 至 '+v.upper.toFixed(2)+'</td></tr>').join('')+'</table></details></article>').join('');
$('taxbody').innerHTML=DATA.taxonomy.map(t=>'<tr><td>'+esc(t.name)+'<details><summary>材料</summary>'+t.materials.map(link).join('<br>')+'</details></td><td>'+t.materials.length+' / '+t.populations+'</td><td>'+esc(t.units.join(', ')||'尚无')+'</td><td>'+esc(t.action)+'</td></tr>').join('');
const b=DATA.benchmark;if(b){const names={adaptive32:'新32位点自适应',static32:'同模型固定32位点',ROEF_geometry32:'旧ROEF几何32位点',full_reference:'完整参考证据',full_distance:'完整DNA距离'};$('bench').innerHTML='<div class="scroll"><table><tr><th>方法</th><th>总体</th><th>快速辐射</th><th>渐渗</th><th>高缺失</th></tr>'+Object.entries(names).map(([k,n])=>'<tr><td>'+n+'</td>'+['all','radiation','introgression','missing'].map(s=>'<td>'+(b.means[s][k]*100).toFixed(1)+'%</td>').join('')+'</tr>').join('')+'</table></div>';}
$('download').onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify(DATA,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='roef-evidence-atlas.json';a.click();URL.revokeObjectURL(u);};draw();
</script></html>'''
