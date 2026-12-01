"""Offline sample-level workbench for generic inputs and optional source trees."""
from pathlib import Path
import json
import numpy as np
from .software_io import plain
from .roef_atlas_report import summarize_atlas


def write_workbench(path, *, atlas=None, backbones=None, title='遗传联系与分类核验'):
    summary = summarize_atlas(atlas) if atlas else None
    if summary:
        # Coordinates arrange samples within taxon circles; line endpoints are samples.
        groups = {}
        for i, row in enumerate(summary['metadata']):
            groups.setdefault(row.get('reviewed_name') or summary['ids'][i], []).append(i)
        boxes = []
        columns = max(1, int(np.ceil(np.sqrt(len(groups)))))
        max_count = max(map(len, groups.values()), default=1)
        radius = max(90., np.sqrt(max_count) * 17 + 35)
        step = radius * 2 + 42
        positions = {}
        for j, (name, members) in enumerate(groups.items()):
            cx, cy = radius + 30 + (j % columns) * step, radius + 30 + (j // columns) * step
            for k, i in enumerate(members):
                angle = k * 2.399963
                r = np.sqrt((k + .5) / len(members)) * (radius - 39)
                positions[i] = [round(cx + np.cos(angle) * r, 2), round(cy + 12 + np.sin(angle) * r, 2)]
            boxes.append(dict(name=name, members=members, x=cx, y=cy, radius=radius))
        summary['display'] = dict(boxes=boxes, positions=positions,
            width=columns*step+18, height=int(np.ceil(len(groups)/columns))*step+18)
    payload = json.dumps(plain(dict(atlas=summary, backbones=backbones or {}, title=title)),
                         ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    Path(path).write_text(TEMPLATE.replace('__PAYLOAD__', payload), encoding='utf8')


TEMPLATE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>遗传联系与分类核验</title>
<style>*{box-sizing:border-box}body{font:15px/1.7 system-ui,'Microsoft YaHei',sans-serif;color:#243c37;background:#f5f5ef;margin:0}header,main{max-width:1500px;padding:25px;margin:auto}h1{font-size:29px;margin:0}h2{font-size:20px}p{margin:8px 0}.muted{color:#61756d;font-size:13px}nav,.controls{display:flex;gap:10px;flex-wrap:wrap;margin:18px 0}button,input,select{font:inherit;border:1px solid #d9e2d8;background:#fffefb;color:inherit;padding:7px 11px;border-radius:7px}button{cursor:pointer}button.active{background:#285f4e;color:white}.layout{display:grid;grid-template-columns:minmax(0,3fr) minmax(260px,1fr);gap:18px}.panel{background:#fffefa;border:1px solid #d9e2d8;border-radius:12px;padding:16px}.scroll{max-height:760px;overflow:auto}svg{width:100%;min-width:850px;height:auto}aside{max-height:820px;overflow:auto}aside button{display:block;text-align:left;width:100%;margin:6px 0}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:10px;text-align:left;border-bottom:1px solid #d9e2d8}.card{border-bottom:1px solid #d9e2d8;padding:12px 0}[hidden]{display:none!important}svg [data-sample],svg [data-edge]{cursor:pointer}code{overflow-wrap:anywhere}a{color:#28735c}@media(max-width:900px){.layout{grid-template-columns:1fr}header,main{padding:16px}}</style>
<header><h1 id="title"></h1><p>从具体样本出发，查看共享特征、来源关系与分类边界。</p><p class="muted">材料是观测；已知居群控制重复；物种和变种名称用于核验与汇总。</p><nav><button data-tab="map">样本联系</button><button data-tab="units">共享特征</button><button data-tab="trees">关系骨架</button><button data-tab="names">名称核验</button><button data-tab="guide">阅读说明</button></nav></header>
<main><section id="map"><div class="controls"><select id="source"></select><label><input id="candidates" type="checkbox">显示待确认联系</label><label><input id="labels" type="checkbox">显示样本编号</label><input id="search" placeholder="搜索名称或样本编号"><button id="reset">取消突出</button><button id="export">保存当前图</button></div><div class="layout"><div class="panel scroll"><svg id="map-svg"></svg></div><aside id="detail" class="panel"></aside></div><p class="muted">浅色圆归拢同一审核名称的样本；线直接连接具体样本，点击线可查两端。位置和线长用于排版。</p></section>
<section id="units" hidden></section><section id="trees" hidden><div class="controls"><select id="tree-source"></select><button id="download-tree">保存Newick</button></div><p id="tree-info" class="muted"></p><div class="panel scroll"><svg id="tree-svg"></svg></div></section>
<section id="names" hidden></section><section id="guide" hidden class="panel"><h2>怎样阅读</h2><p>联系表示两份样本在某一种DNA资料中有区分性联系。实线通过预设重拟合重复性要求，虚线为待确认联系。</p><p>共享特征组可以重叠。核心成员在未测诊断碱基取任意状态时仍达到签名阈值；部分兼容成员只有部分匹配。重现率描述重新拟合中的重复性。</p><p>关系骨架由区域谱系积分评分选出，保留竞争拓扑。图中枝长按层级排布；拓扑没有年代或遗传距离刻度。</p><p>名称核验列出值得检查的材料范围；形态、花期与分布资料可作为注释加入。自动核验表使用分子结果提示问题，人工分类处理应另行记录。</p><p>叶绿体多个片段应合为一个连锁来源。独立核区域可分别输入。联系、骨架与历史事件各自有不同的统计含义。</p></section></main>
<script>const D=__PAYLOAD__,A=D.atlas,$=i=>document.getElementById(i),esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const colors=['#327d68','#8a639e','#a97838','#397cab','#ab6471'];let selected=null,pair=null,edges=[];
const label=i=>A.metadata[i].reviewed_name+' · '+(A.metadata[i].voucher||A.ids[i]);
const sampleButton=i=>'<button data-sample="'+i+'">'+esc(label(i))+'</button>';
$('title').textContent=D.title;
function tab(name){for(const n of ['map','units','trees','names','guide'])$(n).hidden=n!==name;document.querySelectorAll('[data-tab]').forEach(b=>b.classList.toggle('active',b.dataset.tab===name));}
function download(data,name,type){const u=URL.createObjectURL(new Blob([data],{type})),a=document.createElement('a');a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);}
function showSample(i){selected=i;pair=null;$('search').value='';tab('map');drawMap();}
function drawMap(){if(!A){$('detail').textContent='本次运行仅生成了关系骨架。';return;}const source=$('source').value,q=$('search').value.toLowerCase(),display=A.display;
const seen=new Set();edges=A.edges.filter(e=>(source==='all'||e.source===source)&&($('candidates').checked||e.robust)).filter(e=>{const k=e.source+':'+[e.a,e.b].sort((a,b)=>a-b);if(seen.has(k))return false;seen.add(k);return true;});
const focus=new Set(q?A.ids.map((_,i)=>i).filter(i=>(label(i)+' '+A.ids[i]).toLowerCase().includes(q)):pair?[pair.a,pair.b]:selected!==null?[selected]:[]),focused=!!q||pair!==null||selected!==null;
const on=e=>!focused||(pair?e.source===pair.source&&[e.a,e.b].every(i=>focus.has(i)):focus.has(e.a)||focus.has(e.b));
const connected=new Set(focus);for(const e of edges)if(on(e)){connected.add(e.a);connected.add(e.b);}
let bg='',lines='',text='',points='';for(let j=0;j<display.boxes.length;j++){const b=display.boxes[j];bg+='<circle cx="'+b.x+'" cy="'+b.y+'" r="'+b.radius+'" fill="hsl('+(j*137.5%360)+' 35% 94%)" stroke="hsl('+(j*137.5%360)+' 25% 65%)"/>';text+='<text x="'+b.x+'" y="'+(b.y-b.radius+22)+'" text-anchor="middle" font-size="12" fill="#243c37"><title>'+esc(b.name)+'</title>'+esc(b.name.length>34?b.name.slice(0,32)+'…':b.name)+'</text>';}
edges.forEach((e,j)=>{const a=display.positions[e.a],b=display.positions[e.b],color=colors[Object.keys(A.sources).indexOf(e.source)%colors.length];lines+='<path data-edge="'+j+'" d="M '+a[0]+' '+a[1]+' Q '+((a[0]+b[0])/2+9)+' '+((a[1]+b[1])/2-9)+' '+b[0]+' '+b[1]+'" fill="none" stroke="'+color+'" stroke-width="'+(focused&&on(e)?2.4:1.3)+'" opacity="'+(focused?(on(e)?.9:.035):.45)+'" '+(e.robust?'':'stroke-dasharray="4 4"')+'><title>'+esc(label(e.a)+' ↔ '+label(e.b)+' · '+e.source)+'</title></path>';});
for(let i=0;i<A.ids.length;i++){const p=display.positions[i];points+='<circle data-sample="'+i+'" cx="'+p[0]+'" cy="'+p[1]+'" r="'+(focus.has(i)?5:3.7)+'" fill="'+(focus.has(i)?'#bf743c':'#375e4f')+'" stroke="white" opacity="'+(focused&&!connected.has(i)?.25:1)+'"><title>'+esc(label(i))+'</title></circle>';if($('labels').checked||focus.has(i))points+='<text data-sample="'+i+'" x="'+(p[0]+6)+'" y="'+(p[1]-5)+'" font-size="9" fill="#243c37" stroke="#fffefa" stroke-width="2" paint-order="stroke">'+esc(A.metadata[i].voucher||A.ids[i])+'</text>';}
$('map-svg').setAttribute('viewBox','0 0 '+display.width+' '+display.height);$('map-svg').innerHTML='<rect width="100%" height="100%" fill="#fffefa"/><g>'+bg+'</g><g data-layer="connections">'+lines+'</g><g>'+text+points+'</g>';
if(pair){$('detail').innerHTML='<h2>这对样本的联系</h2>'+sampleButton(pair.a)+'<p>↕ '+esc(pair.source)+'</p>'+sampleButton(pair.b)+'<p>'+(pair.robust?'反复检查仍出现':'待确认')+'</p><p>'+pair.shared_variable_sites+'个可比较的变化位置</p>';}
else if(selected!==null){const m=A.metadata[selected],links=edges.filter(e=>e.a===selected||e.b===selected);$('detail').innerHTML='<h2>'+esc(m.reviewed_name)+'</h2><p>'+esc(m.voucher||A.ids[selected])+'</p><p>'+esc(m.study||'')+'</p><h3>当前联系</h3>'+links.map(e=>'<div class="card"><p>'+esc(e.source)+'</p>'+sampleButton(e.a===selected?e.b:e.a)+'</div>').join('')+'<h3>序列与采集记录</h3><p>'+esc(m.accessions||'')+'</p><p>'+esc(m.wild_locality||'')+'</p>';}
else $('detail').innerHTML='<h2>'+A.material_count+'份材料</h2><p>当前显示'+edges.length+'条样本联系。</p><p>点击样本看相关材料；点击线看两端样本及DNA资料。各来源可分别筛选。</p><p class="muted">'+Object.keys(A.sources).map((s,j)=>'<span style="color:'+colors[j%colors.length]+'">● '+esc(s)+'</span>').join('　')+'</p>';}
function drawTree(){const r=D.backbones[$('tree-source').value];if(!r){$('tree-info').textContent='本次运行未生成关系骨架。';return;}let row=0,maxDepth=0;const visit=(t,depth)=>{maxDepth=Math.max(maxDepth,depth);if(Number.isInteger(t))return{tip:t,y:30+(row++)*25,depth};const c=t.map(x=>visit(x,depth+1));return{c,y:(c[0].y+c[1].y)/2,depth};},root=visit(r.tree,0);let lines='',labels='';function render(n,parent){const x=n.tip!==undefined?570:30+n.depth*480/(maxDepth+1);if(parent)lines+='<path d="M '+parent.x+' '+parent.y+' V '+n.y+' H '+x+'" fill="none" stroke="#608173"/>';if(n.c)n.c.forEach(c=>render(c,{x,y:n.y}));else labels+='<text x="582" y="'+(n.y+4)+'" font-size="13">'+esc(r.ids[n.tip])+'</text>';};render(root);$('tree-svg').setAttribute('viewBox','0 0 1200 '+Math.max(350,row*25+60));$('tree-svg').innerHTML=lines+labels;$('tree-info').textContent=r.ids.length+'个显示末端，'+r.quartets+'个四材料比较，'+r.independent_regions+'个独立区域；'+r.ties.length+'张搜索中发现的并列树。枝长按层级显示。';}
if(A){$('source').innerHTML='<option value="all">所有DNA来源</option>'+Object.keys(A.sources).map(s=>'<option value="'+esc(s)+'">'+esc(s)+'</option>').join('');$('units').innerHTML='<h2>共享特征组</h2>'+A.units.map(u=>'<article class="panel card"><h3>'+esc(u.id)+' · '+esc(u.source)+'</h3><p>'+(u.robust?'重拟合中可重复':'待确认')+'；'+u.members.length+'份核心材料</p>'+u.members.map(sampleButton).join('')+'<p>诊断位置（从1计数）：'+u.features.map(f=>(f.column_0based+1)+':'+f.state).join('，')+'</p></article>').join('');$('names').innerHTML='<h2>按审核名称核验</h2><div class="panel"><table><tr><th>名称</th><th>材料</th><th>关联特征组</th><th>核验建议</th></tr>'+A.taxonomy.map(r=>'<tr><td>'+esc(r.name)+'</td><td>'+r.materials.map(sampleButton).join('')+'</td><td>'+r.units.map(esc).join(', ')+'</td><td>'+esc(r.action)+'</td></tr>').join('')+'</table></div>';}
$('tree-source').innerHTML=Object.keys(D.backbones).map(s=>'<option>'+esc(s)+'</option>').join('');
document.addEventListener('click',e=>{const t=e.target.closest('[data-tab]');if(t)tab(t.dataset.tab);const s=e.target.closest('[data-sample]');if(s)showSample(Number(s.dataset.sample));const edge=e.target.closest('[data-edge]');if(edge){pair=edges[Number(edge.dataset.edge)];selected=null;$('search').value='';drawMap();}});
for(const id of ['source','candidates','labels'])$(id).addEventListener('change',()=>{pair=null;drawMap();});$('search').addEventListener('input',()=>{pair=null;selected=null;drawMap();});$('reset').addEventListener('click',()=>{pair=null;selected=null;$('search').value='';drawMap();});$('tree-source').addEventListener('change',drawTree);
$('export').addEventListener('click',()=>{const copy=$('map-svg').cloneNode(true);copy.setAttribute('xmlns','http://www.w3.org/2000/svg');download(new XMLSerializer().serializeToString(copy),'sample_connections.svg','image/svg+xml');});$('download-tree').addEventListener('click',()=>{const r=D.backbones[$('tree-source').value];if(r)download(r.newick,'backbone.nwk','text/plain');});drawMap();drawTree();tab(A?'map':'trees');</script></html>'''
