// Exercise the offline report in a JS VM; no browser or server is required.
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const html = fs.readFileSync(process.argv[2], 'utf8'), elements = {};
for (const [, id] of html.matchAll(/id="([^"]+)"/g)) {
  elements[id] = {value:'', checked:false, hidden:false, attributes:{}, listeners:{}, textContent:'',
    set innerHTML(s) { this.markup=s; const first=s.match(/<option(?: value="([^"]*)")?>([^<]*)/); if(first)this.value=first[1]??first[2]; },
    get innerHTML() { return this.markup||''; },
    setAttribute(k,v){this.attributes[k]=v;}, addEventListener(k,cb){this.listeners[k]=cb;}, classList:{toggle(){}}};
}
const listeners = {}, ctx = {console, document:{getElementById:i=>elements[i],querySelectorAll:()=>[],
  addEventListener:(k,cb)=>(listeners[k]??=[]).push(cb)}};
vm.createContext(ctx);
new vm.Script(html.match(/<script>([\s\S]*?)<\/script>/)[1]).runInContext(ctx);
const run=s=>vm.runInContext(s,ctx);
assert.equal(elements.title.textContent,run('D.title'));
let pathsChecked=0;
if(run('Boolean(A)')) {
  elements.candidates.checked=true; ctx.drawMap();
  const svg=elements['map-svg'].innerHTML;
  assert.equal((svg.match(/<circle data-sample=/g)||[]).length,run('A.ids.length'));
  assert(svg.indexOf('data-layer="connections"')>svg.indexOf('<circle cx='));
  for(const [,j,path] of svg.matchAll(/<path data-edge="(\d+)" d="([^"]+)"/g)){
    const coords=path.match(/-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/g).map(Number);
    assert.deepEqual(coords.slice(0,2),Array.from(run(`A.display.positions[edges[${j}].a]`)));
    assert.deepEqual(coords.slice(-2),Array.from(run(`A.display.positions[edges[${j}].b]`))); pathsChecked++;
  }
  for(const source of run('Object.keys(A.sources)')){
    elements.source.value=source;elements.source.listeners.change();
    assert(run(`edges.every(e=>e.source===${JSON.stringify(source)})`));
  }
  elements.source.value='all';ctx.showSample(0);
  assert(elements.detail.innerHTML.includes(run('esc(A.metadata[0].reviewed_name)')));
  elements.search.value='__nonexistent_sample__';elements.search.listeners.input();ctx.drawMap();
  elements.reset.listeners.click();
}
for(const source of run('Object.keys(D.backbones)')){
  elements['tree-source'].value=source;ctx.drawTree();
  assert.equal((elements['tree-svg'].innerHTML.match(/<text /g)||[]).length,run(`D.backbones[${JSON.stringify(source)}].ids.length`));
}
console.log(JSON.stringify({passed:true,pathsChecked,trees:run('Object.keys(D.backbones).length'),
  scope:'JavaScript VM, source filtering, sample detail, exact SVG endpoints and tree leaf coverage; no browser rendering'}));
