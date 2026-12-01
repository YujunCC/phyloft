"""Paired results and evidence ledger for the local-history experiment."""
from pathlib import Path
from hashlib import sha256
from itertools import combinations
import json,sys
import numpy as np
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
from study import dump,SCENARIOS

OUT=ROOT/'results/local_history_pilot_2026-10-31'


def paired(rows,baseline,method='rate_linked_MSC',seed=1281103):
    rng=np.random.default_rng(seed);group={}
    for name in sorted(set(r['scenario'] for r in rows)):
        values=np.array([r['new'][method]['correct']-r['external'][baseline]['correct']
                         for r in rows if r['scenario']==name])
        group[name]=values
    boot=np.mean([x[rng.integers(0,len(x),size=(20000,len(x)))].mean(1) for x in group.values()],axis=0)
    all_values=np.concatenate(list(group.values()))
    win=int((all_values>0).sum());loss=int((all_values<0).sum())
    return dict(n=len(rows),mean_difference=float(np.mean([v.mean() for v in group.values()])),
                ci95=np.quantile(boot,[.025,.975]).tolist(),
                ci_family95_three=np.quantile(boot,[.05/6,1-.05/6]).tolist(),
                wins=win,losses=loss,ties=int((all_values==0).sum()),
                two_sided_discordance_p=float(binomtest(win,win+loss,.5).pvalue) if win+loss else 1.,
                resampling='Independent complete datasets, stratified by the fixed simulation conditions')


def confirmation():
    external=json.loads((OUT/'confirmation/external_summary.json').read_text())
    rows=[]
    for ex in external['cases']:
        r=json.loads((OUT/'confirmation'/ex['folder']/'result.json').read_text())
        rows.append(dict(scenario=r['scenario'],folder=ex['folder'],new=r['scores'],external=ex['scores']))
    summary=[]
    for s in SCENARIOS:
        group=[r for r in rows if r['scenario']==s]
        summary.append(dict(scenario=s,n=len(group),
            new_accuracy=float(np.mean([r['new']['rate_linked_MSC']['correct'] for r in group])),
            external_accuracy={m:float(np.mean([r['external'][m]['correct'] for r in group]))
                               for m in group[0]['external']},
            paired={m:paired(group,m) for m in ['IQTREE_concat','IQTREE_ASTRAL_collapsed','CASTER']}))
    overall=dict(new_accuracy=float(np.mean([r['new']['rate_linked_MSC']['correct'] for r in rows])),
        external_accuracy={m:float(np.mean([r['external'][m]['correct'] for r in rows])) for m in rows[0]['external']},
        paired={m:paired(rows,m) for m in ['IQTREE_concat','IQTREE_ASTRAL_collapsed','CASTER']})
    qrows=[];differences=[]
    for r in rows:
        path=OUT/'quadrature/simulation/order5'/r['folder']/'result.json'
        if not path.exists():continue
        q=json.loads(path.read_text());old=json.loads((OUT/'confirmation'/r['folder']/'result.json').read_text())
        qrows.append(dict(**{k:v for k,v in r.items() if k!='new'},new=q['scores']))
        differences.append(dict(folder=r['folder'],
            max_support_difference=float(np.max(np.abs(np.array(q['pure_support'])-old['supports']['rate_linked_MSC']))),
            changed_best=int(np.argmax(q['pure_support']))!=old['scores']['rate_linked_MSC']['best']))
    audit=dict(n=len(qrows),changed_best=sum(r['changed_best'] for r in differences),
        mean_max_support_change=float(np.mean([r['max_support_difference'] for r in differences])),
        paired={m:paired(qrows,m) for m in ['IQTREE_concat','IQTREE_ASTRAL_collapsed','CASTER']})
    return dict(n=len(rows),failures=external['failures'],scenarios=summary,overall=overall,
                deterministic_audit=audit)


def public():
    result=[]
    for p in sorted((OUT/'heliconius').glob('rate_triple_*/result.json')):
        base=json.loads(p.read_text());row=dict(triple=p.parent.name,taxa=base['taxa'],levels={})
        raw=OUT/'heliconius'/p.parent.name.replace('rate_','')/'result.json'
        if raw.exists():
            r=json.loads(raw.read_text());row['levels']['MC256_homogeneous']=r
        row['levels']['MC256_rates']=base
        for name,qpath in [('MC2048_rates',OUT/'integration_audit/heliconius'/p.parent.name/'result.json')]+[
            (f'quadrature{o}',OUT/f'quadrature/public/order{o}'/p.parent.name/'result.json') for o in (3,5,7,9)]:
            if qpath.exists():row['levels'][name]=json.loads(qpath.read_text())
        row['levels']={name:{k:r[k] for k in ('mixture_selected','pure_support','mixture_mass',
             'heldout_chromosome_delta_mean','heldout_chromosome_delta_se')} for name,r in row['levels'].items()}
        result.append(row)
    return dict(triples=result,
        counts_by_level={level:sum(r['levels'].get(level,{}).get('mixture_selected',False) for r in result)
            for level in sorted(set(k for r in result for k in r['levels']))},
        input=json.loads((OUT/'heliconius/inputs.json').read_text()),
        baselines=json.loads((OUT/'heliconius/external/result.json').read_text()))


def stress():
    p=OUT/'stress/summary.json'
    if not p.exists():return None
    d=json.loads(p.read_text());ex=OUT/'stress/external_summary.json'
    if not ex.exists():return d
    external=json.loads(ex.read_text());mapping={r['folder']:r for r in external['cases']}
    result=[]
    for r in d['summary']:
        group=[x for x in d['cases'] if x['scenario']==r['scenario']]
        matched=[(x,mapping[f"{x['scenario']}.{x['replicate']:03d}"]) for x in group
                 if f"{x['scenario']}.{x['replicate']:03d}" in mapping]
        r=dict(r);r['external_n']=len(matched)
        if matched:r['external_accuracy']={m:float(np.mean([x['scores'][m]['correct'] for _,x in matched]))
                                          for m in matched[0][1]['scores']}
        result.append(r)
    return dict(summary=result,external_failures=external['failures'])


def main():
    result=dict(confirmation=confirmation(),public=public(),stress=stress(),
        pulse=json.loads((OUT/'pulse_mechanism/summary.json').read_text())['summary'])
    profile=OUT/'confirmation/profile_summary.json'
    if profile.exists():
        values=json.loads(profile.read_text())['cases'];rows=[]
        for v in values:
            r=json.loads((OUT/'confirmation'/v['folder']/'result.json').read_text())
            rows.append(dict(scenario=r['scenario'],folder=v['folder'],new=r['scores'],external=v['scores']))
        result['profile_controls']=dict(n=len(rows),
            accuracy={m:float(np.mean([r['external'][m]['correct'] for r in rows])) for m in rows[0]['external']},
            paired={m:paired(rows,m) for m in rows[0]['external']},
            optimizer_nonconvergence=sum(v['optimizer_nonconvergence'] for v in values))
    fresh=OUT/'ancestral_confirmation/summary.json'
    if fresh.exists():
        records=json.loads(fresh.read_text())['cases'];rows=[]
        for r in records:
            ex=dict(constant_ancestor=r['scores']['rate_linked_MSC'])
            pp=OUT/'ancestral_confirmation'/f"{r['scenario']}.{r['replicate']:03d}"/'profile_baseline/result.json'
            if pp.exists():ex.update(json.loads(pp.read_text())['scores'])
            ep=pp.parent.parent/'external/result.json'
            if ep.exists():ex.update(json.loads(ep.read_text())['scores'])
            rows.append(dict(scenario=r['scenario'],new=r['scores'],external=ex))
        common=set.intersection(*(set(r['external']) for r in rows))
        result['ancestral_confirmation']=dict(n=len(rows),
            new_accuracy=float(np.mean([r['new']['ancestral_MSC']['correct'] for r in rows])),
            by_scenario=[dict(scenario=s,
                new_accuracy=float(np.mean([r['new']['ancestral_MSC']['correct'] for r in rows if r['scenario']==s])),
                baselines={m:float(np.mean([r['external'][m]['correct'] for r in rows if r['scenario']==s])) for m in sorted(common)})
                for s in sorted(set(r['scenario'] for r in rows))],
            paired={m:paired(rows,m,method='ancestral_MSC') for m in sorted(common)})
    shared=OUT/'shared/summary.json'
    if shared.exists():result['shared']=json.loads(shared.read_text())
    dump(OUT/'analysis.json',result)
    code={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
          for p in Path(__file__).parent.glob('*.py')}
    code['tests/test_local_history_pilot.py']=sha256((ROOT/'tests/test_local_history_pilot.py').read_bytes()).hexdigest()
    dump(OUT/'reproducibility.json',dict(source_sha256=code,python=str(Path(sys.executable)),
        publication='Local research only; no repository or external upload',
        frozen_formal_source='Existing src/radiation_phylo code unchanged; prototypes live under research/local_history_pilot',
        independent_simulations=dict(development=480,confirmation=720,pulse_mechanism=192,stress=180,
                                    ancestral_confirmation=240 if fresh.exists() else 0,
                                    shared=len(result.get('shared',{}).get('cases',[]))),
        counting='Rate variants and integration refinements reuse the same simulated data; not additional replicates'))
    print(json.dumps(result['confirmation']['overall'],indent=2))


if __name__=='__main__':main()
