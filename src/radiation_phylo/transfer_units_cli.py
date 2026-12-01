"""Reproducible fit/predict interface for replicated evolutionary factors."""
from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .replication_gate import replication_gate
from .transfer_factors import discover_factors,empirical_scan_budget,factor_stability
from .dense_components import DenseContrast,distill_predictive,propose_sets,fit_many


def read_fasta(path):
    labels=[];seq=[];current=[]
    for line in Path(path).read_text(encoding='utf8').splitlines():
        if line.startswith('>'):
            if labels:seq.append(''.join(current).upper())
            name=line[1:].strip().split()
            if not name:raise ValueError('Every FASTA sequence needs an identifier')
            labels.append(name[0]);current=[]
        elif line.strip():current.append(line.strip())
    if labels:seq.append(''.join(current).upper())
    if not seq or not seq[0] or len(set(map(len,seq)))!=1:raise ValueError('FASTA must contain equally aligned nonempty sequences')
    if len(set(labels))!=len(labels):raise ValueError('FASTA identifiers must be unique')
    lookup=np.full(256,4,np.uint8)
    for i,c in enumerate('ACGT'):lookup[ord(c)]=i
    encoded=lookup[np.array([list(s.encode('ascii')) for s in seq],np.uint8)]
    return labels,encoded


def read_blocks(path,columns):
    obj=json.loads(Path(path).read_text(encoding='utf8'))
    if isinstance(obj,list):blocks=np.asarray(obj)
    else:
        blocks=np.full(columns,-1,int)
        for b,item in enumerate(obj['blocks']):
            start,end=item['start'],item['end']
            if start<0 or end>columns or start>=end or np.any(blocks[start:end]>=0):raise ValueError('Block intervals must be valid, disjoint 0-based half-open intervals')
            blocks[start:end]=b
    if blocks.ndim!=1 or len(blocks)!=columns or np.any(np.asarray(blocks)==-1):raise ValueError('Every alignment column needs one inherited-block identifier')
    return np.unique(blocks,return_inverse=True)[1]


def dump(path,obj):
    def safe(a):
        if isinstance(a,dict):return {k:safe(v) for k,v in a.items()}
        if isinstance(a,(list,tuple)):return [safe(v) for v in a]
        if isinstance(a,np.ndarray):return safe(a.tolist())
        if isinstance(a,np.generic):return safe(a.item())
        if isinstance(a,float) and not np.isfinite(a):return None
        return a
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(safe(obj),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def fit(args):
    threadpool_limits(limits=args.threads);start=time.perf_counter();labels,x=read_fasta(args.alignment)
    blocks=read_blocks(args.blocks,x.shape[1]);meta={} if not args.metadata else json.loads(Path(args.metadata).read_text(encoding='utf8'))
    # Only explicit locality/voucher blocks and study labels are consumed.
    # Names and taxonomic fields in a supplied manifest have no model role.
    groups={}
    for i,label in enumerate(labels):groups.setdefault(str(meta.get(label,{}).get('block',label)),[]).append(i)
    reps=np.array([max(ids,key=lambda i:((x[i]<4).sum(),-i)) for ids in groups.values()])
    if len(reps)<8:raise ValueError('At least 8 independent sampling blocks are required')
    studies=np.array([str(meta.get(labels[i],{}).get('study','study0')) for i in reps]);training=x[reps]
    gate=replication_gate(training,blocks,strata=studies,permutations=199,seed=args.seed+200000)
    models=[];audit=[];calibration=None;selection=getattr(args,'selection','calibrated');weights=np.ones(1)
    if gate['p']<=.05:
        candidates=discover_factors(training,blocks,seed=9129)
        if selection=='predictive':
            from .predictive_factor_ensemble import fit_predictive_ensemble
            other=fit_many(training,propose_sets(training,blocks,proposal_mode='distance'),blocks,tau=2.,departure=.1)
            keys={np.packbits(m.members).tobytes() for m in candidates}
            candidates.extend(m for m in other if m.members.sum()>=3 and np.packbits(m.members).tobytes() not in keys)
            panels=[distill_predictive(m,seed=6299)[0][:args.max_sites] for m in candidates]
            weights,opt,_=fit_predictive_ensemble(training,candidates,blocks,diagnostic_panels=panels)
            if not opt['success']:raise RuntimeError('Predictive weight optimization failed: '+opt.get('message',''))
            keep=weights[1:]>=.01;calibration={'selection':'predictive mixture','weights':weights.tolist(),'optimization':opt}
        else:
            keep,calibration=empirical_scan_budget(training,blocks,candidates,strata=studies,seed=args.seed+11,permutations=args.permutations)
        stability=factor_stability(training,blocks,candidates,seed=args.seed+12,replicates=args.resamples)
        for c,k,s in zip(candidates,keep,stability):
            selected=bool(k and (s['frequency'] or 0)>=.8)
            audit.append({'members':[labels[i] for i in reps[c.members]],'predictive_score':c.score,
                'selection_pass':bool(k),'stability':s,'selected':selected})
            if selected or selection=='predictive':models.append(c)
        if selection!='predictive':weights=np.r_[0.,np.ones(len(models))/max(1,len(models))] if models else np.ones(1)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);arrays={};ledger=[]
    for k,m in enumerate(models):
        panel,history=distill_predictive(m,seed=6299);panel=panel[:args.max_sites]
        prefix=f'U{k+1:03d}'
        for name,value in [('sites',m.sites),('blocks',m.blocks),('foreground',m.foreground),('background',m.background),('panel',panel),('tau',np.array(m.tau)),('departure',np.array(m.departure))]:arrays[prefix+'_'+name]=value
        panel_kl=history[len(panel)-1] if len(panel) else None
        ledger.append({'unit':prefix,'training_members':[labels[i] for i in reps[m.members]],'score':m.score,
            'diagnostic_columns_0based':panel.tolist(),'distillation_kl':panel_kl,
            'distillation_target_met':bool(panel_kl is not None and panel_kl<=.005),'full_variable_sites':len(m.sites),
            'tau':m.tau,'departure':m.departure})
        if selection=='predictive':
            ledger[-1].update(predictive_weight=float(weights[k+1]),contributes=bool(weights[k+1]>=.01),
                repeatable=bool(weights[k+1]>=.01 and (stability[k]['frequency'] or 0)>=.8),stability=stability[k])
        else:ledger[-1].update(predictive_weight=float(weights[k+1]),contributes=True,repeatable=True)
    arrays['weights']=weights;arrays['training_ids']=np.array([labels[i] for i in reps]);arrays['training_memberships']=np.array([m.members for m in models],bool).reshape(len(models),len(reps))
    arrays['contributing_factors']=np.array([r['contributes'] for r in ledger],bool);arrays['repeatable_factors']=np.array([r['repeatable'] for r in ledger],bool)
    arrays['alignment_columns']=np.array(x.shape[1]);arrays['factor_count']=np.array(len(models));np.savez_compressed(out/'model.npz',**arrays)
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),Path(__file__).with_name('dense_components.py'),
        Path(__file__).with_name('transfer_factors.py'),Path(__file__).with_name('replication_gate.py'),Path(__file__).with_name('predictive_factor_ensemble.py')]}
    dump(out/'fit.json',{'method':'replicated overlapping evolutionary factors 1.0','parameters':{k:v for k,v in vars(args).items() if k!='func'},
        'selection':selection,'materials':len(labels),'independent_sampling_blocks':len(reps),'columns':x.shape[1],
        'inherited_blocks':len(np.unique(blocks)),'global_replication':gate,'calibration':calibration,
        'factors':ledger,'candidate_ledger':audit,'taxonomy_input':False,'source_sha256':hashes,
        'alignment_sha256':hashlib.sha256(Path(args.alignment).read_bytes()).hexdigest(),'seconds':time.perf_counter()-start})
    print(json.dumps({'factors':len(models),'contributing_factors':int(arrays['contributing_factors'].sum()),'repeatable_factors':int(arrays['repeatable_factors'].sum()),'global_replication_p':gate['p'],'out':str(out)},ensure_ascii=False))


def predict(args):
    labels,x=read_fasta(args.alignment);arrays=np.load(args.model,allow_pickle=False);columns=int(arrays['alignment_columns'])
    if x.shape[1]!=columns:raise ValueError('New sequences must use exactly the fitted alignment coordinates')
    rows=[];calls=[]
    for k in range(int(arrays['factor_count'])):
        key=f'U{k+1:03d}';sites=arrays[key+'_sites'];blocks=arrays[key+'_blocks'];panel=arrays[key+'_panel']
        model=DenseContrast(np.zeros(0,bool),sites,blocks,arrays[key+'_foreground'],arrays[key+'_background'],float(arrays[key+'_tau']),float(arrays[key+'_departure']),0.,np.zeros((0,len(sites))))
        call,score,local=model.predict(x,sites=panel)
        calls.append(call==1)
        for i,label in enumerate(labels):rows.append({'sample':label,'factor':key,'decision':{1:'associated',0:'excluded',-1:'unknown'}[int(call[i])],
            'contributes':bool(arrays['contributing_factors'][k]),'repeatable':bool(arrays['repeatable_factors'][k]),
            'predictive_weight':float(arrays['weights'][k+1]),'log_odds_evidence':float(score[i]),'observed_selected_sites':int((x[i,panel]<4).sum()),'inherited_block_evidence':local[i].tolist()})
    memberships=arrays['training_memberships'];weights=arrays['weights'][1:]
    numerator=(memberships.T*weights[None,:])@np.array(calls).reshape(len(weights),len(x))
    denominator=memberships.T@weights
    affinity=np.divide(numerator,denominator[:,None],out=np.zeros_like(numerator),where=denominator[:,None]>0)
    links=[{'sample':label,'reference':str(reference),'weighted_association':float(affinity[j,i])} for i,label in enumerate(labels)
        for j,reference in enumerate(arrays['training_ids']) if denominator[j]>0 and affinity[j,i]>=.5]
    dump(args.out,{'samples':labels,'factors':int(arrays['factor_count']),
        'status':'predictions_available' if int(arrays['factor_count']) else 'no_qualified_factors',
        'predictions':rows,'reference_associations':links,'alignment_columns':columns,'taxon_labels_assigned':False})
    print('Predictions saved to',args.out)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('fit');p.add_argument('--alignment',required=True);p.add_argument('--blocks',required=True)
    p.add_argument('--metadata');p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=129029)
    p.add_argument('--permutations',type=int,default=99);p.add_argument('--resamples',type=int,default=50)
    p.add_argument('--max-sites',type=int,default=128);p.add_argument('--threads',type=int,default=1);p.set_defaults(func=fit)
    p.add_argument('--selection',choices=['calibrated','predictive'],default='calibrated')
    p=sub.add_parser('predict');p.add_argument('--alignment',required=True);p.add_argument('--model',required=True);p.add_argument('--out',required=True);p.set_defaults(func=predict)
    args=parser.parse_args()
    if args.command=='fit' and (args.max_sites<2 or args.permutations<9 or args.resamples<5 or args.threads<1):
        parser.error('Use at least 2 sites, 9 permutations, 5 resamples and 1 thread')
    args.func(args)

if __name__=='__main__':main()
