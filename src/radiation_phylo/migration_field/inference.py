"""Calibrated deterministic inference on the fixed backbone ((a,b),(c,d)).

All fitting uses training regions. Selection and calibration use disjoint
regions; the test partition enters only after the choice has been frozen.
The experimental full-quartet integrator remains outside this release core.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from . import __version__
from .episode import BOUNDS_BASE
from .shared_episode import SharedEpisodeLikelihood, describe as episode_description, reciprocal_counts
from .shared_field import SharedFieldLikelihood, fit_shared_field, initial as field_initial


@dataclass(frozen=True)
class Config:
    seed: int = 28101
    maxiter: int = 120
    order: int = 12
    root_order: int = 6
    score_order: int = 16
    score_root_order: int = 10
    audit_order: int = 32
    audit_root_order: int = 18
    segments: int = 3
    sparse: float = .01
    fused: float = .002
    presence_se: float = 2.
    phase_se: float = 1.
    profile: str = "adaptive"

    def validate(self):
        if self.profile not in ("baseline", "adaptive"):
            raise ValueError("profile must be baseline or adaptive")
        if not 1 <= self.segments <= 4:
            raise ValueError("Use one to four migration segments")
        if min(self.maxiter, self.order, self.root_order, self.score_order,
               self.score_root_order, self.audit_order, self.audit_root_order) < 1:
            raise ValueError("Positive optimization/integration budgets required")
        if (self.audit_order < self.score_order or
                self.audit_root_order < self.score_root_order or
                not np.isfinite([self.sparse,self.fused,self.presence_se,self.phase_se]).all() or
                min(self.sparse,self.fused,self.presence_se,self.phase_se) < 0):
            raise ValueError("Ordered audit accuracy and finite nonnegative penalties required")
        return self


def validate_counts(counts_a, counts_b):
    a,b = np.asarray(counts_a),np.asarray(counts_b)
    if (a.ndim != 2 or a.shape[1] != 5 or b.shape != a.shape or len(a)%2 or
            not np.isfinite(a).all() or not np.isfinite(b).all() or
            np.any(a<0) or np.any(b<0) or np.any(a!=np.floor(a)) or np.any(b!=np.floor(b))):
        raise ValueError("Two paired (2 x regions) by 5 integer count matrices required")
    n=len(a)//2
    if n < 16:
        raise ValueError("At least 16 independent regions are needed for four disjoint partitions")
    lengths=np.vstack([a[:n].sum(1),a[n:].sum(1),b[:n].sum(1),b[n:].sum(1)])
    if np.any(lengths<1) or not np.all(lengths==lengths[0]):
        raise ValueError("The four views of a region must contain the same called sites")
    return a.astype(np.int64),b.astype(np.int64)


def split_regions(n, seed):
    if n<16:raise ValueError("At least sixteen regions required")
    ids=np.random.default_rng(seed).permutation(n)
    train=n//2;select=n//8;cal=n//8
    return dict(train=ids[:train],selection=ids[train:train+select],
                calibration=ids[train+select:train+select+cal],
                test=ids[train+select+cal:])


def subset(a,b,ids):
    n=len(a)//2
    return tuple(c.reshape(2,n,5)[:,ids].reshape(-1,5) for c in (a,b))


def paired_evidence(candidate,reference,threshold=1., numerical_error=0.):
    a,b=np.asarray(candidate,float),np.asarray(reference,float)
    if a.ndim!=1 or a.shape!=b.shape or len(a)<2 or not np.isfinite(a-b).all():
        raise ValueError("Paired finite regional scores of length >= 2 required")
    d=a-b;se=float(np.std(d,ddof=1)/np.sqrt(len(d)));gain=float(d.mean())
    return dict(gain=gain,se=se,n=len(d),threshold_se=float(threshold),
                numerical_error=float(numerical_error),
                retained=bool(gain > threshold*se+numerical_error+1e-10))


def select_one_se(candidates):
    usable=[c for c in candidates if c.get("success",False)]
    if not usable:raise RuntimeError("No converged candidate available")
    best=max(usable,key=lambda c:np.mean(c["selection_scores"]))
    eligible=[]
    for c in usable:
        ev=paired_evidence(best["selection_scores"],c["selection_scores"])
        if ev["gain"]<=ev["se"]+1e-10:eligible.append(c)
    chosen=min(eligible,key=lambda c:(c["complexity"],-np.mean(c["selection_scores"]),c["label"]))
    return chosen,[c["label"] for c in eligible]


def calibrate_choice(baseline,field,null,scores,config,numerical_errors=None):
    """A rejected field always returns the same calibrated baseline."""
    errors={} if numerical_errors is None else numerical_errors
    presence=paired_evidence(scores[baseline["label"]],scores[null["label"]],
                             config.presence_se,errors.get((baseline["label"],null["label"]),0.))
    base=baseline if presence["retained"] else null
    diagnostics=dict(presence=presence,baseline=base["label"])
    if field is None:return base,diagnostics
    field_presence=paired_evidence(scores[field["label"]],scores[null["label"]],
                        config.presence_se,errors.get((field["label"],null["label"]),0.))
    phase=paired_evidence(scores[field["label"]],scores[base["label"]],
                        config.phase_se,errors.get((field["label"],base["label"]),0.))
    diagnostics.update(field_presence=field_presence,phase=phase)
    return (field if field_presence["retained"] and phase["retained"] else base),diagnostics


def fit_episode(likelihood,kind,direction,maxiter=120):
    base=np.array([np.log(.7),.12,.2,np.log(.012),0.,0.])
    bounds=[BOUNDS_BASE[0],(.02,.85),(.02,.85),*BOUNDS_BASE[2:]]
    if kind=="null":starts=[base, np.array([np.log(1.2),.25,.3,np.log(.02),.4,-.3])]
    elif kind=="pulse":
        bounds +=[(.025,.995),(np.log(.005),np.log(5.))]
        starts=[np.r_[base,t,np.log(.5)] for t in (.35,.8)]
    elif kind=="band":
        bounds +=[(.025,.98),(.04,.998),(np.log(.005),np.log(5.))]
        starts=[np.r_[base,lo,hi,np.log(.5)] for lo,hi in ((.25,.9),(.4,.65))]
    else:raise ValueError(kind)
    cons=[]
    if kind!="null":
        C=np.zeros((2+(kind=="band"),len(bounds)))
        C[0,6]=C[1,6]=1.;C[0,1]=C[1,2]=-1.
        rhs=np.full(len(C),.004)
        if kind=="band":C[2,7]=1.;C[2,6]=-1.;rhs[2]=.01
        cons=[LinearConstraint(C,rhs,np.inf)]
    trials=[];began=time.perf_counter()
    def objective(x):
        v,g=likelihood.value_gradient(x,kind,direction)
        return -v,-g
    for start in starts:
        r=minimize(objective,start,jac=True,method="SLSQP",bounds=bounds,constraints=cons,
                   options=dict(maxiter=maxiter,ftol=1e-8))
        feasible=not cons or bool(np.all(C@r.x>=rhs-1e-7))
        trials.append(dict(parameters=r.x.tolist(),loss=float(r.fun),success=bool(r.success and feasible),
                           message=str(r.message),iterations=int(r.nit)))
    converged=[t for t in trials if t["success"] and np.isfinite(t["loss"])]
    if not converged:
        start=np.array(min(trials,key=lambda t:t["loss"])["parameters"])
        r=minimize(objective,start,jac=True,method="SLSQP",bounds=bounds,constraints=cons,
                   options=dict(maxiter=maxiter*2,ftol=1e-8))
        feasible=not cons or bool(np.all(C@r.x>=rhs-1e-7))
        trial=dict(parameters=r.x.tolist(),loss=float(r.fun),success=bool(r.success and feasible),
                   message=str(r.message),iterations=int(r.nit))
        trials.append(trial)
        if trial["success"]:converged.append(trial)
    best=min(converged or trials,key=lambda t:t["loss"])
    return dict(**best,label=f"{kind}_{direction}",family="episode",kind=kind,direction=direction,
                complexity={"null":0,"pulse":2,"band":3}[kind],trials=trials,
                seconds=time.perf_counter()-began)


def field_fit(data,k,config,starts,fixed=None,sparse=0.,fused=0.,mask=None):
    l=SharedFieldLikelihood(*data,k,config.order,config.root_order,mask)
    result=fit_shared_field(l,sparse,fused,config.maxiter,starts,fixed)
    # A feasible iterate can still be unconverged. Retry rather than selecting it.
    if not result["success"]:
        result=fit_shared_field(l,sparse,fused,config.maxiter*2,
                                 [np.array(result["parameters"])],fixed)
    result.update(label="constant_bidirectional" if k==1 else "field",family="field" if k>1 else "constant",
                  complexity=int(l.mask.sum())+(2 if k==1 else 0))
    return result


def score(candidate,data,order,root_order):
    if candidate["family"]=="episode":
        return SharedEpisodeLikelihood(*data,order,root_order).evaluate(candidate["parameters"],
                       candidate["kind"],candidate["direction"],True)
    likelihood=SharedFieldLikelihood(*data,candidate["segments"],order,root_order,candidate["mask"])
    return likelihood.evaluate(candidate["parameters"],True)


def model_description(candidate):
    if candidate["family"]!="episode":return candidate["model"]
    old=episode_description(candidate["parameters"],candidate["kind"],candidate["direction"])
    result={k:old[k] for k in ("root","split_a","split_b","mu","rate_a","rate_b")}
    result.update(breaks=[],eta_ab=[],eta_ba=[],pulse=candidate["kind"]=="pulse")
    if candidate["kind"]!="null":
        result.update(breaks=[old["lo"],old["hi"]],
                      eta_ab=[old["eta"] if candidate["direction"]==0 else 0.],
                      eta_ba=[old["eta"] if candidate["direction"]==1 else 0.])
    return result


def graph(candidate,taxa):
    m=model_description(candidate)
    nodes=[dict(id=name,label=label,time=0.) for name,label in zip(("a","b","c","d"),taxa)]
    nodes += [dict(id="A",label="ancestor A",time=m["split_a"]),
              dict(id="B",label="ancestor B",time=m["split_b"]),dict(id="root",label="root",time=m["root"])]
    edges=[dict(source=s,target=t,kind="ancestry") for s,t in
           (("root","A"),("root","B"),("A","a"),("A","b"),("B","c"),("B","d"))]
    for j,(lo,hi) in enumerate(zip(m["breaks"][:-1],m["breaks"][1:])):
        for key,source,target in (("eta_ab","B","A"),("eta_ba","A","B")):
            amount=m[key][j]
            if amount>.05:
                edges.append(dict(source=source,target=target,kind="migration",lo=lo,hi=hi,
                                  cumulative_hazard=amount,forward_genetic_contribution=True,
                                  pulse=m.get("pulse",False)))
    return dict(type="time-annotated demographic contact graph",fixed_backbone="((a,b),(c,d))",
                time_unit="root-population pairwise coalescent time; no calendar calibration",
                nodes=nodes,edges=edges,model=m)


def infer(counts_a,counts_b,taxa,config=None,region_ids=None,cache=None):
    config=(config or Config()).validate()
    a,b=validate_counts(counts_a,counts_b)
    if len(taxa)!=4 or len(set(taxa))!=4:raise ValueError("Four distinct ordered taxon labels required")
    n=len(a)//2
    ids=[str(i) for i in range(n)] if region_ids is None else list(map(str,region_ids))
    if len(ids)!=n or len(set(ids))!=n:raise ValueError("Unique region identifiers required")
    partitions=split_regions(n,config.seed)
    data={key:subset(a,b,v) for key,v in partitions.items() if key!="test"}
    began=time.perf_counter();candidates=[];failures=[]
    source_hash=hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()
    signature=hashlib.sha256(a.tobytes()+b.tobytes()+json.dumps(
        [__version__,source_hash,asdict(config),list(taxa),ids],sort_keys=True).encode()).hexdigest()
    if cache is not None:
        cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
        marker=cache/"input_signature.json"
        if marker.exists() and json.loads(marker.read_text())["sha256"]!=signature:
            raise ValueError("Output cache belongs to different data or configuration")
        marker.write_text(json.dumps(dict(sha256=signature)),encoding="utf-8")
    def cached(label,fn):
        path=cache/(label+".json") if cache else None
        if path and path.exists():return json.loads(path.read_text(encoding="utf-8"))
        value=fn();value["label"]=label
        if path:
            temporary=path.with_suffix(".tmp");temporary.write_text(json.dumps(value,indent=2),encoding="utf-8")
            temporary.replace(path)
        return value
    def add(label,fn):
        try:
            c=cached(label,fn)
            if not c["success"]:
                failures.append(dict(label=label,error="Optimizer did not converge"));return None
            c["selection_scores"]=score(c,data["selection"],config.score_order,config.score_root_order).tolist()
            candidates.append(c);return c
        except (ValueError,RuntimeError,ArithmeticError) as e:
            failures.append(dict(label=label,error=str(e)));return None
    training=SharedEpisodeLikelihood(*data["train"],config.order,config.root_order)
    null=add("null_0",lambda:fit_episode(training,"null",0,config.maxiter))
    if null is None:raise RuntimeError("No converged null fit; inspect data or increase maxiter")
    for kind in ("pulse","band"):
        for direction in (0,1):
            add(f"{kind}_{direction}",lambda kind=kind,direction=direction:
                fit_episode(training,kind,direction,config.maxiter))
    z=np.array(null["parameters"])
    x=field_initial(1);x[:6]=z;x[6:8]=[max(z[1:3])+.015,.98]
    add("constant_bidirectional",lambda:field_fit(data["train"],1,config,[x]))
    baseline,compatible=select_one_se(candidates)
    baseline_cal={c["label"]:score(c,data["calibration"],config.score_order,config.score_root_order)
                  for c in (baseline,null)}
    initial_choice,_=calibrate_choice(baseline,None,null,baseline_cal,config)
    field=None
    if config.profile=="adaptive" and initial_choice["label"]!=null["label"] and config.segments>1:
        k=config.segments
        # Grid anchors come only from the selected training fit, not simulation truth.
        s=np.array(baseline["parameters"][:6]);lo=max(s[1:3])+.015
        grid=np.linspace(lo,.98,k+1)
        initial=field_initial(k);initial[:6]=s;initial[6:7+k]=grid
        fixed={6+j:float(t) for j,t in enumerate(grid)}
        alternate=initial.copy();alternate[7+k:]=np.log(.5)
        fields=[]
        for fused in sorted(set((0.,config.fused))):
            label=f"field_tv{fused:g}"
            c=add(label,lambda fused=fused:field_fit(data["train"],k,config,[initial,alternate],fixed,config.sparse,fused))
            if c is None:continue
            fields.append(c)
            eta=np.exp(np.array(c["parameters"])[7+k:]).reshape(2,k)
            for threshold in (.05,.15):
                mask=eta>threshold
                pr=add(f"{label}_mask{threshold:g}",lambda c=c,mask=mask,fused=fused:
                       field_fit(data["train"],k,config,[np.array(c["parameters"])],fixed,config.sparse,fused,mask))
                if pr:fields.append(pr)
        if fields:field,_=select_one_se(fields)
    tested={c["label"]:c for c in (baseline,null,field) if c is not None}
    medium={label:score(c,data["calibration"],config.score_order,config.score_root_order) for label,c in tested.items()}
    dense={label:score(c,data["calibration"],config.audit_order,config.audit_root_order) for label,c in tested.items()}
    errors={(a,b):abs(float(np.mean(dense[a]-dense[b])-np.mean(medium[a]-medium[b])))
            for a in tested for b in tested}
    chosen,calibration=calibrate_choice(baseline,field,null,dense,config,errors)
    baseline_choice,_=calibrate_choice(baseline,None,null,dense,config,errors)
    # Freeze before touching test counts or evaluating their scores.
    frozen=dict(selected=chosen["label"],baseline=baseline_choice["label"],
                signature=signature,calibration=calibration)
    if cache:(cache/"selection_frozen.json").write_text(json.dumps(frozen,indent=2),encoding="utf-8")
    test=subset(a,b,partitions["test"])
    evaluation={label:score(c,test,config.audit_order,config.audit_root_order)
                for label,c in {chosen["label"]:chosen,baseline_choice["label"]:baseline_choice}.items()}
    d=evaluation[chosen["label"]]-evaluation[baseline_choice["label"]]
    rng=np.random.default_rng(config.seed+1)
    bootstrap=d[rng.integers(0,len(d),(2000,len(d)))].mean(1)
    return dict(version=__version__,method="calibrated sparse bidirectional migration field",
        observation="four regional triplet marginals; composite likelihood",fixed_backbone=list(taxa),
        config=asdict(config),data_signature=signature,source_sha256=source_hash,regions=n,
        partition_ids={key:[ids[i] for i in v] for key,v in partitions.items()},
        selected=chosen,baseline=baseline_choice,compatible_baselines=compatible,
        calibration=calibration,candidates=candidates,failed_candidates=failures,
        graph=graph(chosen,taxa),seconds=time.perf_counter()-began,
        test_scores={k:v.tolist() for k,v in evaluation.items()},
        test_delta=dict(mean=float(d.mean()),ci95=np.quantile(bootstrap,[.025,.975]).tolist(),
                        n=len(d),unit="whole independent region; conditional on fitted choices"),
        conclusion="No exchange detected" if chosen["label"]==null["label"] else
                   "Time-varying exchange retained" if chosen["family"]=="field" else
                   "Exchange retained; simpler temporal history selected")
