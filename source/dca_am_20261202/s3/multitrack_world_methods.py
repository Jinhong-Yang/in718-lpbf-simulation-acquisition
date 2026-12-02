"""World-specific pad baseline, priced acquisitions, four-campaign scores and post-release metrics."""
from pathlib import Path
import sys

import numpy as np

STUDY=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STUDY/"development"))
sys.path.insert(0,str(STUDY/"s1"))
sys.path.insert(0,str(STUDY.parent/"q1_followup_20261129/run_20261129/independent24"))
from certificate_model import fit_kappa, score_event
from gate_math import absolute_curve
from gp_policy import matern, site_indices


def fit_base(data,fit):
    ids=[g["block"]-1 for g in fit]
    x=data["features"][ids].reshape(-1,3)
    raw=data["common"][ids].ravel()
    y=np.concatenate([g["pad"].ravel() for g in fit])
    center=x.mean(0)
    mu=float(np.mean(y-raw))
    coef,_,rank,_=np.linalg.lstsq(x-center,y-raw-mu,rcond=None)
    if rank!=3:
        raise ValueError("Synthetic F design does not identify the three physical covariates")
    a=data["common"]+mu+(data["features"]-center)@coef
    return a, {"fit_offset_um":mu,"centers":center.tolist(),"coefficients":coef.tolist()}


def get_terms(ap,data,extra,b):
    idx=b-1
    ap=ap[idx]
    mu=float(ap.mean())
    if not np.isfinite(mu):
        raise ValueError("Nonfinite fitted campaign mean")
    chosen,nets=data["prior"].select(b,mu) if mu>0 else ((0,0),(None,None))
    m6,m7=chosen
    def proposal(law,state):
        return np.repeat(data["actions"][law,idx,state,:,:,None],45,axis=2).ravel()
    full=extra["direct"].reshape(12,4,3,45)[idx]
    return {"b":b,"base":ap.ravel(),"zero":data["common"][idx].ravel(),"line_base":ap[:,:,0].ravel(),
            "M6":proposal(0,m6),"M7_1100":proposal(0,m7),"M7_1105":proposal(1,m7),
            "M9":(full-ap).ravel(),"state6":m6,"state7":m7,"net6":nets[0],"net7":nets[1],"positive_base_mean":mu>0}


def anchored(case,observations):
    y=np.asarray(observations).ravel()
    if y.shape!=(12,) or not np.isfinite(y).all():
        raise ValueError("Twelve sectional readings of the four isolated lines are required")
    line_shift=case["M6"].reshape(4,3,45)[:,:,0].ravel()
    beta=float((y-case["line_base"]).mean())
    mean_delta=float(line_shift.mean())
    b=case["base"]+beta
    d=case["M6"]-mean_delta
    assert np.isclose((case["line_base"]+beta).mean(),y.mean())
    assert abs((line_shift-mean_delta).mean())<1e-10
    return b,d


METHODS=("M6","M7_1100","M7_1105","M8","M9")


def components(case,lines):
    return {**{m:(case["base"],case[m]) for m in METHODS if m!="M8"},"M8":anchored(case,lines)}


def fit_slopes(cases,fit):
    blocks={k:[] for k in METHODS}
    for case,g in zip(cases,fit):
        for k,(b,d) in components(case,g["line"]).items():
            blocks[k].append((d,g["pad"].ravel()-b,np.full(len(b),1/len(b))))
    return {k:fit_kappa(parts) for k,parts in blocks.items()}


def score_parts(case,ks,line,observed):
    scores={}
    cache={}
    for k,(b,d) in components(case,line).items():
        sigma=.05*float(b.mean())
        if sigma<=0:
            scores[k]=None
            continue
        klo=ks[k]["klo"]
        key=(b.tobytes(),d.tobytes(),klo)
        if key not in cache:
            w=np.full(len(b),1/len(b))
            cache[key]=float(score_event(observed.ravel(),b,d,klo,np.ones(len(b)),w,sigma,sigma)[0])
        scores[k]=cache[key]
    source_scores=[scores["M7_1100"],scores["M7_1105"]]
    scores["M7"]=None if None in source_scores else max(source_scores)
    return scores


def calibrate(cases,ks,observations):
    if len(cases)!=4 or len(observations)!=4:
        raise ValueError("Four entire calibration campaigns are needed")
    all_scores=[score_parts(c,ks,v["line"],v["pad"]) for c,v in zip(cases,observations)]
    q={}
    for k in ("M6","M7","M8","M9"):
        vals=[row[k] for row in all_scores]
        q[k]=None if any(v is None for v in vals) else max(vals)
    return q,all_scores


def additive_bound(d,klo,t,B,E):
    # Evaluate all shared-offset breakpoints with cumulative weighted absolute distances.
    l=-klo*d
    w=np.full(len(d),1/len(d))
    r=(t-klo)*d
    points=np.unique(np.clip(np.r_[l,r,-B,B],-B,B))
    return float(np.min(absolute_curve(l,w,points)-absolute_curve(r,w,points))-2*E)


def certificate(b,d,slope,q):
    klo=slope["klo"]; khat=slope["khat"]
    if q is None or b.mean()<=0 or klo<=0 or khat is None or khat<=0 or not np.any(d):
        return {"multiplier":0.,"bound_um":0.,"adopted":False}
    B=.05*float(b.mean())*q
    ts=(klo,(klo+khat)/2,khat)
    lb=[additive_bound(d,klo,t,B,B) for t in ts]
    j=int(np.argmax(lb))
    return {"multiplier":float(ts[j]),"bound_um":lb[j],"adopted":bool(lb[j]>0)}


def corrected(b,d,decision):
    return b+decision["multiplier"]*d if decision["adopted"] else b.copy()


def cost(case,data,extra,state,which):
    slots=list(data["states"][state])
    laws={"primary":[0],"joint":[0,1],"historical":[2]}[which]
    return len(laws)*2*len(slots),float(extra["site_seconds"][np.ix_(laws,slots)].sum())


def issue(case,ks,q,data,extra):
    b=case["base"]; bi=case["b"]-1
    r6=certificate(b,case["M6"],ks["M6"],q["M6"])
    rr=[certificate(b,case[m],ks[m],q["M7"]) for m in ("M7_1100","M7_1105")]
    jointly=all(r["adopted"] for r in rr)
    r7={"adopted":jointly,"bound_um":float(np.mean([z["bound_um"] for z in rr])),"members":rr}
    r9=certificate(b,case["M9"],ks["M9"],q["M9"])
    p7=np.mean([corrected(b,case[m],r) for m,r in zip(("M7_1100","M7_1105"),rr)],axis=0) if jointly else b.copy()
    # The 36 G1 settings stay coherent over every program/section/track in a campaign.
    t=extra["theta"][4*bi:4*bi+4].transpose(1,2,3,4,0,5,6).reshape(36,540)
    gg=(np.abs(t-b)-np.abs(t-b-case["M6"])).mean(1)
    pass4=bool(np.min(gg)>0 and np.any(case["M6"]))
    c6=cost(case,data,extra,case["state6"],"primary")
    c7=cost(case,data,extra,case["state7"],"joint")
    c9=(8,float(extra["direct_seconds"][4*bi:4*bi+4].sum()))
    c4=(24+c6[0],float(extra["theta_seconds"][4*bi:4*bi+4].sum()+c6[1]))
    forecasts={"M0":(case["zero"],(0,0.)),"M1":(b,(0,0.)),"M6":(corrected(b,case["M6"],r6),c6),
               "M7":(p7,c7),"M9_direct":(b+case["M9"],c9),"M9_certified":(corrected(b,case["M9"],r9),c9),
               "M4_theta_only":(b+case["M6"] if pass4 else b.copy(),c4),
               "M10_candidate_M6":(b+(ks["M6"]["khat"] or 0.)*case["M6"],c6)}
    sel=data["paths"][data["paths"].block==bi+1]
    for row in sel.itertuples():
        name=f"M3_{row.method}_{row.seed}_{row.history_calls}"
        always=data["always"][bi,row.state]; ch=cost(case,data,extra,row.state,"historical")
        assert ch[0]==row.history_calls
        forecasts[name]=(always,ch)
        forecasts[name+"_historical_gate"]=(data["gated"][bi,row.state],ch)
    # Fixed independent random sites, drawn before any response and nested across budgets.
    rnd=np.random.default_rng(np.random.SeedSequence([2026120209,bi+1])).permutation(9)
    for n in (1,2):
        st=data["states"].index(tuple(sorted(rnd[:n].tolist())))
        forecasts[f"M3_random_0_{2*n}"]=(data["always"][bi,st],cost(case,data,extra,st,"historical"))
    decisions={"M6":r6,"M7":r7,"M9_certified":r9}
    return forecasts,decisions,{"M4_adopt":pass4,"M4_min_simulator_gain_um":float(min(gg)),
                                "M4_reference_invocations":24,"M4_reference_source_settings":144,"M9_reference_invocations":8}


def issue_anchor(case,ks,q,line):
    b,d=anchored(case,line)
    flag=certificate(b,d,ks["M8"],q["M8"])
    return {"M2":b,"M8":corrected(b,d,flag),"M10_candidate_M8":b+(ks["M8"]["khat"] or 0.)*d},flag


def koh_fit(data,extra,fit):
    # Modular discrepancy GP fitted only to the synthetic F pad responses minus their
    # direct nominal simulations. Keep the archived surrogate law and kernel fixed.
    ix=np.concatenate([np.arange(4*(g["block"]-1),4*g["block"]) for g in fit])
    xy=data["gp"]["xy"][4:]
    residual=np.concatenate([g["pad"].reshape(4,135) for g in fit])-extra["direct"][ix].reshape(-1,135)
    ell,ridge=data["prior"].design["registered_hyper"]
    center=residual.mean(axis=0)
    scale=np.maximum(np.mean((residual-center)**2,axis=0),.25)
    k=matern(xy[ix],xy[ix],ell)+ridge*np.eye(len(ix))
    cross=matern(xy[ix],xy,ell)
    proj=np.linalg.solve(k,cross).T
    mean=center+proj@(residual-center)
    var=np.maximum(1.-np.einsum("ci,ic->c",proj,cross),0.)[:,None]*scale
    return mean,var


def koh_issue(case,data,extra,disc):
    b=case["b"]-1; sl=slice(4*b,4*b+4)
    g=data["gp"]
    y=g["ymean"][0,4+4*b:8+4*b]; var=g["yvar"][0,4+4*b:8+4*b]
    cross=g["ycross"][0,4+4*b:8+4*b]
    dv=disc[1][sl]
    prior=np.sqrt(var+dv)*np.sqrt(2/np.pi)
    values=[]; kriging=[]
    for state in data["states"]:
        ids=site_indices(state)
        alpha=np.empty((4,135,0))
        if state:
            xy=cross[...,ids]
            alpha=np.linalg.solve(g["qcov"][np.ix_(ids,ids)],xy.reshape(-1,len(ids)).T).T.reshape(xy.shape)
            remaining=np.maximum(var-np.sum(xy*alpha,axis=-1),1.e-6)
            value=float(np.mean(prior-np.sqrt(remaining+dv)*np.sqrt(2/np.pi))-len(state)*data["prior"].price)
        else:
            value=0.
        values.append(value);kriging.append(alpha)
    j=int(np.argmax(values));state=data["states"][j]
    mu=y.copy()
    if state:
        ids=site_indices(state)
        obs=data["acquired"][0,list(state)].reshape(-1)
        mu+=np.einsum("csn,n->cs",kriging[j],obs-data["prior"].arrays["prior_mean"][0,ids])
    out=data["common"][b].reshape(4,135)+mu+disc[0][sl]
    return out.ravel(),cost(case,data,extra,j,"primary"),j
