"""Single-track campaign forecasts. Temperature, spot and power must be supplied as process inputs.

Separate physical-field provider, F parameter pack, K radii, stage-1 forecast and released anchor data.
No test outcomes enter stage 1. A full field bank is an explicit M9 comparator.
"""
from pathlib import Path
import itertools
import sys
import numpy as np

DEV=Path(__file__).resolve().parents[1]/"development"
sys.path.insert(0,str(DEV))
from certificate_model import (SEED,N_DRAWS,eta,DOMAIN_UPPER,gp_features,matern,
    baseline,fit_baseline,gp,condition,choose,campaign_bound,best_certificate,anchor_indices,
    centered_anchors,fit_kappa)
from scipy.special import ndtr

def normal_abs(mu,sd):
    sd=np.maximum(sd,1e-12);z=mu/sd
    return sd*np.sqrt(2/np.pi)*np.exp(-.5*z*z)+mu*(2*ndtr(z)-1)

def design_pairs(mu,cov,x,ids,loss="variance",n=2):
    if len(ids)<2:return ()
    n=min(n,len(ids));pairs=list(itertools.combinations(ids,2))
    def objective(sel):
        k=cov[np.ix_(sel,sel)]+1e-8*np.eye(len(sel))
        cross=cov[np.ix_(ids,sel)]
        return float(np.mean(np.sum(cross*np.linalg.solve(k,cross.T).T,axis=1)))
    if loss=="fixed":
        xyz=gp_features(x);center=xyz[ids].mean(0)
        first=min(ids,key=lambda i:(np.linalg.norm(xyz[i]-center),i))
        selected=(first,)
        while len(selected)<n:
            j=min(set(ids)-set(selected),key=lambda i:(-min(np.linalg.norm(xyz[i]-xyz[k]) for k in selected),i))
            selected=(*selected,j)
        return tuple(sorted(selected))
    if loss=="random":
        return tuple(sorted(np.random.default_rng(SEED+1).choice(ids,n,replace=False).tolist()))
    if loss=="greedy":
        selected=()
    else:
        selected=min(pairs,key=lambda s:(-objective(s),s))
    while len(selected)<n:
        selected=min([tuple(sorted((*selected,i))) for i in ids if i not in selected],key=lambda s:(-objective(s),s))
    return tuple(selected)

def select_length(x,sim,campaign):
    # Optimize field interpolation using simulated responses from F only, never K or S4 outcomes.
    blocks=np.unique(campaign)
    if len(blocks)<2:return 1.
    scores=[]
    for length in (.5,1.,2.):
        errs=[]
        for held in blocks:
            tr=campaign!=held;te=~tr
            for j in range(sim.shape[1]):
                mu,_=gp(x[tr],sim[tr,j],x[te],length)
                errs.append(float(abs(mu-sim[te,j]).mean()))
        scores.append((np.mean(errs),abs(np.log(length)),length))
    return min(scores)[2]

def fit_state(x,y,sim,group):
    w=np.array([1/(sum(group==g)*len(set(group))) for g in group])
    fit=fit_baseline(x,y,w)
    _,ap=baseline(x,fit)
    return dict(x=x,base_params=fit,sim_residual=sim-ap[:,None],measurement_discrepancy=y-sim[:,0],
                length=select_length(x,sim,group))

def posterior(state,x):
    out=[gp(state["x"],state["sim_residual"][:,j],x,state["length"]) for j in range(2)]
    return [v[0] for v in out],[v[1] for v in out]

def koh_design(state,x,base,mu,cov,ids,price,field):
    # Modular KOH model: latent truth = simulator + independently estimated discrepancy GP from F.
    # VOI is the expected reduction in Bayes absolute loss after observing simulator runs.
    disc,dcov=gp(state["x"],state["measurement_discrepancy"],x,state["length"])
    if len(ids)<2:
        return (),base+mu+disc
    matrix=cov[np.ix_(ids,ids)]
    prior=np.sqrt(np.maximum(np.diag(matrix)+np.diag(dcov)[ids],0.))*np.sqrt(2/np.pi)
    def value(sel):
        sub=cov[np.ix_(sel,sel)]+1e-8*np.eye(len(sel));cross=cov[np.ix_(ids,sel)]
        variance=np.maximum(np.diag(matrix)-np.sum(cross*np.linalg.solve(sub,cross.T).T,axis=1),0.)
        after=np.sqrt(variance+np.maximum(np.diag(dcov)[ids],0))*np.sqrt(2/np.pi)
        return (prior-after).mean()-price*len(sel)
    candidates=[()];best=()
    for size in range(2,min(8,len(ids))+1):
        options=(itertools.combinations(ids,2) if size==2 else
                 [tuple(sorted((*best,i))) for i in ids if i not in best])
        best=min(options,key=lambda s:(-value(s),s))
        if size in (2,4,8):candidates.append(best)
    winner=min(candidates,key=lambda s:(-value(s) if s else 0.,s))
    update=condition(mu,cov,winner,field(list(winner))-base[list(winner)]) if winner else mu
    return winner,base+update+disc

def propose(state,x,ids,strata,active,price,field,*,controls=True):
    # field(indices, source) returns input-driven simulations from the chosen source only.
    a,ap=baseline(x,state["base_params"]);mu,cov=posterior(state,x)
    use=np.flatnonzero(active).tolist()
    m6,v6=choose(mu[:1],cov[:1],ap,price,active=active)
    m7,v7=choose(mu,cov,ap,price,active=active)
    def residual(j,locations):
        return condition(mu[j],cov[j],locations,field(list(locations),j)-ap[list(locations)]) if locations else np.zeros(len(x))
    d6=residual(0,m6);d7=np.stack([residual(j,m7) for j in range(2)])
    anc=anchor_indices(ids,strata,x,active)
    result=dict(a=a,ap=ap,active=active,ids=ids,strata=strata,anchors=anc,
                m6=m6,m7=m7,d6=d6,d7=d7,v6=v6,v7=v7,m8=m6)
    if not controls:return result
    checks={}
    control_ids=use or list(range(len(x)))
    for style in ("variance","greedy","fixed","random"):
        for cap in (2,4,8):
            if cap>len(control_ids):continue
            sel=design_pairs(mu[0],cov[0],x,control_ids,style,cap)
            checks[f"M3_{style}_{cap}"]=(ap+residual(0,sel),sel)
    kg,kpred=koh_design(state,x,ap,mu[0],cov[0],use,price,lambda indices:field(indices,0))
    checks["M5_KOH_VOI"]=(kpred,kg)
    all_ids=list(range(len(x)));both=np.column_stack([field(all_ids,j) for j in range(2)])
    # M4 pays for both reference laws; M9 pays for each requested target-field evaluation.
    # The theta-only rule's assessments use simulator-space gain of the same proposed correction.
    if len(use) and m6:
        theta_gain=(abs(both[use]-ap[use,None])-abs(both[use]-(ap+d6)[use,None])).mean(0)
        theta_pass=bool(np.min(theta_gain)>0)
    else:theta_pass=False
    checks["M4_theta_only"]=(ap+d6 if theta_pass else ap,m6)
    checks["M9_direct"]=(both[:,0],tuple(all_ids))
    checks["M0"]=(a,());checks["M1"]=(ap,())
    result.update(checks=checks,direct=both[:,0]-ap,theta_pass=theta_pass)
    return result

def adopted(b,delta,active,k,q,extra=0.):
    indices=np.flatnonzero(active)
    if not len(indices):return b.copy(),0.,0.,False
    n=len(indices);w=np.full(n,1./n)
    t,lb,used=best_certificate(delta[indices],k["klo"],k["khat"] or 0.,q,b[indices],w,extra)
    p=b.copy()
    if used:p[indices]+=t*delta[indices]
    return p,t,lb,used

def stage_one(result,kappa,q,extra=0.):
    ap=result["ap"];act=result["active"]
    preds={m:v[0] for m,v in result["checks"].items()}
    audit={}
    pp,t,lo,used=adopted(ap,result["d6"],act,kappa["M6"],q["M6"],extra)
    preds["M6"]=pp;audit["M6"]=(t,lo,used)
    # Locked counterfactual used by the hindsight M10 scorer only after the measurement release.
    preds["M10_candidate_M6"]=ap+(kappa["M6"]["khat"] or 0.)*result["d6"]
    allp=[];detail=[]
    for j in range(2):
        pp,t,lo,used=adopted(ap,result["d7"][j],act,kappa["M7"][j],q["M7"],extra)
        allp.append(pp);detail.append((t,lo,used))
    joint=all(v[2] for v in detail)
    preds["M7"]=np.mean(allp,axis=0) if joint else ap.copy()
    audit["M7"]={"laws":detail,"joint_adopted":joint}
    pp,t,lo,used=adopted(ap,result["direct"],act,kappa["M9"],q["M9"],extra)
    preds["M9_certified"]=pp;audit["M9_certified"]=(t,lo,used)
    return preds,audit

def anchor_terms(result,anchor_values):
    a=result["anchors"];ap=result["ap"];flags=result["active"].copy()
    if set(anchor_values)!=set(a):raise ValueError("Unknown or missing anchor label")
    for i in a.values():flags[i]=False
    if not len(a):return ap.copy(),result["d6"].copy(),flags
    weights=result["active"].astype(float)
    adjusted,d=centered_anchors(ap,result["d6"],result["strata"],a,anchor_values,weights)
    if np.any(adjusted[flags]<=0):raise ValueError("Nonpositive anchor-adjusted scale")
    return adjusted,d,flags

def stage_two(result,anchor_values,kappa,q,extra=0.):
    b,d,flags=anchor_terms(result,anchor_values)
    pred,t,lo,used=adopted(b,d,flags,kappa["M8"],q["M8"],extra)
    if any(not np.isclose(pred[i],anchor_values[label]) for label,i in result["anchors"].items()):
        raise ArithmeticError("Anchor was not preserved")
    return {"M2":b,"M8":pred,"M10_candidate_M8":b+(kappa["M8"]["khat"] or 0.)*d},flags,(t,lo,used)
