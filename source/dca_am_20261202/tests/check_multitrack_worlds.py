"""Analytic multitrack worlds exercise positive, adverse, one-source, and zero-purchase decisions."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"s3"))
from multitrack_world_inputs import static_inputs
from multitrack_world_methods import additive_bound, certificate, fit_base, get_terms, issue
from run_multitrack_worlds import analyze, calculate
from world_generator import ROLES,load_inputs,sha
from certificate_model import campaign_bound


def fixture(data,level,opposing=False):
    data=dict(data)
    data["common"]=np.full((12,4,3,45),float(level))
    pattern=np.empty((12,4,3))
    for b in range(12):
        # Ensure the known paid correction is orthogonal to the fitted intercept, track,
        # lag and section covariates. Then the F regression has a known solution.
        x=data["features"][b].mean(axis=2).reshape(12,3)
        x=np.column_stack([np.ones(12),x])
        p=np.array([1,-1,1,-1,1,-1,-1,-1,1,1,1,-1.])
        r=p-x@np.linalg.lstsq(x,p,rcond=None)[0]
        pattern[b]=(12*r/np.mean(abs(r))).reshape(4,3)
    acts=np.broadcast_to(pattern[None,:,None],(2,12,46,4,3)).copy()
    if opposing: acts[1]*=-1
    acts[:,:,0]=0
    data["actions"]=acts
    y=data["common"]+np.repeat(pattern[:,:,:,None],45,axis=-1)
    direct=y.reshape(48,3,45)
    theta=np.broadcast_to(direct[:,None,None,None,None],(48,3,2,3,2,3,45))
    extra={"direct":direct,"theta":theta,"site_seconds":np.full((3,9),2.),
           "direct_seconds":np.full(48,2.5),"theta_seconds":np.full(48,7.5)}
    def obs(b,offset):
        return {"block":b,"pad":y[b-1]+offset,"line":np.full((4,3),level+offset)}
    f=[obs(1,0.),obs(2,0.)];c=[obs(i,v) for i,v in zip((3,4,5,6),[-.5,0.,.2,.5])]
    return data,extra,f,c,obs,pattern


def exercise(data,level,opposing=False,adverse=False,changed_lines=False):
    d,e,f,c,get_obs,p=fixture(data,level,opposing)
    block=7
    test=get_obs(block,.1)
    truth=test["pad"].copy()
    if adverse: truth-=2*np.repeat(p[block-1,:,:,None],45,axis=2)
    a=test["line"]+(3. if changed_lines else 0.)
    order=[]
    def lines():
        assert order==[];order.append("isolated_lines")
        return {"exchangeable":a,"double_test_offset":a+.1}
    def pads():
        assert order==["isolated_lines"];order.append("pad")
        return {"exchangeable":truth,"double_test_offset":truth+.1}
    out=analyze(d,e,f,c,block,lines,pads)
    assert order==["isolated_lines","pad"]
    t={r["method"]:r for r in out["results"] if r["scenario"]=="exchangeable"}
    assert t["M0"]["solver_invocations"]==t["M1"]["solver_invocations"]==0
    assert t["M2"]["anchor_sections"]==t["M8"]["anchor_sections"]==12 and t["M6"]["anchor_sections"]==0
    assert t["M9_direct"]["solver_invocations"]==8 and t["M9_direct"]["charged_measured_seconds"]==10.
    assert t["M4_theta_only"]["solver_invocations"]==24+t["M6"]["solver_invocations"]
    for budget in (2,4):
        assert t[f"M3_ppo_12007_{budget}"]["solver_invocations"]==t[f"M3_regression_12007_{budget}"]["solver_invocations"]==budget
        assert t[f"M3_ppo_12007_{budget}"]["own_baseline"]=="M0"
    assert len(out["per_role_acquisition"])==7 and len(out["four_K_scores"])==4
    assert all(r["oracle_minus_fixed_gain_um"]>=-1.e-9 for r in out["post_release_oracle_headroom"]["exchangeable"])
    return t,out


def main():
    data=static_inputs()
    positive,p=exercise(data,37)
    adverse,q=exercise(data,37,adverse=True)
    conflict,_=exercise(data,37,opposing=True)
    empty,z=exercise(data,200)
    _,altered=exercise(data,37,changed_lines=True)
    for m in ("M6","M7","M8","M9_certified"):
        assert positive[m]["event_covered"] and positive[m]["adopted"] and positive[m]["gain_own_um"]>10
        assert adverse[m]["harmful_adoption"] and not adverse[m]["event_covered"]
    assert positive["M6"]["deployed_lb_um"]>0 and conflict["M6"]["adopted"] and not conflict["M7"]["adopted"]
    assert empty["M6"]["solver_invocations"]==empty["M7"]["solver_invocations"]==0
    assert not empty["M6"]["adopted"] and not empty["M7"]["adopted"]
    assert p["after_line_before_pad_sha256"]==q["after_line_before_pad_sha256"]
    for field in ("pre_line_hash","F_readings_sha256","K_readings_sha256","slopes","K_maxima","per_role_acquisition"):
        assert p[field]==q[field]==altered[field]
    assert p["after_line_before_pad_sha256"]!=altered["after_line_before_pad_sha256"]
    # Change only the test program's reference simulators. Optional comparator access
    # cannot alter M6/M7 acquisition or their already issued predictions.
    dd,ex,ff,cc,_,_=fixture(data,37)
    ap,_=fit_base(dd,ff)
    orig=get_terms(ap,dd,ex,7)
    injected=dict(ex,direct=ex["direct"].copy(),theta=ex["theta"].copy())
    injected["direct"][24:28]+=25.
    injected["theta"][24:28]-=100.
    update=get_terms(ap,dd,injected,7)
    assert (update["state6"],update["state7"])==(orig["state6"],orig["state7"])
    p_before=issue(orig,p["slopes"],p["K_maxima"],dd,ex)[0]
    p_after=issue(update,p["slopes"],p["K_maxima"],dd,injected)[0]
    for name in ("M6","M7","M0","M1","M3_ppo_12007_4","M3_regression_12007_4"):
        np.testing.assert_array_equal(p_before[name][0],p_after[name][0])
    assert np.max(abs(p_before["M9_direct"][0]-p_after["M9_direct"][0]))>24.
    # A general registered t-grid can put the minimum at an interior knot, in
    # contrast to the nominal t=k=1 acquisition formula.
    rng=np.random.default_rng(2026120211)
    diffs=[];interior=0
    for i in range(55):
        base=rng.uniform(40.,120.,size=29);delta=rng.normal(0.,14.,size=29)
        klo=float(rng.uniform(.05,1.)); kh=klo+float(rng.uniform(0,3)); radius=float(rng.uniform(0,1.5))
        info=certificate(base,delta,{"klo":klo,"khat":kh},radius)
        s=.05*base.mean()*radius
        ref=[campaign_bound(delta,klo,t,s,s,np.ones(29),np.full(29,1/29))[0] for t in (klo,(klo+kh)/2,kh)]
        assert abs(max(ref)-info["bound_um"])<1e-9
        for t,current in zip((klo,(klo+kh)/2,kh),ref):
            exact=additive_bound(delta,klo,t,s,s)
            diffs.append(abs(current-exact))
            endpoints=min((abs(klo*delta+a)-abs((klo-t)*delta+a)).mean()-2*s for a in (-s,s))
            interior+=int(endpoints-exact>1e-7)
    assert max(diffs)<1e-9 and interior>0
    # Execute the production generator-to-scorer path on differentiable analytic toy
    # fields and independent case IDs; no registered assignment or thermal target is read.
    inp,spec=load_inputs()
    fake=np.broadcast_to(inp["multitrack_reference_um"][:,None,None,None,None],(48,3,2,3,5,3,45)).copy()
    fake+=np.arange(5)[None,None,None,None,:,None,None]
    extra={"theta":fake[:,:,:,:,:2],"direct":fake[:,1,:,1,0].mean(axis=1),
           "line":fake[:,:,:,:,:,:,0]-7.,"site_seconds":np.full((3,9),2.),
           "direct_seconds":np.full(48,2.5),"theta_seconds":np.full(48,7.5)}
    roles=[SimpleNamespace(panel="multitrack",S=0,phi=1,kappa_center=.5,world=88001,role=role,
             geometry_block=j+1,wind_index=j%3,attenuation_index=(j+1)%3,optical_history_index=j%2,
             seed=202612021100+j,source_id=(1100,1105,113,129,213)[j%5]) for j,role in enumerate(ROLES)]
    simulated=calculate(roles,fake,extra,inp,spec,data)
    assert simulated["status"]=="scored" and simulated["test_beta_um"]==0
    a=[{k:v for k,v in r.items() if k!="scenario"} for r in simulated["results"] if r["scenario"]=="exchangeable"]
    b=[{k:v for k,v in r.items() if k!="scenario"} for r in simulated["results"] if r["scenario"]=="double_test_offset"]
    assert a==b and len(a)>=60
    names=["s3/run_multitrack_worlds.py","s3/multitrack_world_methods.py","s3/multitrack_world_inputs.py",
           "s3/multitrack_acquisition/decision_prior.py","tests/check_multitrack_worlds.py"]
    rep={"analytic_fixture_executions":6,"full_generator_through_score":1,"registered_worlds_scored":0,"physical_K_scores":0,
         "positive_bounds_by_method_um":{k:positive[k]["deployed_lb_um"] for k in ("M6","M7","M8","M9_certified")},
         "off_event_harm_detected":all(adverse[k]["harmful_adoption"] for k in ("M6","M7","M8","M9_certified")),
         "one_conflicting_law_forced_M7_abstention":True,"no_purchase_fixture_count":sum(c["M6_state"]==c["M7_state"]==0 for c in z["per_role_acquisition"]),
         "fixture_prediction_rows_per_scenario":len(a),"test_pad_perturbation_preserved_all_prepad_predictions":True,
         "test_direct_field_perturbation_preserved_purchase_and_matched_policies":True,
         "isolated_anchor_perturbation_changed_only_post_anchor_predictions":True,"matched_and_stress_equal_at_zero_offset":True,
         "general_shared_offset_checks":len(diffs),"trial_multipliers_with_strict_interior_minimum":interior,
         "max_exact_certificate_error_um":max(diffs),"geometry_readout_and_policy_costs_checked":True,
         "files":{n:sha(ROOT/n) for n in names}}
    path=ROOT/"tests/multitrack_world_fixture_receipt.json"
    path.write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    print(json.dumps(rep))


if __name__=="__main__":
    main()
