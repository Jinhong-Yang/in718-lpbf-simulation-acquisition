"""Run the full seven-campaign multitrack synthetic experiment after the public 2025 gate."""
import argparse
import gzip
import json
from pathlib import Path
import sqlite3

import numpy as np

from world_generator import (CELLS, HERE, ROLES, STUDY, catalog_multi, draw_campaign, draw_kappa,
                             load_inputs, load_worlds, physical_for_role, read, sha)
from run_single_worlds import require_gate
from single_world_methods import array_hash
from multitrack_world_inputs import CAND, CONTROLS, READOUT, read_extra, single_line_response, static_inputs
from multitrack_world_methods import (calibrate, fit_base, fit_slopes, get_terms, issue, issue_anchor,
                                     koh_fit, koh_issue, score_parts)


def score(case,ks,q,data,forecasts,flags,y,line,anchor,aflag):
    b=case["b"]-1
    truth=np.asarray(y).ravel()
    candidates=dict(forecasts)
    for k,v in anchor.items():
        candidates[k]=(v,forecasts["M6"][1] if k!="M2" else (0,0.))
    decisions=dict(flags,M8=aflag)
    test_q=score_parts(case,ks,line,truth)
    baseline_mae=float(np.abs(truth-case["zero"]).mean())
    records=[]
    for name,(pred,(calls,seconds)) in candidates.items():
        anchored=name in ("M2","M8","M10_candidate_M8")
        cmp="M2" if name in ("M8","M10_candidate_M8") else (
            "M0" if name.startswith("M3_") or name in ("M0","M1") else "M1")
        base=candidates[cmp][0]
        base_err=float(np.abs(truth-base).mean())
        err=truth-pred
        if name.startswith("M10_candidate") and np.mean(np.abs(err))>=base_err:
            err=truth-base
        reported=name.replace("M10_candidate","M10_oracle")
        mae=float(np.abs(err).mean()); signed=float(err.mean())
        gain=base_err-mae
        line_out={"method":reported,"own_baseline":cmp,"mae_um":mae,"signed_observed_minus_predicted_um":signed,
                  "centered_mae_um":float(np.abs(err-signed).mean()),"gain_own_um":gain,"gain_zero_um":baseline_mae-mae,
                  "solver_invocations":int(calls),"charged_measured_seconds":float(seconds),
                  "anchor_single_lines":4 if anchored else 0,"anchor_sections":12 if anchored else 0,
                  "post_release_oracle":reported.startswith("M10_")}
        if name in decisions:
            rec=decisions[name]; method="M9" if name=="M9_certified" else name
            observed=test_q[method]; radius=q[method]
            cover=None if observed is None or radius is None else bool(observed<=radius+1.e-7*max(1.,abs(radius)))
            lb=rec["bound_um"] if rec["adopted"] else 0.
            if cover and gain+1.e-6<lb:
                raise ArithmeticError(f"Event bound violation in {method}: {gain} < {lb}")
            line_out.update(estimated_radius=radius,test_score=observed,event_covered=cover,
                            adopted=rec["adopted"],issued_lb_um=rec["bound_um"],deployed_lb_um=lb)
        elif name.startswith("M3_") or name in ("M4_theta_only","M5_KOH_VOI","M9_direct"):
            line_out["adopted"]=bool(np.any(abs(pred-base)>1e-11))
        if "adopted" in line_out:
            h=max(.5,.05*base_err)
            line_out.update(harmful_adoption=bool(line_out["adopted"] and gain<0),
                           practical_harm=bool(line_out["adopted"] and gain < -h),
                           meaningful_gain=bool(line_out["adopted"] and gain>=h))
        records.append(line_out)
    risks=np.abs(data["always"][b]-truth).mean(1)
    headroom=[]
    for budget in (2,4):
        ix=np.array([j for j,s in enumerate(data["states"]) if len(s)==budget//2])
        state=int(ix[np.argmin(risks[ix])])
        fixed=data["paths"].query("block == @case_block and method == 'fixed' and history_calls == @budget",
                                  local_dict={"case_block":b+1,"budget":budget}).iloc[0]
        headroom.append({"history_calls":budget,"oracle_state_same_budget":state,"fixed_state":int(fixed.state),
            "oracle_mae_um":float(risks[state]),"fixed_mae_um":float(risks[int(fixed.state)]),
            "oracle_minus_fixed_gain_um":float(risks[int(fixed.state)]-risks[state])})
    return records,headroom


def analyze(data,extra,fit,calibration,test_block,release_lines,release_pads):
    if len(fit)!=2 or len(calibration)!=4:
        raise ValueError("S3-a requires two F and four K campaigns")
    aprime,coefs=fit_base(data,fit)
    fit_cases=[get_terms(aprime,data,extra,g["block"]) for g in fit]
    ks=fit_slopes(fit_cases,fit)
    cal_cases=[get_terms(aprime,data,extra,g["block"]) for g in calibration]
    q,scores=calibrate(cal_cases,ks,calibration)
    case=get_terms(aprime,data,extra,test_block)
    preds,flags,diagnostics=issue(case,ks,q,data,extra)
    # Expected KOH risk reduction depends on the F discrepancy fit and archived
    # simulation covariance. It cannot see a test line or a test pad response.
    kp,kc,kstate=koh_issue(case,data,extra,koh_fit(data,extra,fit))
    preds["M5_KOH_VOI"]=(kp,kc)
    first=array_hash({k:v[0] for k,v in preds.items()})
    lines=release_lines()
    anchors={s:issue_anchor(case,ks,q,lines[s]) for s in ("exchangeable","double_test_offset")}
    anchor_hash={s:array_hash(v[0]) for s,v in anchors.items()}
    truth=release_pads()
    evidence=[]; headroom={}
    for s in ("exchangeable","double_test_offset"):
        table,h=score(case,ks,q,data,preds,flags,truth[s],lines[s],*anchors[s])
        evidence.extend(dict(scenario=s,**r) for r in table)
        headroom[s]=h
    return {"status":"scored","fit_parameters":coefs,"slopes":ks,"four_K_scores":scores,"K_maxima":q,
            "pre_line_hash":first,"after_line_before_pad_sha256":anchor_hash,
            "F_readings_sha256":array_hash({f"{j}_{key}":g[key] for j,g in enumerate(fit) for key in ("pad","line")}),
            "K_readings_sha256":array_hash({f"{j}_{key}":g[key] for j,g in enumerate(calibration) for key in ("pad","line")}),
            "per_role_acquisition":[dict(role=role,block=c["b"],M6_state=c["state6"],M7_state=c["state7"],
                M6_net_um=c["net6"],M7_net_um=c["net7"],positive_base_mean=bool(c["positive_base_mean"]))
                for role,c in zip(ROLES,fit_cases+cal_cases+[case])],
            "test_M5_state":kstate,"reference_accounting":diagnostics,"post_release_oracle_headroom":headroom,"results":evidence}


def calculate(rows,field,extra,inputs,spec,data):
    roles={r.role:r for r in rows}
    if set(roles)!=set(ROLES) or len(rows)!=7:
        raise ValueError("World is missing one or more assigned roles")
    r=roles["test"]
    assert r.panel=="multitrack" and all(tuple(getattr(a,k) for k in CELLS)==tuple(getattr(r,k) for k in CELLS) for a in rows)
    k=draw_kappa(spec["frozen_world_seed"],r.panel,r.S,r.phi,r.kappa_center,r.world)
    def generate(role):
        row=roles[role]
        phys=physical_for_role(row,field,inputs)
        pad=draw_campaign(row,k,phys,inputs,spec)
        sel=inputs["multitrack_block"]==int(row.geometry_block)
        sim=extra["line"][sel,int(row.wind_index),int(row.optical_history_index),int(row.attenuation_index),
                          (1100,1105,113,129,213).index(int(row.source_id))]
        a0,a1=single_line_response(row,k,sim,inputs,spec,pad)
        return pad,(a0,a1)
    def measured(role):
        pad,line=generate(role)
        return {"block":int(roles[role].geometry_block),"line":line[0],"pad":pad.matched}
    f=[measured(role) for role in ROLES[:2]]
    c=[measured(role) for role in ROLES[2:6]]
    # The generator owns the matched thermal state and hidden response. Only the
    # isolated lines cross the interface first. The test pad array is released last.
    from functools import lru_cache
    test=lru_cache(maxsize=1)(lambda:generate("test"))
    def lines():
        _,a=test()
        return dict(zip(("exchangeable","double_test_offset"),a))
    def pads():
        y,_=test()
        return {"exchangeable":y.matched,"double_test_offset":y.shifted}
    out=analyze(data,extra,f,c,int(r.geometry_block),lines,pads)
    v,_=test()
    out.update(shared_latent_kappa=k,test_beta_um=v.beta,test_residual_development_plate=v.empirical_source,
               geometry_block=int(r.geometry_block),source_id=int(r.source_id),
               unique_physical_source=1100 if int(r.source_id)==213 else int(r.source_id))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--fields",type=Path,required=True)
    parser.add_argument("--readouts",type=Path,required=True)
    parser.add_argument("--first",type=int,default=0)
    parser.add_argument("--stop",type=int,default=1800)
    args=parser.parse_args()
    if not 0<=args.first<args.stop<=1800:
        parser.error("Invalid world interval")
    pub,gate=require_gate()
    fields,programs=catalog_multi(args.fields)
    extra=read_extra(args.readouts)
    data=static_inputs()
    inputs,spec=load_inputs()
    assert programs==extra["programs"]==data["programs"].tolist()==inputs["multitrack_program"].tolist()
    assignments=load_worlds("multitrack")
    drivers=[Path(__file__),HERE/"multitrack_world_inputs.py",HERE/"multitrack_world_methods.py",
             HERE/"multitrack_acquisition/decision_prior.py",HERE/"multitrack_acquisition/results/prior_manifest.json",
             HERE/"generator_inputs_lock.json",HERE/"world_generator.py",HERE/"world_design_lock.json",
             CAND/"source_update_verification.json",CONTROLS/"results/control_manifest.json",
             STUDY/"development/certificate_model.py",STUDY/"s1/gate_math.py",HERE/"run_single_worlds.py",
             HERE/"single_world_methods.py",READOUT/"readout_design.json",pub,gate]
    contract={str(p.relative_to(STUDY).as_posix()):sha(p) for p in drivers}
    contract.update(thermal_bank=sha(args.fields/"field_manifest.json"),auxiliary_readouts=extra["manifest_sha256"])
    contract=json.dumps(contract,sort_keys=True)
    dest=HERE/"multi_world_results.sqlite"
    with sqlite3.connect(dest,timeout=120) as db:
        db.execute("CREATE TABLE IF NOT EXISTS origin (id INTEGER PRIMARY KEY CHECK(id=1), contract TEXT NOT NULL)")
        db.execute("INSERT OR IGNORE INTO origin VALUES(1,?)",(contract,))
        assert db.execute("SELECT contract FROM origin WHERE id=1").fetchone()==(contract,)
        db.execute("CREATE TABLE IF NOT EXISTS worlds (ordinal INTEGER PRIMARY KEY,world_key TEXT NOT NULL UNIQUE,evidence BLOB NOT NULL)")
        db.commit()
        for i,(key,group) in enumerate(assignments.groupby(CELLS,sort=True)):
            if not args.first<=i<args.stop: continue
            label=json.dumps([str(key[0]),int(key[1]),int(key[2]),float(key[3]),int(key[4])])
            existing=db.execute("SELECT world_key FROM worlds WHERE ordinal=?",(i,)).fetchone()
            if existing:
                assert existing==(label,)
                continue
            result=calculate(list(group.itertuples(index=False)),fields,extra,inputs,spec,data)
            result["key"]=json.loads(label)
            blob=gzip.compress(json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0)
            db.execute("INSERT OR IGNORE INTO worlds VALUES(?,?,?)",(i,label,blob))
            if db.execute("SELECT world_key,evidence FROM worlds WHERE ordinal=?",(i,)).fetchone()!=(label,blob):
                raise ValueError("Conflicting concurrent world execution")
            db.commit()
            if (i+1)%25==0: print("S3-a world",i+1,flush=True)
        print("S3-a worlds stored",db.execute("SELECT COUNT(*) FROM worlds").fetchone()[0])


if __name__=="__main__":
    main()
