"""Deterministic campaign engine for fit diagnostics, post-deposit calibration and the two blind locks."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from registered_forecast import (fit_state,propose,stage_one,stage_two,anchor_terms,
                                 fit_kappa,eta,DOMAIN_UPPER)
from certificate_model import score_event

HERE=Path(__file__).resolve().parent
DEV=HERE.parent/"development"
KEY=["campaign_id","stratum_id","condition_id"]
FEATURES=["power_W","speed_mm_s","spot_um","preheat_C"]
LAWS=[1100,1105]
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def loadj(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def normalize(obj):
    if isinstance(obj,(np.ndarray,list,tuple)):return [normalize(x) for x in obj]
    if isinstance(obj,dict):return {str(k):normalize(v) for k,v in obj.items()}
    if isinstance(obj,np.generic):return obj.item()
    return obj
def freeze(path,record):
    path=Path(path)
    content=json.dumps(normalize(record),indent=2,allow_nan=False,sort_keys=True)+"\n"
    with path.open("x",encoding="utf-8") as fp:fp.write(content)

def fit_data():
    f=pd.read_csv(DEV/"fit_only.csv",dtype={"condition":str})
    x=f[["power_w","speed_mm_s","spot_um","temperature_c"]].to_numpy()
    sims=[]
    for i,r in f.iterrows():
        path=DEV/"h200_F"/f"F{i:02d}.npz";meta=loadj(path.with_suffix(".json"))
        assert digest(path)==meta["sha256"] and meta["F_input"]["condition"]==r["condition"]
        with np.load(path,allow_pickle=False) as z:sims.append(z["depth_um"].mean(axis=(0,1)))
    return f,x,f.depth_um.to_numpy(),np.array(sims),f.campaign.to_numpy()

def terms(res,target):
    active=res["active"];ap=res["ap"];w=active.astype(float)
    mandatory=(
      ("M6",res["d6"],ap,active),("M7_1100",res["d7"][0],ap,active),
      ("M7_1105",res["d7"][1],ap,active),("M9",res["direct"],ap,active))
    yield from mandatory
    obs={key:target[i] for key,i in res["anchors"].items()}
    a,d,flag=anchor_terms(res,obs)
    yield "M8",d,a,flag

def training():
    f,x,y,fields,group=fit_data()
    price=float(loadj(HERE.parent/"s1/fit_feasibility_receipt.json")["price_um_per_call"])
    state=fit_state(x,y,fields,group)
    blocks={}
    for camp in np.unique(group):
        take=group==camp
        # F8 uses held-F fits. The deployed slope uses the study's in-F fit, reported as such.
        field=lambda ids,law:fields[take,law][ids]
        result=propose(state,x[take],f.condition.to_numpy()[take],np.repeat("ambient",take.sum()),
                       np.ones(take.sum(),dtype=bool),price,field,controls=False)
        result["direct"]=field(np.arange(take.sum()),0)-result["ap"]
        for m,d,a,active in terms(result,y[take]):
            if not active.any():continue
            n=int(active.sum())
            blocks.setdefault(m,[]).append((d[active],(y[take]-a)[active],np.full(n,1./n)))
    ks={m:fit_kappa(v) for m,v in blocks.items()}
    ks["M7"]=[ks.pop("M7_1100"),ks.pop("M7_1105")]
    return state,ks,price

def read_inputs(path,strict_template=True):
    template=pd.read_csv(HERE/"handoff/inputs_only.csv",nrows=0)
    frame=pd.read_csv(path,dtype={k:str for k in KEY})
    if strict_template and set(frame)!=set(template):
        raise ValueError("Masked inputs have missing or unexpected columns")
    if frame.empty or frame.duplicated(KEY).any() or frame[KEY].isna().any().any():
        raise ValueError("Empty, duplicate, or incomplete condition identifiers")
    return frame.sort_values(KEY,kind="stable").reset_index(drop=True)

def prepare(frame):
    if frame.campaign_id.nunique()!=1:raise ValueError("Use one complete campaign per invocation")
    frame=frame.copy()
    def powder(s):
        s=str(s).strip().lower()
        return s in {"true","yes","1","bare","false","no","0","powder","powdered"}
    numeric=frame[FEATURES].apply(pd.to_numeric,errors="coerce")
    if numeric[["power_W","speed_mm_s"]].isna().any().any():
        raise ValueError("Power and scan speed are required to locate a process condition")
    if (numeric[["power_W","speed_mm_s","spot_um"]]<=0).any().any():
        raise ValueError("Nonpositive physical input")
    domain=loadj(DEV/"domain_inputs.json");reasons=[[] for _ in range(len(frame))]
    for i,r in enumerate(frame.itertuples(index=False)):
        x=numeric.iloc[i]
        for c,k in zip(FEATURES[:3],["power_w","speed_mm_s","spot_um"]):
            lo,hi=domain["ranges"][k]
            if not np.isfinite(x[c]) or not lo<=x[c]<=hi:reasons[i].append(c)
        if not np.isfinite(x.preheat_C) or x.preheat_C>domain["max_primary_preheat_C"]:reasons[i].append("preheat")
        if not powder(r.powder_present):reasons[i].append("powder_unknown")
        if "718" not in str(r.alloy):reasons[i].append("alloy")
        datum=str(r.depth_reference_plane).lower().strip().replace(" ","_")
        if datum not in {"pre_scan_substrate_surface","original_substrate_surface","substrate_surface","original_plate_surface"}:
            reasons[i].append("unmatched_reference_plane")
        spot_def=str(r.spot_definition).strip().lower().replace(" ","")
        if spot_def not in {"d4sigma","d4σ","1/e2diameter","1/e^2diameter","nominal_gaussian_diameter"}:
            reasons[i].append("spot_definition_unknown")
        if spot_def=="nominal_gaussian_diameter" and str(r.spot_provenance).strip().lower() in {"","nan","unknown"}:
            reasons[i].append("nominal_spot_source_unknown")
    fallback=pd.read_csv(DEV/"solver_inputs_F.csv")
    numeric["spot_um"]=numeric.spot_um.fillna(fallback.spot_um.median())
    numeric["preheat_C"]=numeric.preheat_C.fillna(fallback.temperature_c.median())
    x=numeric.to_numpy(dtype=float)
    for i,v in enumerate(eta(x)):
        if v>=DOMAIN_UPPER:reasons[i].append("enthalpy")
    # A missing spot/preheat receives an explicitly labeled scenario forecast only, never primary status.
    active=np.array([not v for v in reasons])
    return x,active,["|".join(v) for v in reasons]

def solver_table(masked,output):
    table=read_inputs(masked);parts=[]
    for _,g in table.groupby("campaign_id"):
        x,_,_=prepare(g)
        out=g[KEY].copy();out[FEATURES]=x;parts.append(out)
    with Path(output).open("x",encoding="utf-8",newline="") as fp:pd.concat(parts).to_csv(fp,index=False)

def field_inputs(g,field_file):
    cols=[*KEY,"sim_1100","sim_1105"]
    f=pd.read_csv(field_file,dtype={k:str for k in KEY})
    if set(f.columns)!=set(cols) or f.duplicated(KEY).any():raise ValueError("Invalid thermal field table")
    q=g[KEY].merge(f,on=KEY,how="left",sort=False,validate="one_to_one")[cols[-2:]].to_numpy()
    if not np.isfinite(q).all() or (q<0).any():raise ValueError("Missing or invalid field for a registered condition")
    return q

def verify_field_bank(field_file,g,model_lock=None):
    name=Path(field_file)
    report=loadj(name.with_suffix(".receipt.json"))
    if report.get("field_sha256")!=digest(name) or report.get("runtime_sha256")!=digest(DEV/"h200_solver_runtime.json"):
        raise ValueError("Field receipt does not match the frozen runtime and output")
    if model_lock and report.get("model_lock_sha256")!=digest(model_lock):raise ValueError("Field used a different model lock")
    x,_,_=prepare(g)
    inputs=g[KEY].copy();inputs[FEATURES]=x
    # Compare the configured process conditions as values, independently of platform-specific CSV newlines.
    if len(report.get("calls",[]))!=2*len(inputs):raise ValueError("Field execution count disagrees with condition count")
    rec_inputs=report.get("input_condition_rows")
    if rec_inputs is None:raise ValueError("Solver-input provenance missing")
    supplied=pd.DataFrame(rec_inputs)
    for c in KEY:supplied[c]=supplied[c].astype(str)
    supplied=inputs[KEY].merge(supplied,on=KEY,how="left",sort=False,validate="one_to_one")
    if not np.allclose(supplied[FEATURES].to_numpy(dtype=float),x,rtol=0,atol=1e-10):raise ValueError("Fields not aligned with registered inputs")

def proposal(g,field_file,state,price,controls=True,primary_permitted=True):
    x,act,reasons=prepare(g);f=field_inputs(g,field_file)
    if not primary_permitted:
        act[:]=False
        reasons=[(why+"|" if why else "")+"extractor_eligibility" for why in reasons]
    result=propose(state,x,g.condition_id.to_numpy(),g.stratum_id.to_numpy(),act,price,
                   lambda ids,law:f[ids,law],controls=controls)
    result["direct"]=f[:,0]-result["ap"]
    return result,reasons

def require_deposit(path):
    rec=loadj(path)
    if not rec.get("public_record_url","").startswith("https://zenodo.org/records/") or not rec.get("published_utc"):
        raise ValueError("Verified public record and timestamp required before actual K scores")
    if rec.get("protocol_sha256")!=digest(HERE.parent/"s0/protocol_v1.md"):raise ValueError("Registered protocol hash mismatch")
    return rec

def group_readings(path,inputs,*,anchors=None):
    raw=pd.read_csv(path,dtype={k:str for k in KEY})
    if not set([*KEY,"replicate_id","quantity","reading_um"])<=set(raw):raise ValueError("Invalid extraction schema")
    raw=raw.loc[raw.quantity.astype(str).str.lower().eq("depth")].copy()
    if anchors is not None and set(map(tuple,raw[KEY].to_numpy()))!=anchors:
        raise ValueError("Anchor release contains a missing or non-anchor condition")
    if raw.duplicated(KEY+["replicate_id"]).any():raise ValueError("Duplicate physical replicate; resolve independent digitization before grading")
    if raw.reading_um.isna().any() or (raw.reading_um<0).any():raise ValueError("Missing or negative registered target; do not silently alter weights")
    means=raw.groupby(KEY,as_index=False).reading_um.mean()
    joined=inputs[KEY].merge(means,on=KEY,how="left",validate="one_to_one",sort=False)
    if anchors is None and (len(means)!=len(inputs) or joined.reading_um.isna().any()):raise ValueError("Observation ID mismatch")
    return joined.reading_um.to_numpy()

def calibrate(args):
    require_deposit(args.deposit)
    manifest=loadj(args.manifest);state,ks,price=training();scores={}
    for item in manifest["campaigns"]:
        if "specimen_family" not in item or not item["specimen_family"]:raise ValueError("Unidentified calibration lineage")
        g=read_inputs(item["inputs"]);name=g.campaign_id.iloc[0]
        if name in scores:raise ValueError("Duplicate K campaign; merge related studies in the manifest")
        verify_field_bank(item["fields"],g)
        if item["name"]!=name:raise ValueError("Calibration name mismatch")
        res,_=proposal(g,item["fields"],state,price,controls=False)
        target=group_readings(item["readings"],g);scores[name]={}
        for m,d,a,mask in terms(res,target):
            if not np.any(mask):continue
            w=np.full(mask.sum(),1./mask.sum());avg=float(w@a[mask]);sig=.05*avg
            k=ks["M7"][0 if m.endswith("1100") else 1] if m.startswith("M7_") else ks[m]
            q,_,_=score_event(target[mask],a[mask],d[mask],k["klo"],a[mask]/avg,w,sig,sig)
            scores[name][m]=q
        if "M7_1100" in scores[name]:scores[name]["M7"]=max(scores[name].pop("M7_1100"),scores[name].pop("M7_1105"))
    freeze(args.output,dict(scores=scores,manifest=digest(args.manifest),public_deposit=digest(args.deposit),kappa=ks,
                            specimen_families={v["name"]:v["specimen_family"] for v in manifest["campaigns"]}))

def radii(cal,exclude):
    q={};counts={}
    for m in ("M6","M7","M8","M9"):
        entries=[v[m] for k,v in cal["scores"].items() if k not in exclude and m in v]
        counts[m]=len(entries)
        q[m]=max(entries) if entries else 0.
    return q,counts

def receipts_bundle():
    files=[Path(__file__),HERE/"registered_forecast.py",HERE/"single_field.py",HERE/"locked_field.py",DEV/"certificate_model.py",
           DEV/"h200_solver_runtime.json",
           DEV/"domain_inputs.json",HERE.parent/"s1/fit_feasibility_receipt.json",DEV/"fit_only.csv",
           HERE/"handoff/inputs_only.csv",*sorted((DEV/"h200_F").glob("F*.npz"))]
    return {str(p.relative_to(HERE.parent)).replace("\\","/"):digest(p) for p in files}

def stage1(args):
    require_deposit(args.deposit)
    if receipts_bundle()!=loadj(args.code_lock)["files"]:raise ValueError("Prediction code or fixed inputs changed")
    state,ks,price=training();cal=loadj(args.calibration)
    if cal["kappa"]!=normalize(ks) or cal["public_deposit"]!=digest(args.deposit):raise ValueError("Calibration contract mismatch")
    if args.extra_digit_um<0 or not np.isfinite(args.extra_digit_um):raise ValueError("Invalid reader discrepancy")
    if len(args.sealed_sha256)!=64 or any(v not in "0123456789abcdef" for v in args.sealed_sha256):
        raise ValueError("Invalid measurement commitment")
    g=read_inputs(args.inputs);verify_field_bank(args.fields,g,args.code_lock)
    eligible=(args.exposure=="cleared" and (args.source_kind=="table" or
              (args.source_kind=="double_digitized" and args.extra_digit_um<=3.)))
    res,why=proposal(g,args.fields,state,price,primary_permitted=eligible)
    excluded=[c for c,group in cal["specimen_families"].items() if group==args.specimen_family]
    q,n=radii(cal,excluded)
    # No calibrated certificates for methods without an eligible calibration campaign.
    deploy_ks={m:([dict(k,klo=0.) for k in v] if m=="M7" else dict(v,klo=0.)) if n[m]==0 else v for m,v in ks.items()}
    preds,dec=stage_one(res,deploy_ks,q,args.extra_digit_um)
    cols=g[KEY].copy();cols["primary"]=res["active"];cols["stress_reasons"]=why
    cols["anchor"]=False
    for i in res["anchors"].values():cols.loc[i,"anchor"]=True
    for m,v in preds.items():cols[m]=v
    forecasts=Path(args.output).with_suffix(".csv")
    with forecasts.open("x",encoding="utf-8",newline="") as fp:cols.to_csv(fp,index=False)
    freeze(args.output,dict(stage=1,utc=datetime.now(timezone.utc).isoformat(),code_lock=digest(args.code_lock),
       inputs=digest(args.inputs),fields=digest(args.fields),calibration=digest(args.calibration),public_deposit=digest(args.deposit),
       campaign=g.campaign_id.iloc[0],specimen_family=args.specimen_family,calibration_exclusions=excluded,
       extraction_kind=args.source_kind,exposure=args.exposure,
       counts=n,radii=q,kappa=deploy_ks,extra_digit_um=args.extra_digit_um,forecast_sha256=digest(forecasts),
       ap=res["ap"],d6=res["d6"],ids=res["ids"],strata=res["strata"],anchors=res["anchors"],active=res["active"],
       purchases={"M6":res["m6"],"M7":res["m7"],"M8":res["m8"],**{m:sites for m,(_,sites) in res["checks"].items()}},
       comparator_accounting={"M4":"M6 acquisition plus two full reference source fields per coordinate","M9":"full campaign, one run per coordinate per reported law"},
       decisions=dec,measured_file_commitment=args.sealed_sha256))

def stage2(args):
    lock=loadj(args.stage1);timestamp=loadj(args.timestamp);g=read_inputs(args.inputs)
    if timestamp.get("sha256")!=digest(args.stage1) or not timestamp.get("published_utc") or not str(timestamp.get("record_url","")).startswith("https://"):
        raise ValueError("First-stage external timestamp is missing")
    if digest(args.inputs)!=lock["inputs"]:raise ValueError("Masked inputs changed")
    if digest(args.code_lock)!=lock["code_lock"] or receipts_bundle()!=loadj(args.code_lock)["files"]:raise ValueError("Forecast code changed")
    ids={tuple(g.iloc[i][KEY]) for i in lock["anchors"].values()}
    target=group_readings(args.anchors,g,anchors=ids) if ids else np.full(len(g),np.nan)
    res={k:np.asarray(lock[k]) for k in ("ap","d6","ids","strata","active")};res["anchors"]=lock["anchors"]
    pred,active,audit=stage_two(res,{s:target[i] for s,i in lock["anchors"].items()},lock["kappa"],lock["radii"],lock["extra_digit_um"])
    cols=g[KEY].copy();cols["score_m8"]=active
    for m,v in pred.items():cols[m]=v
    dest=Path(args.output).with_suffix(".csv")
    with dest.open("x",encoding="utf-8",newline="") as fp:cols.to_csv(fp,index=False)
    freeze(args.output,dict(stage=2,utc=datetime.now(timezone.utc).isoformat(),stage1=digest(args.stage1),
                 anchors_sha256=digest(args.anchors),code_lock=lock["code_lock"],
                 prediction_sha256=digest(dest),decision=audit,external_stage1=digest(args.timestamp)))

def score(args):
    one,two=loadj(args.stage1),loadj(args.stage2)
    if two["stage1"]!=digest(args.stage1) or digest(args.readings)!=one["measured_file_commitment"]:
        raise ValueError("Broken stage-1 or original measurement seal")
    p1=Path(args.stage1).with_suffix(".csv");p2=Path(args.stage2).with_suffix(".csv")
    if digest(p1)!=one["forecast_sha256"] or digest(p2)!=two["prediction_sha256"]:raise ValueError("Prediction file changed")
    df=pd.read_csv(p1,dtype={k:str for k in KEY}).merge(pd.read_csv(p2,dtype={k:str for k in KEY}),on=KEY,validate="one_to_one")
    y=group_readings(args.readings,df);out=[]
    # Anchors excluded from every like-for-like M2/M8 contrast. Unanchored methods are also reported on this common mask.
    for scope,mask in [("all_primary",df.primary.to_numpy()),("nonanchor_primary",df.score_m8.to_numpy()),("stress",~df.primary.to_numpy())]:
        if not mask.any():continue
        for m in [c for c in df if c.startswith("M")]:
            if m in ("M2","M8","M10_candidate_M8") and scope=="all_primary":continue
            base="M2" if m in ("M8","M10_candidate_M8") else "M1"
            e=y[mask]-df.loc[mask,m].to_numpy()
            ref=np.abs(y[mask]-df.loc[mask,base]).mean()
            if m.startswith("M10_candidate"):
                improved=abs(e).mean()<ref
                if not improved:e=y[mask]-df.loc[mask,base].to_numpy()
                m=m.replace("candidate","oracle")
            out.append(dict(campaign=one["campaign"],scope=scope,method=m,n=int(mask.sum()),mae_um=abs(e).mean(),
                 signed_error_um=e.mean(),demeaned_mae_um=abs(e-e.mean()).mean(),own_baseline=base,
                 gain_over_own_baseline_um=ref-abs(e).mean(),gain_over_zero_um=abs(y[mask]-df.loc[mask,"M0"]).mean()-abs(e).mean()))
    frame=pd.DataFrame(out)
    endpoints={}
    for m,scope in [("M6","all_primary"),("M7","all_primary"),("M8","nonanchor_primary")]:
        row=frame.loc[frame.method.eq(m)&frame.scope.eq(scope)] if not frame.empty else frame
        if row.empty:
            endpoints[m]={"scoreable":False};continue
        r=row.iloc[0];gain=float(r.gain_over_own_baseline_um)
        use=bool(two["decision"][2] if m=="M8" else one["decisions"][m]["joint_adopted"] if m=="M7" else one["decisions"][m][2])
        h=max(.5,.05*(float(r.mae_um)+gain))
        endpoints[m]=dict(scoreable=True,adopted=use,gain_um=gain,h_c_um=h,harmful_adoption=bool(use and gain<0.),
                          practically_harmful=bool(use and gain < -h),meaningful_gain=bool(use and gain>=h))
    with Path(args.output).open("x",encoding="utf-8",newline="") as fp:frame.to_csv(fp,index=False)
    freeze(Path(args.output).with_suffix(".endpoints.json"),dict(campaign=one["campaign"],unit="campaign",
        stage1=digest(args.stage1),stage2=digest(args.stage2),released_sha256=digest(args.readings),outcomes=endpoints))
    return out

def main():
    mainp=argparse.ArgumentParser();sub=mainp.add_subparsers(dest="action",required=True)
    definitions={"solver-inputs":["inputs","output"],"calibrate":["deposit","manifest","output"],
       "stage1":["deposit","code-lock","calibration","inputs","fields","specimen-family","sealed-sha256","output"],
       "stage2":["stage1","timestamp","code-lock","inputs","anchors","output"],
       "score":["stage1","stage2","readings","output"]}
    for cmd,keys in definitions.items():
        sp=sub.add_parser(cmd)
        for k in keys:sp.add_argument("--"+k,required=True)
        if cmd=="stage1":
            sp.add_argument("--extra-digit-um",type=float,required=True)
            sp.add_argument("--source-kind",choices=("table","double_digitized","single_digitized"),required=True)
            sp.add_argument("--exposure",choices=("cleared","exposed","unresolved"),required=True)
    args=mainp.parse_args()
    if args.action=="solver-inputs":solver_table(args.inputs,args.output)
    elif args.action=="calibrate":calibrate(args)
    elif args.action=="stage1":stage1(args)
    elif args.action=="stage2":stage2(args)
    else:score(args)
if __name__=="__main__":
    main()
