"""Report complete S3 panels with campaign-level denominators and paired cluster intervals."""
import argparse
import gzip
import json
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pandas as pd

from world_generator import CELLS,HERE,STUDY,load_worlds,read,sha
from run_single_worlds import require_gate

BOOTSTRAP_DRAWS=2000
KEYS=["S","phi","kappa_center"]
SCORE_METRICS=("mae_um","centered_mae_um","signed_observed_minus_predicted_um","gain_own_um","gain_zero_um",
               "solver_invocations","charged_measured_seconds","adopted","harmful_adoption","practical_harm",
               "meaningful_gain","event_covered","oracle_recovery")


class ClusterIntervals:
    def __init__(self,labels,weights,key,panel):
        self.weights=np.asarray(weights,float)
        _,self.ix=np.unique(np.asarray(labels,dtype=str),return_inverse=True)
        self.n=int(self.ix.max())+1
        seed=np.random.SeedSequence([2026120212,1 if panel=="multitrack" else 2,int(key[0]),int(key[1]),int(2*key[2])])
        rng=np.random.default_rng(seed)
        self.counts=rng.multinomial(self.n,np.full(self.n,1/self.n),size=BOOTSTRAP_DRAWS)
        if not np.isfinite(self.weights).all() or np.any(self.weights<=0):
            raise ValueError("Invalid joint campaign weight")

    def ratio(self,numerator,denominator):
        y=np.asarray(numerator,float);d=np.asarray(denominator,float)
        keep=np.isfinite(y)&np.isfinite(d)
        if np.any(d[keep]<0):
            raise ValueError("Ratio denominator must be nonnegative")
        w=self.weights[keep]
        ix=self.ix[keep]
        sy=np.bincount(ix,weights=y[keep]*w,minlength=self.n)
        sd=np.bincount(ix,weights=d[keep]*w,minlength=self.n)
        boot_den=self.counts@sd
        supported=boot_den>0
        nclusters=int((sd>0).sum())
        y0=float(sy.sum()/sd.sum()) if sd.sum()>0 else np.nan
        lo=hi=np.nan
        if nclusters>=2 and supported.any():
            samples=(self.counts@sy)[supported]/boot_den[supported]
            lo,hi=np.quantile(samples,[.025,.975])
        return dict(estimate=y0,lo95=float(lo),hi95=float(hi),observed_worlds=int(keep.sum()),
            nonzero_denominator_worlds=int((d[keep]>0).sum()),denominator_clusters=nclusters,
            weighted_denominator=float(sd.sum()),valid_bootstrap_draws=int(supported.sum()),
            effective_worlds=float(w.sum()**2/(w@w)) if len(w) else 0.)


def outcome_rows(info,ordinal):
    for result in info["results"]:
        r=dict(result)
        r["world"]=ordinal
        r.setdefault("scope","pad")
        if "registered_source_calls" in r:
            r["solver_invocations"]=r["registered_source_calls"]
            r["charged_measured_seconds"]=r["source_wall_seconds_charged"]
        # The registered M3 single-track controls always apply their correction. Even a
        # zero correction cannot create harmful adoption. The denominator is all scored campaigns.
        if r["method"].startswith("M3_") and "harmful_adoption" not in r:
            gain=r["gain_own_um"];threshold=max(.5,.05*(r["mae_um"]+gain))
            r["harmful_adoption"]=gain<0
            r["practical_harm"]=gain< -threshold
            r["meaningful_gain"]=gain>=threshold
        yield r


def summarize_cell(panel,key,infos,design):
    # Reindex every method to the assigned worlds before handling missing fits or metrics.
    identifiers=design.world.astype(int).tolist()
    if len(set(identifiers))!=len(identifiers) or set(infos)!=set(identifiers):
        raise ValueError("World keys differ between design and observed panel")
    draws=[r for i in identifiers for r in outcome_rows(infos[i],i)]
    frame=pd.DataFrame(draws)
    if len(frame) and frame.duplicated(["scenario","scope","method","world"]).any():
        raise ValueError("Duplicate method observation in a campaign")
    n=len(design)
    labels=[f"{a}/{b}" for a,b in zip(design.geometry_block,design.physical)]
    weights={"registered_source_ID_mixture":np.ones(n)}
    if panel=="multitrack":
        weights["equal_unique_source_joint"]=design.joint_weight.to_numpy()
    methods=[]; contrasts=[]; completeness=[]
    for view,w in weights.items():
        sampler=ClusterIntervals(labels,w,key,panel)
        meta=dict(panel=panel,**dict(zip(KEYS,key)),source_weighting=view,assigned_worlds=n,design_clusters=sampler.n)
        complete=np.array([infos[i]["status"]=="scored" for i in identifiers])
        completeness.append(dict(**meta,scored_worlds=int(complete.sum()),unscored_worlds=int(n-complete.sum()),
                             statuses=json.dumps({k:sum(infos[i]["status"]==k for i in identifiers)
                                                  for k in sorted({infos[i]["status"] for i in identifiers})})))
        if not len(frame):
            continue
        for (scenario,scope),group in frame.groupby(["scenario","scope"],sort=True):
            lookup={k:v.set_index("world").reindex(identifiers) for k,v in group.groupby("method")}
            here=dict(**meta,scenario=scenario,scope=scope)
            def value(method,field):
                return pd.to_numeric(lookup[method][field],errors="coerce").to_numpy(dtype=float,na_value=np.nan)
            for method,sub in lookup.items():
                for metric in SCORE_METRICS:
                    if metric=="oracle_recovery":
                        oracle="M10_oracle_"+method
                        if method not in ("M6","M8") or oracle not in lookup: continue
                        v=value(method,"gain_own_um")
                        den=np.maximum(value(oracle,"gain_own_um"),0.)
                    else:
                        if metric not in sub or not sub[metric].notna().any(): continue
                        v=value(method,metric)
                        den=np.where(np.isfinite(v),1.,np.nan)
                    methods.append(dict(**here,method=method,metric=metric,**sampler.ratio(v,den)))
            pairs=[("M6","M1"),("M7","M1"),("M8","M2"),("M9_direct","M0")]
            if panel=="multitrack":
                for seed in (12007,13009,14009,15013,16001):
                    for budget in (2,4):
                        for suffix in ("","_historical_gate"):
                            policy=f"M3_ppo_{seed}_{budget}"+suffix
                            reg=f"M3_regression_{seed}_{budget}"+suffix
                            pairs.extend([(policy,reg),(policy,"M0")])
            for policy,ref in pairs:
                if policy not in lookup or ref not in lookup: continue
                diff=value(ref,"mae_um")-value(policy,"mae_um")
                contrasts.append(dict(**here,policy=policy,reference=ref,metric="reference_MAE_minus_policy_MAE_um",
                                      **sampler.ratio(diff,np.ones(n))))
            if panel=="multitrack":
                for b in (2,4):
                    values=[]
                    for i in identifiers:
                        rows=infos[i].get("post_release_oracle_headroom",{}).get(scenario,[])
                        values.append(next((v["oracle_minus_fixed_gain_um"] for v in rows if v["history_calls"]==b),np.nan))
                    contrasts.append(dict(**here,policy=f"hindsight_best_at_{b}_calls",reference=f"fixed_at_{b}_calls",
                                          metric="reference_MAE_minus_policy_MAE_um",**sampler.ratio(values,np.ones(n))))
        for (scope,method),pair in frame.groupby(["scope","method"]):
            m=pair.pivot(index="world",columns="scenario",values="mae_um").reindex(identifiers)
            if set(m.columns)!={"exchangeable","double_test_offset"}: raise ValueError("Broken paired offset design")
            diff=m["double_test_offset"].to_numpy()-m["exchangeable"].to_numpy()
            contrasts.append(dict(**meta,scenario="paired_offset_change",scope=scope,policy=method,reference=method,
                                  metric="doubled_minus_matched_MAE_um",**sampler.ratio(diff,np.ones(n))))
    return methods,contrasts,completeness


def rank_context(all_methods):
    subset=all_methods.query("panel=='multitrack' and scenario=='exchangeable' and S==1 and phi==1 and metric=='mae_um'")
    names={"ppo":"M3_ppo_12007_4_historical_gate","regression":"M3_regression_12007_4_historical_gate",
           **{s:f"M3_{s}_0_4_historical_gate" for s in ("fixed","greedy","gp")}}
    # Use the already reported all-time 229 four-call deployed forecasts on all six 2025
    # plates. The same historical gate is used on the synthetic side.
    path=STUDY/"s1/operator_factorial_plates.csv"
    meta=STUDY/"s1/exposed_predictions.csv.gz"
    x=pd.read_csv(path).query("operator=='O1' and source==229 and location_source=='native_ind24' and application=='ind24_GP_gate'").copy()
    lag=pd.read_csv(meta,usecols=["unit","lag_ms"]).dropna().drop_duplicates()
    lag=lag[lag.unit.isin(x.plate)].rename(columns={"unit":"plate"})
    x=x.merge(lag,on="plate",validate="many_to_one")
    assert x.plate.nunique()==6 and x.lag_ms.nunique()==2
    out=[]
    for (center,weight),g in subset.groupby(["kappa_center","source_weighting"]):
        series=g.set_index("method").estimate
        for label,physical in [("all_6_plates",x),*[(f"lag_{v:g}ms",z) for v,z in x.groupby("lag_ms")]]:
            real=physical.groupby("selector").mae_um.mean().reindex(names)
            synth=series.reindex(list(names.values())).to_numpy()
            assert real.notna().all() and np.isfinite(synth).all()
            sr=pd.Series(synth).rank(method="average").to_numpy()
            rr=real.rank(method="average").to_numpy()
            rho=float(np.corrcoef(sr,rr)[0,1]) if np.ptp(sr)>0 and np.ptp(rr)>0 else np.nan
            out.append(dict(kappa_center=center,source_weighting=weight,real_panel=label,plates=physical.plate.nunique(),
                      selectors=len(names),spearman_rho=rho,descriptive_only=True))
    return pd.DataFrame(out)


def main():
    require_gate()
    args=argparse.ArgumentParser()
    args.parse_args()
    audit=pd.read_csv(HERE/"multitrack_assignment_checks.csv").set_index([*KEYS,"world"],verify_integrity=True)
    summaries=[]; comparisons=[]; counts=[]; inputs={}
    for panel,fn in [("multitrack","multi_world_results.sqlite"),("singletrack","single_world_results.sqlite")]:
        p=HERE/fn
        if not p.is_file():
            raise ValueError(f"Complete {panel} panel is required before reporting")
        design=load_worlds(panel).query("role=='test'").copy()
        design["physical"]=design.source_id.replace({213:1100})
        design["joint_weight"]=1.
        if panel=="multitrack":
            idx=pd.MultiIndex.from_frame(design[[*KEYS,"world"]])
            matched=audit.loc[idx]
            np.testing.assert_array_equal(matched.geometry_block,design.geometry_block)
            np.testing.assert_array_equal(matched.unique_physical_source,design.physical)
            design["joint_weight"]=matched.equal_physical_sources_joint_weight.to_numpy()
        with sqlite3.connect(p.resolve().as_uri()+"?mode=ro",uri=True) as db:
            db.execute("BEGIN")
            if db.execute("SELECT COUNT(*) FROM worlds").fetchone()[0]!=1800:
                raise ValueError("Incomplete synthetic panel")
            inputs[panel]=json.loads(db.execute("SELECT contract FROM origin WHERE id=1").fetchone()[0])
            inputs[fn]=sha(p)
            for key,part in design.groupby(KEYS,sort=True):
                if len(part)!=50: raise ValueError("Synthetic cell lacks fifty independently drawn worlds")
                records={}
                for world in part.world:
                    key_json=json.dumps([panel,int(key[0]),int(key[1]),float(key[2]),int(world)])
                    row=db.execute("SELECT evidence FROM worlds WHERE world_key=?",(key_json,)).fetchone()
                    if row is None: raise ValueError(f"Missing world {key_json}")
                    item=json.loads(gzip.decompress(row[0]))
                    if item["key"]!=json.loads(key_json): raise ValueError("Stored evidence has different origin")
                    if item["status"]=="scored":
                        fact=part[part.world==world].iloc[0]
                        if panel=="multitrack":
                            assert item["geometry_block"]==fact.geometry_block and item["source_id"]==fact.source_id
                        else:
                            assert item["true_test_source"]==fact.source_id
                    records[int(world)]=item
                a,b,c=summarize_cell(panel,key,records,part.sort_values("world"))
                summaries.extend(a);comparisons.extend(b);counts.extend(c)
    all_results=pd.DataFrame(summaries)
    tables={"method_cells.csv.gz":all_results,"paired_cells.csv.gz":pd.DataFrame(comparisons),
            "panel_completeness.csv":pd.DataFrame(counts),"historical_rank_context.csv":rank_context(all_results)}
    inputs.update({p.name:sha(p) for p in [Path(__file__),STUDY/"s1/operator_factorial_plates.csv",STUDY/"s1/exposed_predictions.csv.gz",
                                            HERE/"world_design_lock.json",HERE/"multitrack_assignment_checks.csv"]})
    destination=HERE/"summary"
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as td:
        staging=Path(td)
        for name,table in tables.items():
            path=staging/name
            table.to_csv(path,index=False,compression={"method":"gzip","mtime":0} if name.endswith(".gz") else None)
        info={"inputs":inputs,"files":{n:sha(staging/n) for n in tables},"bootstrap_draws":BOOTSTRAP_DRAWS,
              "cluster":"Test geometry block crossed with unique physical source, same bootstrap for all methods, matched and paired stress.",
              "single_track_caution":"One process grid and two source clusters. These cluster intervals are descriptive and support no broad cross-geometry or physical uncertainty claim.",
              "denominators":"Recovery is the ratio of weighted sums. A zero oracle denominator is undefined. Every cell reports fit failures and evaluated event denominators."}
        rec=staging/"summary.json"
        rec.write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
        if (destination/rec.name).exists() and read(destination/rec.name)!=info:
            raise ValueError("Previous summary differs in inputs or results")
        for name in [*tables,rec.name]:
            (staging/name).replace(destination/name)
    print("S3 panels summarized",len(counts),len(summaries),len(comparisons))


if __name__=="__main__":
    main()
