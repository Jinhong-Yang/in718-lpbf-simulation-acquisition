"""Run S1-F5 once after public deposit, using the physically coherent G1 reference fields."""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gate_math import evaluate, gain, offset_diagnostic

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
WORK = STUDY.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def reference_fields(folder, design, deposit_sha):
    manifest = read(folder / "field_manifest.json")
    stamp = manifest["stamp"]
    assert stamp["stage"] == "gminus1" and stamp["public_deposit_sha256"] == deposit_sha
    assert stamp["design"] == sha(STUDY/"development/multitrack_bank/bank_design.json")
    assert manifest["blocks"] == 24 and manifest["gpu"] == "NVIDIA H200 NVL"
    for name, expected in manifest["files"].items():
        assert sha(folder/name) == expected, name
    settings = list(itertools.product(design["gate_laws"], range(3), range(3), design["histories"]))
    field = np.empty((len(settings),4,3,45))
    for c, program in enumerate(design["gminus1_programs"]):
        for wi,h in itertools.product(range(3),design["histories"]):
            p = folder/f"{program[0]}_w{wi}_{h}.npz"
            j = read(p.with_suffix(".json"))
            assert j["stamp"] == stamp and j["program"] == program and j["wind_m_s"] == design["wind"][wi]
            assert j["history"] == h and j["output_sha256"] == sha(p)
            with np.load(p,allow_pickle=False) as z:
                np.testing.assert_array_equal(z["track"],np.arange(1,46))
                np.testing.assert_allclose(z["section_mm"],np.asarray(design["section_fractions"])*program[1])
                for law,ai in itertools.product(design["gate_laws"],range(3)):
                    col = np.flatnonzero((z["source_id"]==law)&(z["attenuation"]==design["attenuation"][ai])).item()
                    field[settings.index((law,wi,ai,h)),c] = z["depth_um"][:,:,col]
    assert field.shape == (36,4,3,45) and np.isfinite(field).all() and (field>0).all()
    return settings,field


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--public-deposit",type=Path,required=True)
    parser.add_argument("--fields",type=Path,required=True)
    args=parser.parse_args()
    design_path=STUDY/"development/multitrack_bank/bank_design.json"
    design=read(design_path)
    deposit=read(args.public_deposit)
    if (deposit.get("public_record_url") != design["public_record_url"] or not deposit.get("published_utc")
            or deposit.get("protocol_sha256") != sha(STUDY/"s0/protocol_v1.md")
            or deposit["protocol_sha256"] != design["protocol_sha256"]):
        raise ValueError("S1-F5 requires the public Zenodo record, timestamp and matching operative protocol")
    published=datetime.fromisoformat(deposit["published_utc"])
    if published.tzinfo is None or published>datetime.now(timezone.utc):
        raise ValueError("Invalid public deposit timestamp")
    bank=args.fields/"field_manifest.json"
    source_paths=[Path(__file__),HERE/"gate_math.py",design_path,HERE/"exposed_predictions.csv.gz",
                  HERE/"diagnostics_receipt.json",STUDY/"s2/operator_selection.json",STUDY/"s2/2022_development_fit.json",
                  STUDY/"s2/2022_development_slopes.csv",STUDY/"s2/2022_development_bias.csv",
                  WORK/"h200_completion_20261127/evaluation/archive_key_map.csv",args.public_deposit,bank]
    assert sha(HERE/"exposed_predictions.csv.gz")==read(HERE/"diagnostics_receipt.json")["outputs"]["exposed_predictions.csv.gz"]
    observed_operator=read(STUDY/"s2/operator_selection.json")["selected"]
    if observed_operator!="O1":raise ValueError("Field bank does not match the development-selected operator")
    settings,worlds=reference_fields(args.fields,design,sha(args.public_deposit))
    earliest=min(datetime.fromisoformat(read(args.fields/name)["start_utc"])
                 for name in read(bank)["files"] if name.endswith(".json"))
    if not published<earliest:
        raise ValueError("Formal calculation was not preceded by a public deposit")
    identity={p.name:sha(p) for p in source_paths}
    final=HERE/"gate_G1.json"
    if final.exists():
        previous=read(final)
        if previous["input_sha256"]!=identity or any(sha(HERE/k)!=v for k,v in previous["tables"].items()):
            raise ValueError("Prior formal result cannot be replaced")
        print("Previously completed G-1 result verified");return
    start_path=HERE/"gate_G1_first_evaluation.json"
    if start_path.exists():
        if read(start_path)["input_sha256"]!=identity:raise ValueError("Different inputs after one-time evaluation started")
    else:
        with start_path.open("x",encoding="utf-8") as fp:
            json.dump({"utc":datetime.now(timezone.utc).isoformat(),"input_sha256":identity},fp,indent=2)
    # Only this block joins previously exposed depths to the new G1 references.
    rows=pd.read_csv(HERE/"exposed_predictions.csv.gz")
    rows=rows[rows.panel.eq("nist2025_0")].copy()
    keys=["unit","coord"]
    plate=rows.drop_duplicates(keys).sort_values(keys).reset_index(drop=True)
    assert len(plate)==810 and plate.unit.nunique()==6
    section=plate.stratum.str[1:].astype(int).to_numpy()-1
    track=plate.coord.str.rsplit("_",n=1).str[-1].astype(int).to_numpy()-1
    delay=plate.lag_ms.to_numpy()
    case=2*(section<2).astype(int)+(delay==5.).astype(int)
    assert set(delay)=={.75,5.} and set(case)=={0,1,2,3}
    weights=(1/(plate.unit.nunique()*plate.groupby("unit").coord.transform("size"))).to_numpy()
    obs=plate.y.to_numpy()
    theta=worlds[:,case,section,track]
    fit=read(STUDY/"s2/2022_development_fit.json")
    bias=pd.read_csv(STUDY/"s2/2022_development_bias.csv").query("method=='common_um'").set_index("plate")
    slopes=pd.read_csv(STUDY/"s2/2022_development_slopes.csv").query("plate=='combined'").set_index("method")
    declared=read(STUDY/"s2/operator_selection.json")
    assert all(f["selected"]=="O1" for f in declared["folds"])
    pos=np.array([design["gminus1_programs"][i][1]*design["section_fractions"][s] for i,s in zip(case,section)])
    covariates=np.column_stack([track+1,np.where(track==0,0.,delay),pos])
    names=["track","incoming_gap_ms","section"]
    structure=(covariates-np.array([fit["structure_centers"][k] for k in names]))@np.array([fit["structure_coefficients"][k] for k in names])
    prior_correction=fit["mu_a_um"]+structure
    metrics=[];individual=[];by_plate=[];bounds=[]
    for (run,method),g in rows.groupby(["run","method"],sort=True):
        g=g.sort_values(keys).reset_index(drop=True)
        if not g[keys].equals(plate[keys]):raise ValueError("Unmatched historical forecast coordinates")
        np.testing.assert_allclose(g.y,obs,rtol=0,atol=1.e-9)
        a=g.a.to_numpy();delta=g.p.to_numpy()-a
        for version,b in [("historical_common",a),("2022_bias_structure",a+prior_correction)]:
            ev=evaluate(theta,obs,b,delta,weights)
            theta_gain=ev.pop("theta_gains")
            repeated={"run":run,"method":method,"baseline":version}
            metrics.append(dict(**repeated,common_mae_um=float(weights@abs(obs-b)),
                                mean_absolute_shift_um=float(weights@abs(delta)),**ev))
            for val,(law,wi,ai,hist) in zip(theta_gain,settings):
                individual.append(dict(**repeated,law=law,wind_m_s=design["wind"][wi],attenuation=design["attenuation"][ai],
                                       history=hist,reference_gain_um=val))
            for unit,ix in plate.groupby("unit").indices.items():
                by_plate.append(dict(**repeated,unit=unit,computed_coordinates=len(ix),
                    measured_gain_um=float(gain(obs[ix],b[ix],delta[ix],weights[ix]/weights[ix].sum()))))
            for label,row in bias.iterrows():
                B=abs(row.bias_um);E=row.mean_centered_mae_um
                lb3,b_star=offset_diagnostic(theta.min(0),theta.max(0),b,delta,weights,B)
                # One physical 2022 campaign. Report both fixed descriptive surrogate slopes for every method.
                for fit_name in ["ppo","direct"]:
                    k=float(slopes.loc[fit_name,"khat_descriptive"])
                    center=b+k*delta
                    lb0,_=offset_diagnostic(center,center,b,k*delta,weights,B)
                    bounds.append(dict(**repeated,offset_source_2022=label,slope_source_2022=fit_name,
                        in_sample_slope=k,B_um=B,E_um=E,P3_theta_interval_LB_um=lb3,B_star_um=b_star,
                        retrospective_P5_like_LB_um=lb0-2*E,required_mean_adopted_shift_above_um=2*E,
                        adopted_shift_amplitude_um=float(weights@abs(k*delta))))
    output=pd.DataFrame(metrics)
    query=output[output.baseline.eq("historical_common")]
    prim=query[query.run.isin(["frozen_constrained_main","ind24_O1_four"])]
    challengers=prim[(prim.mean_absolute_shift_um>0)&prim.m4_adopt&(prim.measured_gain_um<0)]
    controls=query[((query.run=="matched_O0_four")&(query.method=="ppo"))|
                   ((query.run=="ind24_O1_four")&(query.method=="offline_gp"))]
    tables={}
    for filename,frame in [("gate_G1_methods.csv",output),("gate_G1_by_world.csv",pd.DataFrame(individual)),
                           ("gate_G1_by_plate.csv",pd.DataFrame(by_plate)),("gate_G1_bounds.csv",pd.DataFrame(bounds))]:
        target=HERE/filename;part=target.with_suffix(".part")
        frame.to_csv(part,index=False);part.replace(target);tables[filename]=sha(target)
    report={"completed_utc":datetime.now(timezone.utc).isoformat(),"input_sha256":identity,"tables":tables,
            "H_G1_any_harmful_approval_in_main_or_four_call":bool(len(challengers)),
            "harmful_approvals_in_those_families":challengers[["run","method","measured_gain_um"]].to_dict("records"),
            "prespecified_controls":controls[["run","method","m4_adopt","measured_gain_um"]].to_dict("records"),
            "independent_multitrack_calibration_campaigns":0,"calibrated_multitrack_claim":False,
            "interpretation":"The literal M4 tests one coherent reference state at a time. The P3 radius instead uses the coordinate-wise envelope of those states. P5-type bounds use descriptive 2022 slopes as hypothetical lower slopes and are not calibrated certificates.",
            "coordinate_note":"The four historical exposed programs use the frozen section fractions. P1/P2 sample the long scan, P3 the short scan. The three repeated plates in each lag share a simulated program. The archived P2 fraction corresponds to 2.545 mm in the historical absolute frame, 0.001 mm from the source table."}
    with final.open("x",encoding="utf-8") as fp:
        json.dump(report,fp,indent=2,allow_nan=False);fp.write("\n")
    print("Formal G-1 completed",sha(final))


if __name__=="__main__":
    main()
