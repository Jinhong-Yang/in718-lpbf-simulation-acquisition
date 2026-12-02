"""Calibrate from eligible public campaigns only after the verified protocol is publicly available."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
WORK=STUDY.parent
sys.path.insert(0,str(STUDY/"s4"))
from campaign_pipeline import KEY, calibrate, read_inputs, require_deposit, radii, verify_field_bank


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def fixed_text(path, text):
    if path.exists():
        if path.read_bytes()!=text.encode("utf-8"):
            raise ValueError(f"Changed calibration artifact {path.name}")
        return
    part=path.with_suffix(path.suffix+".part")
    part.write_bytes(text.encode("utf-8"));part.replace(path)


def write_record(path,data):
    fixed_text(path,json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--public-deposit",type=Path,required=True)
    args=parser.parse_args()
    args.public_deposit=args.public_deposit.resolve(strict=True)
    deposit=require_deposit(args.public_deposit)
    status=read(STUDY/"s0/registration_status.json")
    expected_url="https://zenodo.org/records/"+status["zenodo"]["reserved_doi"].split(".")[-1]
    if deposit["public_record_url"]!=expected_url:
        raise ValueError("Publication is not the study's reserved Zenodo record")
    published=datetime.fromisoformat(deposit["published_utc"])
    if published.tzinfo is None or published>datetime.now(timezone.utc):
        raise ValueError("Invalid public deposit timestamp")
    out=HERE/"calibration"
    out.mkdir(exist_ok=True)
    eligibility_path=HERE/"k_fields/masked/eligibility.json"
    eligible=read(eligibility_path)
    active=[g["campaign"] for g in eligible["counts"] if g["primary_conditions"]>0]
    if active!=["Florence"] or eligible["formal_calibration_scores_computed"]!=0:
        raise ValueError("Reconcile the calibration assembly with a changed eligibility inventory")
    item=eligible["campaign_files"]["Florence"]
    inp=STUDY/item["inputs"];field=STUDY/item["fields"]
    assert sha(inp)==item["inputs_sha256"] and sha(field)==item["fields_sha256"]
    frame=read_inputs(inp)
    verify_field_bank(field,frame,STUDY/"s0/prediction_code_lock.json")
    pos=WORK/"position_policy_20261129"
    publications=[("giorgetti_plate","single_track_input.csv","preparation.json"),
                  ("baldi_plate","single_track_inputs.csv","inputs.json")]
    sources={}
    for folder,table,proof in publications:
        p=pos/folder/table
        rec=read(pos/folder/proof)
        assert sha(p)==rec["single_sha"] and rec["table_readers"]==2
        sources[p.relative_to(WORK).as_posix()]=sha(p)
    before={"sources":sources,"eligibility":sha(eligibility_path),"public_deposit":sha(args.public_deposit),
            "code_lock":sha(STUDY/"s0/prediction_code_lock.json"),"driver":sha(Path(__file__)),
            "Florence_masked_inputs":sha(inp),"Florence_fields":sha(field)}
    write_record(out/"calibration_inputs_lock.json",before)
    # Table 6 contains one published mean per recipe; no synthetic replicates are constructed.
    g=pd.read_csv(pos/"giorgetti_plate/single_track_input.csv")
    if set(g.recipe)!=set(range(1,26)) or len(g)!=25:
        raise ValueError("Expected 25 Giorgetti input conditions")
    gs=pd.DataFrame({"campaign_id":"Florence","stratum_id":"powder_30","condition_id":"G"+g.recipe.astype(str),
                     "replicate_id":"Table6_published_condition_mean","quantity":"depth","reading_um":g.depth})
    # Baldi's height groups are distinct specimens at two nominal recipes. Both are outside the
    # fixed enthalpy support. Retain the observed specimen means for provenance; neither is scored.
    b=pd.read_csv(pos/"baldi_plate/single_track_inputs.csv")
    if len(b)!=17 or b.specimen.duplicated().any() or set(b.thickness)!={40,60}:
        raise ValueError("Unexpected Baldi specimen grouping")
    bs=pd.DataFrame({"campaign_id":"Florence","stratum_id":"powder_"+b.thickness.astype(str),
                     "condition_id":"B"+b.thickness.astype(str),"replicate_id":"specimen_"+b.specimen.astype(str),
                     "quantity":"depth","reading_um":b.depth})
    grouped=pd.concat([gs,bs],ignore_index=True).sort_values(KEY+["replicate_id"])
    assert set(map(tuple,grouped[KEY].to_numpy()))==set(map(tuple,frame[KEY].to_numpy()))
    readings=out/"Florence_published_means.csv"
    fixed_text(readings,grouped.to_csv(index=False,lineterminator="\n"))
    brief=out/"manifest.json"
    # The frozen calibrator accepts paths. Emit them relative to the study root and set it for this invocation.
    worklist={"campaigns":[{"name":"Florence","specimen_family":"Florence_Renishaw_Giorgetti_Baldi",
                           "inputs":inp.relative_to(STUDY).as_posix(),"fields":field.relative_to(STUDY).as_posix(),
                           "readings":readings.relative_to(STUDY).as_posix()}],
              "excluded_by_domain":[row["campaign"] for row in eligible["counts"] if not row["primary_conditions"]],
              "input_lock":sha(out/"calibration_inputs_lock.json"),"readings_sha256":sha(readings)}
    write_record(brief,worklist)
    raw=out/"registered_K_scores.json"
    import os
    os.chdir(STUDY)
    if not raw.exists():
        calibrate(SimpleNamespace(deposit=args.public_deposit.resolve(),manifest=brief,output=raw))
    result=read(raw)
    if result["manifest"]!=sha(brief) or result["public_deposit"]!=sha(args.public_deposit):
        raise ValueError("Previously issued calibration does not match this deposit")
    assert set(result["scores"])=={"Florence"}
    views={}
    for name,excluded in {"all_input_eligible":set(),"exclude_AMMT":set(),"exclude_Florence_family":{"Florence"}}.items():
        rs,ns=radii(result,excluded)
        views[name]={"n":ns,"q":{m:v if ns[m] else None for m,v in rs.items()},
                     "conditional_exchangeable_rank_bound":{m:n/(n+1) if n else None for m,n in ns.items()}}
    summary={"registered_scores_sha256":sha(raw),"views":views,
             "LOCO":{"held_out_campaigns":["Florence"],"nonempty_training_calibration_after_holdout":0,
                     "coverage":None,"reason":"Removing the only eligible campaign leaves zero calibration campaigns."},
             "external_empirical_coverage":None, "external_harm_rate":None,
             "same_family_exclusion":"A Florence retrospective target cannot be calibrated using Florence specimens.",
             "input_assumptions":"Includes the tagged nominal Gaussian focus diameter of the Florence development machine. Requiring a documented specimen-specific beam width leaves no scoreable campaigns."}
    write_record(out/"calibration_sensitivity.json",summary)
    print("Public K calibration complete",sha(raw))


if __name__=="__main__":
    main()
