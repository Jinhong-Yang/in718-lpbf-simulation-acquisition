"""End-to-end fixture. Only generated parameters, artificial targets, and genuine F fit files are used."""
from pathlib import Path
from types import SimpleNamespace as Args
from tempfile import TemporaryDirectory
import sys
import json
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"s4"))
import campaign_pipeline as cp
from registered_forecast import stage_one,stage_two

def audit():
    proto=cp.receipts_bundle()
    state,ks,price=cp.training()
    with TemporaryDirectory() as td:
        d=Path(td);mask=pd.read_csv(ROOT/"s4/handoff/inputs_only.csv")
        # Eligible toy settings drawn by the fixture; none originate in an S4 campaign.
        for i,v in enumerate([1150.,1250.,1375.,1500.]):
            row=dict(campaign_id="fixture",stratum_id="one",condition_id=str(i),source_table_or_figure="fixture",
                    alloy="IN718",machine="fixture",substrate="IN718",power_W=195.+i,speed_mm_s=v,spot_um=95.,
                    spot_definition="D4sigma",spot_provenance="known",preheat_C=25.,powder_present=False,powder_layer_um=0.,
                    depth_reference_plane="pre_scan_substrate_surface",track_count=1,section_count=1,replicate_count=1,
                    input_missing_reason="")
            mask.loc[len(mask)]=row
        inp=d/"input.csv";mask.to_csv(inp,index=False)
        field=mask[cp.KEY].copy();field["sim_1100"]=[75.,71.,86.,65.];field["sim_1105"]=[74.,73.,87.,59.]
        ff=d/"fields.csv";field.to_csv(ff,index=False)
        measured=mask[cp.KEY].copy();measured["replicate_id"]="r";measured["quantity"]="depth";measured["reading_um"]=[76.,70.,82.,65.]
        full=d/"measure.csv";measured.to_csv(full,index=False)
        lock=d/"model.json";cp.freeze(lock,dict(files=proto))
        deposit=d/"MOCK_ONLY.txt";deposit.write_text("Local technical fixture. No public deposit and no K score.")
        cal=d/"toy.json";cp.freeze(cal,dict(kappa=ks,public_deposit=cp.digest(deposit),
            scores={"generated":{"M6":1.,"M7":1.,"M8":1.,"M9":1.}},specimen_families={"generated":"fixture_training"}))
        stage1=d/"one.json"
        kw=dict(inputs=inp,fields=ff,code_lock=lock,calibration=cal,deposit=deposit,output=stage1,
                sealed_sha256=cp.digest(full),specimen_family="fixture_test",extra_digit_um=0.,
                source_kind="table",exposure="cleared")
        with patch.object(cp,"require_deposit",return_value={"fixture":True}),patch.object(cp,"verify_field_bank",return_value=None):
            cp.stage1(Args(**kw))
        a=cp.loadj(stage1);assert sum(a["active"])==4 and len(a["anchors"])==1
        stamp=d/"fixture_timestamp.json";cp.freeze(stamp,dict(sha256=cp.digest(stage1),published_utc="unit-test-only",record_url="https://fixture.invalid/fixture"))
        anc=d/"anc.csv";measured.iloc[list(a["anchors"].values())].to_csv(anc,index=False)
        stage2=d/"two.json";params=Args(stage1=stage1,timestamp=stamp,code_lock=lock,anchors=anc,inputs=inp,output=stage2)
        wrong=Args(**{**vars(params),"anchors":full})
        try:cp.stage2(wrong)
        except ValueError as e:assert "non-anchor" in str(e)
        else:raise AssertionError("The anchor-only boundary failed")
        cp.stage2(params);sargs=Args(stage1=stage1,stage2=stage2,readings=full,output=d/"score.csv")
        scores=pd.DataFrame(cp.score(sargs));assert {"M6","M7","M8","M2","M9_direct","M5_KOH_VOI","M10_oracle_M6"}<=set(scores.method)
        assert set(scores.loc[scores.scope.eq("nonanchor_primary"),"n"])=={3}
        try:cp.require_deposit(deposit)
        except (ValueError,KeyError):pass
        else:raise AssertionError("A fixture was accepted as public")
        # Exercise genuine purchase/anchor/acceptance branches independent of the fitted near-zero slopes.
        res,_=cp.proposal(cp.read_inputs(inp),ff,state,price)
        res["d6"]=np.array([1.,10.,20.,30.]);res["d7"]=np.stack([res["d6"],res["d6"]])
        k={"klo":1.,"khat":1.};kappa={m:k for m in ("M6","M8","M9")};kappa["M7"]=[k,k]
        q={m:0. for m in kappa}
        preds,decision=stage_one(res,kappa,q)
        assert decision["M6"][2] and decision["M7"]["joint_adopted"]
        ap,d,used=stage_two(res,{label:res["ap"][i]+3 for label,i in res["anchors"].items()},kappa,q)
        assert used[2]
        n=int(res["active"].sum())
        receipt=dict(fixture_only=True,real_K_scores=0,real_S4_inputs=0,conditions=n,after_anchor=3,
             methods_scored=scores.method.nunique(),nonanchor_release_rejected=True,
             positive_certificate_branches_exercised=["M6","M7","M8"],F_deployed_kappa=ks,files=proto)
    (ROOT/"tests/blind_pipeline_receipt.json").write_text(json.dumps(cp.normalize(receipt),indent=2)+"\n")
    print("pipeline verified",receipt["methods_scored"],"methods", "true K scores 0", "F M6",ks["M6"])
if __name__=="__main__":
    audit()
