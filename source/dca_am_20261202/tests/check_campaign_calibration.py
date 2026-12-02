"""Check campaign-level calibration, family exclusion and exact rank counts using analytical fixtures."""
import argparse
from contextlib import ExitStack
import hashlib
import itertools
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "s4"))
import campaign_pipeline as cp
from certificate_model import score_event

METHODS = ("M6", "M7", "M8", "M9")


def generated_campaign(folder, name, family, first, second, response, repeats):
    n = len(first)
    template = pd.read_csv(ROOT / "s4/handoff/inputs_only.csv", nrows=0)
    meta = pd.DataFrame({
        "campaign_id": name, "stratum_id": "generated", "condition_id": [str(i) for i in range(n)],
        "source_table_or_figure": "analytical fixture", "alloy":"IN718", "machine":"generated", "substrate":"IN718",
        "power_W":200., "speed_mm_s":1450., "spot_um":95., "spot_definition":"D4sigma",
        "spot_provenance":"analytical fixture", "preheat_C":25., "powder_present":False, "powder_layer_um":0.,
        "depth_reference_plane":"pre_scan_substrate_surface", "track_count":1, "section_count":1,
        "replicate_count":repeats, "input_missing_reason":""
    }).reindex(columns=template.columns)
    inputs = folder / (name + "_inputs.csv")
    meta.to_csv(inputs,index=False)
    fields = folder / (name + "_fields.csv")
    meta[cp.KEY].assign(sim_1100=100.+first,sim_1105=100.+second).to_csv(fields,index=False)
    target = folder / (name + "_generated.csv")
    shifts = np.zeros(1) if repeats == 1 else np.linspace(-1.,1.,repeats)
    pd.concat([meta[cp.KEY].assign(replicate_id=f"g{r}",quantity="depth",reading_um=100.+response+s)
               for r,s in enumerate(shifts)],ignore_index=True).to_csv(target,index=False)
    return {"name":name,"specimen_family":family,"inputs":str(inputs),"fields":str(fields),"readings":str(target)}


def fixed_proposal(g, fields, _state, _price, controls=True, primary_permitted=True):
    observations = cp.field_inputs(g,fields)
    n = len(g)
    base = np.full(n,100.)
    shifts = (observations-base[:,None]).T
    active = np.full(n,primary_permitted)
    sites = (0,) if n else ()
    out = {"ap":base,"d6":shifts[0],"d7":shifts,"direct":shifts[0],"active":active,
           "ids":g.condition_id.to_numpy(),"strata":g.stratum_id.to_numpy(),"anchors":{"generated":0},
           "m6":sites,"m7":sites,"m8":sites,"checks":{"M1":(base,()),"M0":(base,())}}
    return out, [""]*n


def calibrate(folder, name, records, deposit):
    manifest = folder / (name + "_sources.json")
    cp.freeze(manifest,{"campaigns":records})
    dest = folder / (name + "_scores.json")
    cp.calibrate(SimpleNamespace(manifest=manifest,deposit=deposit,output=dest))
    return dest, cp.loadj(dest)


def apply_stages(folder, label, case, family, calibration, lock, deposit):
    before = folder / (label + "_before.json")
    cp.stage1(SimpleNamespace(inputs=case["inputs"],fields=case["fields"],code_lock=lock,
            calibration=calibration,deposit=deposit,output=before,sealed_sha256=cp.digest(case["readings"]),
            specimen_family=family,extra_digit_um=0.,source_kind="table",exposure="cleared"))
    meta = cp.loadj(before)
    frame = cp.read_inputs(case["inputs"])
    idx, = meta["anchors"].values()
    held = pd.read_csv(case["readings"],dtype={k:str for k in cp.KEY})
    anchor = folder / (label + "_anchor.csv")
    held.loc[held.condition_id==frame.iloc[idx].condition_id].to_csv(anchor,index=False)
    stamp = folder / (label + "_fixture_stamp.json")
    cp.freeze(stamp,{"sha256":cp.digest(before),"record_url":"https://fixture.invalid",
                     "published_utc":"artificial-fixture-only"})
    after = folder / (label + "_after.json")
    cp.stage2(SimpleNamespace(stage1=before,timestamp=stamp,code_lock=lock,inputs=case["inputs"],anchors=anchor,output=after))
    a = pd.read_csv(before.with_suffix(".csv"))
    b = pd.read_csv(after.with_suffix(".csv"))
    flags = {"M6":meta["decisions"]["M6"][2],"M7":meta["decisions"]["M7"]["joint_adopted"],
             "M9":meta["decisions"]["M9_certified"][2],"M8":cp.loadj(after)["decision"][2]}
    np.testing.assert_allclose(b.loc[idx,["M2","M8"]].to_numpy(dtype=float),held.loc[held.condition_id==str(idx)].reading_um.mean())
    for m in METHODS:
        pred, baseline = (b.M8,b.M2) if m=="M8" else (a["M9_certified" if m=="M9" else m],a.M1)
        assert bool(np.any(np.abs(pred-baseline)>1e-9)) == flags[m]
    return {"eligible_by_method":meta["counts"],"adopted":flags,"excluded_campaigns":meta["calibration_exclusions"]}


def rank_experiment():
    base = np.full(4,100.)
    zero = np.zeros(4)
    weights = np.full(4,.25)
    answer = {}
    for label, levels in {"distinct":[.2,.7,1.3,1.8,2.6],"tied":[.2,.2,.7,.7,.7]}.items():
        scores = []
        for q in levels:
            # Symmetric errors about a common baseline. The analytic minimax score equals q for every level.
            y = base + np.array([-1.,1.,-1.,1.])*5*q
            value, _, _ = score_event(y,base,zero,0.,np.ones(4),weights,5.,5.)
            assert abs(value-q) < 1e-10
            scores.append(value)
        answer[label] = {}
        for n in range(1,5):
            inside = total = 0
            for ids in itertools.combinations(range(5),n+1):
                for test in ids:
                    source = {"scores":{str(i):{"M6":scores[i]} for i in ids if i!=test}}
                    radii, counts = cp.radii(source,set())
                    assert counts["M6"] == n and counts["M8"] == 0
                    inside += int(scores[test] <= radii["M6"]+1e-10)
                    total += 1
            assert inside*(n+1) >= n*total
            if label=="distinct":
                assert inside*(n+1) == n*total
            answer[label][n] = {"covered_labelings":inside,"all_labelings":total}
    return answer


def main():
    d = np.array([0.,8.,-8.,16.,-16.])
    with TemporaryDirectory() as td, ExitStack() as stack:
        folder = Path(td)
        deposit = folder/"fixture_only.txt"
        deposit.write_text("Generated numerical fixture. No public protocol timestamp.",encoding="utf8")
        lock = folder/"fixture_lock.json"
        cp.freeze(lock,{"files":{"local_fixture":"generated"}})
        slope = {"klo":.75,"khat":1.}
        slopes = {m:([slope,slope] if m=="M7" else slope) for m in METHODS}
        # Isolate only upstream model/field and external timestamp inputs. Exercise production scoring, radii,
        # family exclusion, both deployment stages, anchor handling and replicate aggregation.
        stack.enter_context(patch.object(cp,"require_deposit",return_value={"fixture":True}))
        stack.enter_context(patch.object(cp,"verify_field_bank",return_value=None))
        stack.enter_context(patch.object(cp,"receipts_bundle",return_value={"local_fixture":"generated"}))
        stack.enter_context(patch.object(cp,"training",return_value=(None,slopes,0.)))
        stack.enter_context(patch.object(cp,"proposal",side_effect=fixed_proposal))
        a = generated_campaign(folder,"multi","family_A",d,d,d,3)
        a_once = generated_campaign(folder,"once","family_A",d,d,d,1)
        b = generated_campaign(folder,"one_condition","family_B",np.array([10.]),np.array([10.]),np.array([10.]),3)
        test = generated_campaign(folder,"target","family_test",d,d,d,1)
        path, fit = calibrate(folder,"only_A",[a],deposit)
        _, single = calibrate(folder,"single_replicates",[a_once],deposit)
        assert fit["scores"]["multi"] == single["scores"]["once"]
        assert set(fit["scores"]["multi"]) == set(METHODS) and max(fit["scores"]["multi"].values()) < 1e-10
        _, mixed = calibrate(folder,"A_and_B",[a,b],deposit)
        radii, counts = cp.radii(mixed,set())
        assert counts == {"M6":2,"M7":2,"M8":1,"M9":2}
        assert "M8" not in mixed["scores"]["one_condition"] and max(radii.values()) < 1e-10
        positive = apply_stages(folder,"one_eligible",test,"family_test",path,lock,deposit)
        excluded = apply_stages(folder,"same_family",test,"family_A",path,lock,deposit)
        assert set(positive["eligible_by_method"].values())=={1} and all(positive["adopted"].values())
        assert set(excluded["eligible_by_method"].values())=={0} and not any(excluded["adopted"].values())
        assert excluded["excluded_campaigns"]==["multi"]
        joint = []
        for i,signal in enumerate((d,-d)):
            x = generated_campaign(folder,f"alternate{i}","family_X",d,-d,signal,1)
            _, two = calibrate(folder,f"opposite{i}",[x],deposit)
            z = [score_event(100.+signal,np.full(5,100.),axis,.75,np.ones(5),np.ones(5)/5,5.,5.)[0] for axis in (d,-d)]
            assert abs(max(z)-two["scores"][x["name"]]["M7"])<1e-10 and min(z)<1e-10<max(z)
            joint.append(int(np.argmax(z)))
        assert joint == [1,0]
    return {"kind":"analytical fixtures","physical_K_scores":0,"external_physical_test_campaigns":0,
            "exact_rank_counts":rank_experiment(),"anchor_only_added_campaign_counts":counts,
            "one_eligible_positive_control":positive,"all_matching_families_excluded":excluded,
            "M7_binding_sources_for_two_cases":joint,"single_vs_triplicate_campaign_score_match":True,
            "scorer_files":{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in
                            [ROOT/"s4/campaign_pipeline.py", ROOT/"s4/registered_forecast.py",
                             ROOT/"development/certificate_model.py",Path(__file__).resolve()]}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    data=json.dumps(main(),indent=2,sort_keys=True,allow_nan=False)+"\n"
    if args.output:
        if args.output.exists():
            assert args.output.read_bytes()==data.encode("utf8")
        else:
            args.output.write_bytes(data.encode("utf8"))
    print(data)
