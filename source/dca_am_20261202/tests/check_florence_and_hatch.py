"""Test Florence anchor arithmetic and both continuous hatch decision rules on generated numbers."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STUDY/"s2"))
sys.path.insert(0,str(STUDY/"s5"))
from florence_retrospective import FEATURES, METHODS, anchored, sha, unanchored
from score_hatch_interval import HATCH, HIGH, LOW, OWN, decision_bank, score


def main():
    inputs = pd.DataFrame([(r,int(h),42.+r+(110-h)/10,70.+r,1.,3.,.65625,1.,0.)
        for r in range(1,6) for h in HATCH], columns=["recipe","hatch","common_overlap_um","common_line_um",
            "section_mm","feature_track","feature_incoming_gap_ms","line_feature_track","line_feature_incoming_gap_ms"])
    fit = {"mu_a_um":2., "structure_centers":dict(zip(FEATURES,[1.,0.,1.])),
           "structure_coefficients":dict(zip(FEATURES,[.5,2.,-.3]))}
    before = unanchored(inputs, fit)
    np.testing.assert_allclose(before.M1 - before.M0, 4.3125)
    np.testing.assert_allclose(before.line_M1 - before.common_line_um, 2.)
    anchors = pd.DataFrame({"recipe":range(1,6),"depth":np.arange(78.,83.),"width":[100.,102.,110.,130.,0.]})
    anchored_values, offset = anchored(before, anchors)
    np.testing.assert_allclose(offset, 5.)
    np.testing.assert_array_equal(anchored_values.M8, anchored_values.M2)
    moved, offset2 = anchored(before, anchors.assign(depth=anchors.depth + 2.))
    np.testing.assert_allclose(offset2-offset, 2.)
    np.testing.assert_allclose(moved.M2-anchored_values.M2,2.)
    np.testing.assert_array_equal(moved[["M0","M1"]],anchored_values[["M0","M1"]])
    assert not anchored_values.query("recipe==5").width_ok.any() and anchored_values.query("recipe==5").ellipse.eq(0).all()

    depth = np.array([[40.,45.,43.],[47.,42.,48.],[43.25,47.5,44.],[46.,45.999,46.5],[42.,42.,42.]])
    guessed = np.array([[47.,49.,45.],[40.,42.,40.],[45.,40.,44.],[46.,47.,48.],[42.,41.,40.]])
    pipe = inputs[["recipe","hatch"]].copy()
    for name, shift in [("M0",0.),("M1",.2),("M2",-.7),("M8",-.7),("ellipse",-1.4)]:
        pipe[name] = (guessed+shift).ravel()
    pipe["width_ok"] = np.array([[1,1,0],[1,1,1],[1,0,1],[0,1,0],[1,1,1]],dtype=bool).ravel()
    truth = inputs[["recipe","hatch"]].copy()
    truth["depth_obs"] = depth.ravel()
    truth["width_ok"] = np.array([[0,1,1],[1,0,1],[1,1,0],[1,0,0],[1,0,0]],dtype=bool).ravel()
    issued = decision_bank(pipe)
    count, details, means = score(truth, issued)
    sorted_pipe = pipe.sort_values(["recipe","hatch"])
    sorted_truth = truth.sort_values(["recipe","hatch"])
    totals = 0
    for joint in (False, True):
        subset = count[count.joint_width.eq(joint)]
        boundary = np.unique(subset.right_um)
        near = np.r_[boundary, np.nextafter(boundary,-np.inf),np.nextafter(boundary,np.inf),np.linspace(LOW,HIGH,97)]
        q = np.unique(near[(near>=LOW)&(near<=HIGH)])
        mode = subset.set_index(["right_um","method"])
        nominal = {m:sorted_pipe[m].to_numpy().reshape(5,3) for m in METHODS}
        wp = sorted_pipe.width_ok.to_numpy().reshape(5,3) if joint else np.ones((5,3),bool)
        wt = sorted_truth.width_ok.to_numpy().reshape(5,3) if joint else np.ones((5,3),bool)
        for threshold in q:
            right = boundary[np.searchsorted(boundary,threshold)]
            passing = [[int(h) for h, d, ok in zip(HATCH,dd,ww) if ok and d>=threshold] for dd,ww in zip(depth,wt)]
            opt = np.array([max(s,default=0) for s in passing])
            choice = {m:np.array([max([int(h) for h,v,w in zip(HATCH,n,ww) if w and v>=threshold],default=0)
                                 for n,ww in zip(nominal[m],wp)]) for m in METHODS}
            for m in METHODS:
                vals = mode.loc[(right,m)]
                act = choice[m]
                assert vals.exact == sum(act==opt)
                assert vals.false_pass == sum(a>0 and a not in feasible for a,feasible in zip(act,passing))
                assert vals.false_hold == sum(a==0 and bool(feasible) for a,feasible in zip(act,passing))
                assert vals.right_changes == sum((act==opt)&(choice[OWN[m]]!=opt))
                assert vals.wrong_changes == sum((act!=opt)&(choice[OWN[m]]==opt))
                totals += 1
    assert len(details) == 2*3*5*5 and means.uniform_threshold_mean_count.notna().all()
    assert count.query("method=='M8'").changed_vs_comparator.eq(0).all()
    invalid = truth.drop(index=1)
    try:
        score(invalid,issued)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing hatch accepted")
    rec={"fixture_recipes":5,"anchor_pool_preserved":True,"M8_fallback_identical_to_M2":True,
         "endpoint_interior_and_neighbor_comparisons":totals,"tested_width_rules":2,"frozen_before_truth":True,
         "interval_segments_by_rule":{str(v):int(n) for v,n in count.groupby("joint_width").right_um.nunique().items()},
         "missing_hatch_rejected":True,"real_hatch_endpoints_scored":0,"real_K_scores":0,
         "files_sha256":{p.relative_to(STUDY).as_posix():sha(p) for p in [Path(__file__).resolve(),STUDY/"s2/florence_retrospective.py",STUDY/"s5/score_hatch_interval.py"]}}
    (STUDY/"tests/florence_hatch_fixture_receipt.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(rec))


if __name__=="__main__":
    main()
