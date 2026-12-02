"""Freeze hatch choices from archived H200 predictions, then score published specimens."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = ROOT / "position_policy_20261129"
G = STUDY / "giorgetti_plate"
B = STUDY / "baldi_plate"
KEY = ["recipe", "hatch"]
SELECTORS = ("ppo", "greedy", "regression")
HATCH = (90, 100, 110)
SCENARIOS = {"depth45": (45, False), "joint45": (45, True),
             "depth42": (42, False), "depth48": (48, False)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def now():
    return datetime.now(timezone.utc).isoformat()


def check_protocol():
    lock = read(HERE / "protocol_lock.json")
    for key, digest in lock["sha256"].items():
        assert sha(ROOT / key) == digest, key


def primary_inputs():
    freeze = read(G / "cuda_forecasts.json")
    assert freeze["targets_seen"] == 0 and "H200" in freeze["device"]
    for name, digest in freeze["files"].items():
        assert sha(G / name) == digest, name
    condition = "lag==0.75 and mesh=='double' and temp==170 and fraction==0.5 and shift==0"
    fields = pd.read_csv(G / "cuda_forecasts.csv.gz").query(condition)
    uses = pd.read_csv(G / "cuda_decisions.csv.gz").query(condition).query(
        "shape=='thermal_scaled' and view=='center' and rule=='fixed_four_apply'")
    singles = pd.read_csv(G / "single_track_input.csv")
    prep = read(G / "preparation.json")
    assert prep["pdf_sha"] == sha(STUDY / "source_figures/Giorgetti_2023.pdf")
    merged = fields.merge(uses[KEY + ["use_count", "actual_shared_calls"]], on=KEY, validate="one_to_one")
    merged = merged.merge(singles[["recipe", "depth", "width"]], on="recipe", validate="many_to_one")
    assert len(merged) == 75 and set(merged.recipe) == set(range(1, 26))
    assert set(merged.hatch) == set(HATCH) and merged.use_count.isin([0, 1, 2]).all()
    assert merged.actual_shared_calls.eq(4).all() and merged.groupby("recipe").size().eq(3).all()
    for method in SELECTORS:
        assert np.array_equal(merged["n0_" + method], merged.n0_ppo)
    priors = pd.read_csv(G / "cuda_priors.csv.gz").query(condition).query("shape=='static'").set_index(KEY)
    width = merged.width.to_numpy()
    ratios = np.divide(merged.hatch, width, out=np.ones(len(merged)), where=width > 0)
    ellipse = merged.depth * np.sqrt(np.maximum(0, 1 - ratios**2))
    np.testing.assert_allclose(ellipse, priors.loc[pd.MultiIndex.from_frame(merged[KEY]), "center"], atol=2e-5, rtol=0)
    estimates = {"common": merged.n0_ppo, "ellipse": ellipse}
    for method in SELECTORS:
        bank = merged[[f"n{i}_{method}" for i in (0, 1, 2)]].to_numpy()
        estimates[method] = bank[np.arange(len(bank)), merged.use_count.to_numpy(int)]
    pieces = []
    for method, estimate in estimates.items():
        block = merged[KEY].copy()
        block["method"] = method
        block["depth_pred"] = estimate
        block["prior_track_width"] = width
        block["predicted_overlap_width"] = np.maximum(0, width - merged.hatch)
        block["marginal_calls_cohort"] = 4 if method in SELECTORS else 0
        pieces.append(block)
    pred = pd.concat(pieces, ignore_index=True)
    assert np.isfinite(pred[["depth_pred", "prior_track_width", "predicted_overlap_width"]]).all().all()
    return pred


def decisions(pred):
    rows = []
    for scenario, (threshold, joint) in SCENARIOS.items():
        ok = pred.depth_pred.ge(threshold)
        if joint:
            ok &= pred.prior_track_width.gt(0) & (5 * pred.predicted_overlap_width).ge(pred.prior_track_width)
        for (method, recipe), cells in pred.assign(passes=ok).groupby(["method", "recipe"]):
            passing = cells.loc[cells.passes, "hatch"]
            rows.append((scenario, recipe, method, int(passing.max()) if len(passing) else 0))
    return pd.DataFrame(rows, columns=["scenario", "recipe", "method", "selected_um_or_hold0"])


def freeze_choices():
    check_protocol()
    lockpath = HERE / "choices_lock.json"
    if lockpath.exists():
        lock = read(lockpath)
        for name, digest in lock["outputs"].items():
            assert sha(HERE / name) == digest, name
        return
    pred = primary_inputs()
    output = {"input_only_predictions.csv": pred, "input_only_choices.csv": decisions(pred)}
    for name, frame in output.items():
        frame.to_csv(HERE / name, index=False, float_format="%.15g", lineterminator="\n")
    write_json(lockpath, {"utc": now(), "type": "retrospective coupon choices before this scoring join",
        "protocol_lock": sha(HERE / "protocol_lock.json"), "engine": sha(Path(__file__)),
        "original_H200_forecast": sha(G / "cuda_forecasts.json"),
        "single_track_input": sha(G / "single_track_input.csv"),
        "outputs": {name: sha(HERE / name) for name in output}})


def read_table8and9():
    proof = read(G / "measurement/proof.json")
    archive = G / "measurement/extraction.json"
    first = read(G / "measurement/first_open.json")
    assert proof["extraction"] == sha(archive) and proof["outcomes"] == sha(G / "measurement/outcomes.csv")
    assert proof["pdf"] == sha(STUDY / "source_figures/Giorgetti_2023.pdf")
    assert first["forecast_hash"] == sha(G / "cuda_forecasts.json")
    assert datetime.fromisoformat(first["forecast_utc"]) < datetime.fromisoformat(first["utc"])
    transcriptions = []
    for parser in ("pypdf", "pdfium"):
        nums, flags = {}, {}
        for page in read(archive)["readers"][parser]["pages"].values():
            for row in page:
                cols = row["columns"]
                for j, hatch in enumerate(HATCH):
                    key = row["recipe"], hatch
                    if len(cols) == 18:
                        values = (row["power"], row["speed"], float(cols[2*j]), float(cols[6+2*j]), float(cols[12+2*j]))
                        assert nums.setdefault(key, values) == values
                    if len(cols) == 6 and {v.upper() for v in cols} <= {"OK", "NO", "NR"}:
                        values = cols[j].upper(), cols[3+j].upper()
                        assert flags.setdefault(key, values) == values
        assert set(nums) == set(flags) and len(nums) == 75
        transcriptions.append(pd.DataFrame([(*k, *nums[k], *flags[k]) for k in sorted(nums)],
            columns=KEY + ["power_W", "speed_mm_s", "overlap_width", "depth_obs", "multi_track_width", "depth_flag", "width_flag"]))
    pd.testing.assert_frame_equal(*transcriptions)
    cells = transcriptions[0]
    saved = pd.read_csv(G / "measurement/outcomes.csv").sort_values(KEY)
    np.testing.assert_array_equal(cells[KEY].values, saved[KEY].values)
    np.testing.assert_allclose(cells.depth_obs, saved.observed, rtol=0, atol=1e-9)
    cells["width_ok"] = cells.multi_track_width.gt(0) & (5 * cells.overlap_width).ge(cells.multi_track_width)
    cells["table9_ok"] = cells.depth_flag.eq("OK") & cells.width_flag.eq("OK")
    return cells


def score_primary(pred, choices, measured):
    details, candidate_rows = [], []
    for scenario, (threshold, joint) in SCENARIOS.items():
        block = pred.merge(measured, on=KEY, validate="many_to_one")
        block["pred_pass"] = block.depth_pred.ge(threshold)
        block["measured_pass"] = block.depth_obs.ge(threshold)
        if joint:
            block["pred_pass"] &= block.prior_track_width.gt(0) & (5*block.predicted_overlap_width).ge(block.prior_track_width)
            block["measured_pass"] &= block.width_ok
        block["scenario"] = scenario
        candidate_rows.append(block)
        frozen = choices[choices.scenario.eq(scenario)].set_index(["method", "recipe"])
        for (method, recipe), rows in block.groupby(["method", "recipe"]):
            selected = int(frozen.at[(method, recipe), "selected_um_or_hold0"])
            feasible = set(rows.loc[rows.measured_pass, "hatch"])
            optimum = max(feasible, default=0)
            assert selected == max(rows.loc[rows.pred_pass, "hatch"], default=0)
            details.append(dict(scenario=scenario, recipe=recipe, power_W=int(rows.power_W.iloc[0]),
                speed_mm_s=int(rows.speed_mm_s.iloc[0]), method=method, selected=selected, optimal=optimum,
                measured_passing=" ".join(map(str, sorted(feasible))), exact=selected==optimum,
                false_pass=selected>0 and selected not in feasible, false_hold=selected==0 and bool(feasible),
                over=selected>optimum, under=selected<optimum, selected_any=selected>0))
    cases = pd.DataFrame(details)
    case_index = ["scenario", "recipe"]
    for control in ["common", "greedy", "regression"]:
        rhs = cases.loc[cases.method.eq(control), case_index+["selected","exact"]].rename(
            columns={"selected":"action_"+control,"exact":"exact_"+control})
        cases = cases.merge(rhs, on=case_index, validate="many_to_one")
        cases["changed_vs_"+control] = cases.selected.ne(cases["action_"+control])
        cases["rescued_vs_"+control] = cases.exact & ~cases["exact_"+control]
        cases["lost_vs_"+control] = ~cases.exact & cases["exact_"+control]
    allcells = pd.concat(candidate_rows, ignore_index=True)
    keys = ["scenario","method"]
    counts = ["exact","false_pass","false_hold","over","under","selected_any"]
    counts += [col for col in cases if col.startswith(("changed_vs_", "rescued_vs_", "lost_vs_"))]
    summary = cases.groupby(keys)[counts].sum().astype(int)
    summary["coupons"] = cases.groupby(keys).size()
    summary["measured_feasible_coupons"] = cases.assign(feasible=cases.optimal.gt(0)).groupby(keys).feasible.sum()
    summary["candidate_false_pass"] = allcells.assign(v=allcells.pred_pass & ~allcells.measured_pass).groupby(keys).v.sum()
    summary["candidate_false_hold"] = allcells.assign(v=~allcells.pred_pass & allcells.measured_pass).groupby(keys).v.sum()
    summary["candidates"] = allcells.groupby(keys).size()
    return cases, allcells, summary.reset_index()


def baldi():
    packet = read(B / "verification.json")
    for name in ["primary_coupons.csv","primary_scores.csv"]:
        assert packet["results"][name] == sha(B / name)
    data = pd.read_csv(B / "primary_coupons.csv").query("rule in ('common','ellipse','always2')").copy()
    spend = pd.read_csv(B / "primary_scores.csv").query("subset=='all' and rule in ('common','ellipse','always2')")
    data = data.merge(spend[["truth","thickness","rule","method","unique_calls"]], on=["truth","thickness","rule","method"], validate="many_to_one")
    assert (data.unique_calls == np.where(data.method.isin(SELECTORS),4,0)).all()
    data["threshold"] = 1.5 * data.thickness
    data["ref_pass"] = data.truth_um.ge(data.threshold)
    data["pred_pass"] = data.prediction_um.ge(data.threshold)
    data["exact"] = data.pred_pass.eq(data.ref_pass)
    data["false_pass"] = data.pred_pass & ~data.ref_pass
    data["false_hold"] = ~data.pred_pass & data.ref_pass
    data["mean_abs_error"] = abs(data.prediction_um-data.truth_um)
    groups = ["thickness","truth","method","unique_calls"]
    summary = data.groupby(groups).agg(coupons=("specimen","size"), observed_pass=("ref_pass","sum"),
        selected=("pred_pass","sum"), exact=("exact","sum"), false_pass=("false_pass","sum"),
        false_hold=("false_hold","sum"), mae=("mean_abs_error","mean")).reset_index()
    assert data.specimen.nunique() == 17 and not data.duplicated(groups+["specimen"]).any()
    assert set(zip(summary.thickness,summary.truth,summary.coupons)) == {(40,"figure",9),(60,"figure",8),(60,"table",8)}
    return data, summary


def score():
    check_protocol()
    lock = read(HERE / "choices_lock.json")
    assert lock["protocol_lock"] == sha(HERE / "protocol_lock.json")
    if lock["engine"] != sha(Path(__file__)):
        correction = read(HERE / "reader_correction.json")
        decision_code = Path(__file__).read_bytes().split(b"def read_table8and9():", 1)[0]
        assert correction["locked_engine"] == lock["engine"] and correction["locked_choices"] == lock["outputs"]
        assert correction["unchanged_choice_source"] == hashlib.sha256(decision_code).hexdigest()
    for name, digest in lock["outputs"].items():
        assert sha(HERE / name) == digest
    pred = pd.read_csv(HERE / "input_only_predictions.csv")
    choices = pd.read_csv(HERE / "input_only_choices.csv")
    measured = read_table8and9()
    cases, candidates, summary = score_primary(pred, choices, measured)
    transfer, transfer_summary = baldi()
    tables = {"coupon_decisions.csv": cases, "candidate_grades.csv": candidates,
              "decision_summary.csv": summary, "baldi_specimens.csv": transfer, "baldi_summary.csv": transfer_summary}
    for name, frame in tables.items():
        frame.to_csv(HERE / name, index=False, lineterminator="\n")
    numeric = measured.depth_obs.ge(45) & measured.width_ok
    write_json(HERE / "scoring_receipt.json", {"utc":now(),"choices_lock":sha(HERE / "choices_lock.json"),"scorer":sha(Path(__file__)),
        "original_H200":read(G / "cuda_forecasts.json")["device"],"new_heat_solves":0,"device_for_decision_scoring":"local CPU",
        "Giorgetti_measured_cells":len(measured),"Giorgetti_coupons":int(measured.recipe.nunique()),
        "both_numeric_pass":int(numeric.sum()),"both_table9_pass":int(measured.table9_ok.sum()),
        "table8_table9_disagreements":measured.loc[numeric.ne(measured.table9_ok),KEY].to_dict("records"),
        "AI_Hub_setting": {"past":8,"same_day":1},"outputs":{name:sha(HERE / name) for name in tables}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["freeze","score"])
    args = parser.parse_args()
    freeze_choices() if args.stage=="freeze" else score()
