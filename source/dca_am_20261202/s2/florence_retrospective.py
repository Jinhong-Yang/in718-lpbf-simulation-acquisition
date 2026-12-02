"""Issue the locked Florence multitrack forecasts and evaluate overlap depths after calibration and G−1."""
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
WORK = STUDY.parent
G = WORK / "position_policy_20261129/giorgetti_plate"
OLD = WORK / "q1_followup_20261129/run_20261129/hatch_decisions"
DEST = HERE / "retrospective"
METHODS = ["M0", "M1", "M2", "M8", "ellipse"]
FEATURES = ("track", "incoming_gap_ms", "section")
KEY = ["recipe", "hatch"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_once(path, data):
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(data)
            working = Path(tmp.name)
        try:
            try:
                os.link(working, path)
            except FileExistsError:
                pass
        finally:
            working.unlink(missing_ok=True)
    if path.read_bytes() != data:
        raise ValueError(f"Previously issued artifact disagrees: {path.name}")
    return sha(path)


def table(path, frame):
    buf = io.StringIO()
    frame.to_csv(buf, index=False, float_format="%.17g", lineterminator="\n")
    return save_once(path, buf.getvalue().encode("utf-8"))


def record(path, data):
    return save_once(path, (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def checked_lock():
    deposit = STUDY / "s0/public_deposit.json"
    gate = STUDY / "s1/gate_G1.json"
    method = HERE / "calibration/method_parameter_lock.json"
    if not all(p.is_file() for p in (deposit, gate, method)):
        raise SystemExit("The published protocol, completed G−1 and calibrated S2.4 parameter lock are required before opening a retrospective panel.")
    d, g, m = map(read, (deposit, gate, method))
    reg = read(STUDY / "s0/registration_status.json")["zenodo"]
    assert d["doi"] == m["public_doi"] == reg["reserved_doi"]
    assert d["published_utc"] == m["public_verified_utc"] == reg["public_protocol_timestamp"]
    assert d["protocol_sha256"] == sha(STUDY / "s0/protocol_v1.md")
    assert g["input_sha256"][deposit.name] == m["files_sha256"]["s0/public_deposit.json"] == sha(deposit)
    for name, expected in g["tables"].items():
        assert sha(gate.parent / name) == expected, name
    for name, expected in m["files_sha256"].items():
        assert sha(STUDY / name) == expected, name
    for stamp in (g["completed_utc"], m["locked_utc"]):
        assert datetime.fromisoformat(d["published_utc"]) < datetime.fromisoformat(stamp) <= datetime.now(timezone.utc)
    assert m["multitrack"]["independent_K_campaigns"] == 0 and m["multitrack"]["calibrated_multitrack_radius"] is None
    assert m["external_independent_campaigns"] == 0
    return m, {p.relative_to(STUDY).as_posix(): sha(p) for p in (deposit, gate, method)}


def structure(frame, fit, prefix):
    features = np.column_stack([frame[prefix + "track"], frame[prefix + "incoming_gap_ms"], frame.section_mm])
    centers = [fit["structure_centers"][k] for k in FEATURES]
    slopes = [fit["structure_coefficients"][k] for k in FEATURES]
    return fit["mu_a_um"] + (features - centers) @ slopes


def unanchored(inputs, fit):
    out = inputs.copy()
    out["M0"] = out.common_overlap_um
    out["M1"] = out.M0 + structure(inputs, fit, "feature_")
    out["line_M1"] = out.common_line_um + structure(inputs, fit, "line_feature_")
    return out


def anchored(issued, anchors):
    if anchors.recipe.duplicated().any() or set(anchors.recipe) != set(issued.recipe):
        raise ValueError("Table 6 requires one independently listed line per overlap recipe")
    q = issued.copy()
    q = q.merge(anchors[["recipe","depth","width"]], on="recipe", validate="many_to_one")
    if not np.isfinite(q[["M1","line_M1","depth","width","hatch"]].to_numpy()).all() or (q[["depth","width"]] < 0).any().any():
        raise ValueError("Invalid published anchor dimensions or input fields")
    by_recipe = q.groupby("recipe", sort=True).agg(measured=("depth","first"), baseline=("line_M1","mean"))
    offset = float((by_recipe.measured - by_recipe.baseline).mean())
    q["M2"] = q.M1 + offset
    # With no multitrack K campaign the calibrated radius is unavailable. The operational fallback is the anchor baseline.
    q["M8"] = q.M2
    q["ellipse"] = np.where(q.width > q.hatch, q.depth * np.sqrt(np.maximum(0., 1. - (q.hatch / q.width.clip(lower=1e-12))**2)), 0.)
    q["width_ok"] = (q.width > 0) & (5 * np.maximum(0., q.width - q.hatch) >= q.width)
    assert abs((by_recipe.measured - (by_recipe.baseline + offset)).mean()) < 1e-10
    return q[KEY + METHODS + ["width_ok"]], offset


def issue(m, lineage):
    input_file = HERE / "florence_overlap_inputs.csv"
    replay_file = HERE / "florence_input_replay.json"
    replay = read(replay_file)
    assert replay["table_sha256"] == sha(input_file) and replay["study_program_sha256"] == sha(HERE/"florence_overlap_inputs.py")
    assert replay["real_anchor_measurements_read"] == replay["overlap_outcomes_read"] == 0
    inputs = pd.read_csv(input_file, float_precision="round_trip")
    assert len(inputs) == 75 and not inputs.duplicated(KEY).any() and inputs.recipe.nunique() == 25
    fit = m["multitrack"]["fit_2022"]
    assert fit == read(HERE / "2022_development_fit.json")
    before = unanchored(inputs, fit)
    path = DEST / "florence_before_anchor.csv"
    before_hash = table(path, before[KEY + ["M0","M1","line_M1"]])
    prep = G / "preparation.json"
    old_lock = read(G.parent / "giorgetti_lock.json")
    assert sha(prep) == old_lock["files"]["giorgetti_plate/preparation.json"]
    source = G / "single_track_input.csv"
    assert sha(source) == read(prep)["single_sha"]
    anchors = pd.read_csv(source)
    pred, offset = anchored(before, anchors)
    output = DEST / "florence_issued.csv"
    h = table(output, pred)
    receipt = {"upstream_sha256": lineage, "issuance_program_sha256": sha(Path(__file__)),
               "field_replay_receipt_sha256": sha(replay_file), "before_anchor_sha256": before_hash,
               "table6_sha256": sha(source), "forecasts_sha256": h, "line_anchor_count": len(anchors),
               "equally_weighted_line_offset_um": offset, "hatch_regions": len(pred), "independent_multitrack_K": 0,
               "marginal_solver_calls": {k: 0 for k in METHODS}, "new_overlap_observations_accessed_during_issuance": 0,
               "direct_requirements": "M0/M1 depth uses no Table 6 measurement. M2/M8 use all 25 single-line depths. Ellipse uses all 25 paired depths and widths. Every joint-width rule uses the 25 measured single-line widths. Zero marginal calls reuse an older H200 field bank."}
    record(DEST / "florence_issuance.json", receipt)
    return pred


def original_observations():
    # The old reader independently re-parses both archived table transcripts, checks the PDF and original forecast ordering.
    sys.path.insert(0, str(OLD))
    from decision_experiment import read_table8and9
    if sha(OLD / "decision_experiment.py") != read(OLD / "scoring_receipt.json")["scorer"]:
        raise ValueError("Historical overlap table reader differs from its scored version")
    return read_table8and9().sort_values(KEY).reset_index(drop=True)


def main():
    m, lineage = checked_lock()
    pred = issue(m, lineage)
    receipt = DEST / "florence_issuance.json"
    assert read(receipt)["forecasts_sha256"] == sha(DEST / "florence_issued.csv")
    obs = original_observations()
    q = pred.merge(obs[KEY + ["depth_obs"]], on=KEY, validate="one_to_one")
    assert len(q) == 75 and q.groupby("recipe").size().eq(3).all()
    results = []
    for name in METHODS:
        residual = q.depth_obs - q[name]
        mae = float(residual.abs().mean())
        comparator = {"M0":"M0","M1":"M0","M2":"M1","M8":"M2","ellipse":"M0"}[name]
        results.append({"method": name, "comparator": comparator, "regions": 75, "recipes": 25,
                        "mae_um": mae, "mean_y_minus_prediction_um": float(residual.mean()),
                        "mean_centered_mae_um": float((residual - residual.mean()).abs().mean()),
                        "gain_vs_comparator_um": float((q.depth_obs - q[comparator]).abs().mean()) - mae,
                        "gain_vs_M0_um": float((q.depth_obs - q.M0).abs().mean()) - mae})
    h = table(DEST / "florence_depth_metrics.csv", pd.DataFrame(results))
    record(DEST / "florence_evaluation.json", {"issuance_sha256": sha(receipt), "metrics_sha256": h,
           "original_observation_proof_sha256": sha(G / "measurement/proof.json"),
           "exposed_physical_campaigns": 1, "independent_test_campaigns": 0, "specimen_recipes": 25,
           "observed_overlap_regions": 75, "calibrated_M8_adoptions": 0})
    print("Florence retrospective overlap evaluation verified")


if __name__ == "__main__":
    main()
