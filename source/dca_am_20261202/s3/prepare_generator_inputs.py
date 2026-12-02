"""Prepare S3 discrepancy generators from the registered F data and the 2022 development plates."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
WORK = STUDY.parent
sys.path.insert(0, str(STUDY / "development"))
from certificate_model import baseline, fit_baseline, structure


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def prepare():
    zero_path = HERE / "zero_call_inputs.npz"
    zero_lock = HERE / "zero_call_inputs_lock.json"
    assert sha(zero_path) == read(zero_lock)["array_sha256"]
    fit_path = STUDY / "s2/2022_development_fit.json"
    coord_path = STUDY / "s2/2022_development_coordinates.csv"
    bias_path = STUDY / "s2/2022_development_bias.csv"
    fit = read(fit_path)
    panel = pd.read_csv(coord_path)
    plate_geometry = WORK / "benefit_gate_20261128/native_pad_protocol.json"
    spec = read(plate_geometry)
    assert sha(plate_geometry) == fit["source_sha256"][plate_geometry.relative_to(WORK).as_posix()]
    assert len(panel) == 182 and not panel.duplicated(["plate", "section", "track"]).any()
    weights = panel.equal_plate_weight.to_numpy()
    eps = panel.residual_from_aprime_um.to_numpy()
    offset_scale = float(weights @ abs(eps - weights @ eps))
    prior = pd.read_csv(bias_path).query("plate=='combined' and method=='aprime_um'").iloc[0]
    np.testing.assert_allclose(offset_scale, prior.mean_centered_mae_um, atol=1e-10, rtol=0)
    assert abs(weights @ eps) < 1e-9
    names = ["track", "incoming_gap_ms", "section"]
    center = np.array([fit["structure_centers"][k] for k in names])
    slopes = np.array([fit["structure_coefficients"][k] for k in names])
    np.testing.assert_allclose((panel[names].to_numpy() - center) @ slopes, panel.structure_um, atol=1e-9, rtol=0)
    bank = {}
    with np.load(zero_path, allow_pickle=False) as z:
        frac = z["fraction"]
        track = z["track"]
        section = z["length_mm"][:, None, None] * frac[None, :, None]
        lag = np.where(track[None, :] == 1, 0., z["lag_ms"][:, None])
        struct = ((track - center[0]) * slopes[0] + (lag[:, None, :] - center[1]) * slopes[1]
                  + (section - center[2]) * slopes[2])
        bank["multitrack_structure_um"] = struct
        bank["multitrack_reference_um"] = z["multitrack_common_um"].astype(float) + fit["mu_a_um"] + struct
        bank["multitrack_program"] = z["program"]
        bank["multitrack_block"] = z["block"]
        bank["single_reference_um"] = z["single_generator_aprime_um"]
        bank["single_ids"] = z["single_condition"]
        bank["single_primary"] = z["single_eta"] < 30.
    plates = sorted(panel.plate.unique())
    lengths = {label: length for label, length, _ in spec["cases"]}
    projections = []
    for plate in plates:
        obs = panel[panel.plate == plate].pivot(index="section", columns="track", values="residual_from_aprime_um")
        assert obs.notna().all().all() and obs.columns.tolist() == list(range(1, obs.shape[1] + 1))
        # Fraction of the native scan length; nearest observed cross-section outside measured support.
        source_x = obs.index.to_numpy(float) / lengths[spec["plates"][plate]["primary_case"]]
        projected = np.stack([np.interp(frac, source_x, obs.iloc[:, i]) for i in range(obs.shape[1])], axis=1)
        projections.append(projected)
        bank["native_fraction_" + plate] = source_x
    residual_center = float(np.mean([p.mean() for p in projections]))
    for plate, values in zip(plates, projections):
        bank["residual_" + plate] = values - residual_center
    assert abs(np.mean([bank["residual_" + p].mean() for p in plates])) < 1e-12

    f_path = STUDY / "development/fit_only.csv"
    model = STUDY / "development/certificate_model.py"
    grid_path = HERE / "generic_single_track_grid.csv"
    design = HERE / "world_design_lock.json"
    model_lock = STUDY / "s0/prediction_code_lock.json"
    for f in (f_path, model):
        assert read(model_lock)["files"][f.relative_to(STUDY).as_posix()] == sha(f)
    assert sha(grid_path) == read(design)["grid_sha256"]
    f = pd.read_csv(f_path)
    x = f[["power_w", "speed_mm_s", "spot_um", "temperature_c"]].to_numpy()
    observed = f.depth_um.to_numpy()
    w = (1 / (f.campaign.nunique() * f.groupby("campaign").condition.transform("size"))).to_numpy()
    params = fit_baseline(x, observed, w)
    _, ap = baseline(x, params)
    resid = observed - ap
    f_features = structure(x)[:, :2]
    f_center = w @ f_features
    design_x = f_features - f_center
    coeff, _, rank, _ = np.linalg.lstsq(design_x * np.sqrt(w[:, None]), (resid - w @ resid) * np.sqrt(w), rcond=None)
    assert rank == 2
    single_eps = resid - w @ resid - design_x @ coeff
    grid = pd.read_csv(grid_path)
    grid_x = grid[["power_W", "speed_mm_s", "spot_um", "preheat_C"]].to_numpy()
    np.testing.assert_allclose(baseline(grid_x, params)[1], bank["single_reference_um"], atol=1.e-9, rtol=0)
    assert grid.condition.tolist() == bank["single_ids"].tolist()
    bank.update(single_x=grid_x, single_structure_um=(structure(grid_x)[:, :2] - f_center) @ coeff,
                single_F_campaign=f.campaign.to_numpy(dtype=str), single_F_residual_um=single_eps)
    single_offset = float((w @ abs(resid - w @ resid)) / (w @ ap))
    info = {"multi_mean_offset_um": fit["mu_a_um"], "multi_offset_unit_um": offset_scale,
            "multi_projected_residual_center_um": residual_center,
            "multi_circular_track_block_lengths": {p: int(np.ceil(np.cbrt(v.shape[1]))) for p, v in zip(plates, projections)},
            "single_fractional_offset_unit": single_offset,
            "single_empirical_F_absolute_residual_um": float(w @ abs(single_eps)),
            "single_log_feature_center": f_center.tolist(), "single_linear_coefficients_um": coeff.tolist(),
            "single_primary_conditions": int(bank["single_primary"].sum()),
            "single_conditions": len(grid_x), "multitrack_programs": len(bank["multitrack_program"]),
            "frozen_world_seed": read(design)["seed"], "single_F_campaigns": sorted(f.campaign.unique().tolist()),
            "multitrack_projection": "Native sections were mapped by scan-length fraction with constant extension. The equal-plate projected mean was subtracted once. Within each role, one plate is sampled uniformly, then contiguous circular track blocks are drawn separately for the four programs and jointly across the three sections.",
            "multi_reference": "The generator uses the 2022-corrected baseline a'=a+mu+structure. The printed S3-a formula then adds a mean discrepancy mu and a phi-scaled structure about this reference. Synthetic estimators must fit on their own F campaigns.",
            "single_reference": "The real F fit defines only the generator. All seven synthetic campaigns use the same 36-site deterministic process grid. Simulators at those sites can be reused from synthetic F; record an explicit zero-additional-call lookup comparator. A fresh physical validation cannot be inferred from this fixture.",
            "inputs_sha256": {p.relative_to(WORK).as_posix(): sha(p) for p in
                              [Path(__file__), zero_path, zero_lock, fit_path, coord_path, bias_path,
                               plate_geometry, f_path, model, model_lock, grid_path, design]},
            "public_K_scores": 0, "registered_synthetic_responses_generated": 0}
    out = HERE / "generator_inputs.npz"
    lock = HERE / "generator_inputs_lock.json"
    if lock.exists():
        prev = read(lock)
        assert {k: prev[k] for k in info} == info and prev["arrays_sha256"] == sha(out)
        with np.load(out, allow_pickle=False) as z:
            assert set(bank) == set(z.files)
            for key in bank:
                np.testing.assert_array_equal(z[key], bank[key])
    else:
        part = out.with_suffix(".part")
        with part.open("wb") as h:
            np.savez_compressed(h, **bank)
        part.replace(out)
        info["arrays_sha256"] = sha(out)
        info["utc"] = datetime.now(timezone.utc).isoformat()
        temp = lock.with_suffix(".part")
        temp.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(lock)
    print("Generator inputs frozen", info["single_primary_conditions"], "in-domain single sites;",
          round(offset_scale, 6), "um multitrack offset unit;", round(single_offset, 6), "single fractional unit")


if __name__ == "__main__":
    prepare()
