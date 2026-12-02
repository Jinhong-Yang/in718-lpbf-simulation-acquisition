"""Issue S3 multitrack zero-call predictions and the single-track generator's reference baseline."""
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
HISTORICAL = WORK / "q1_followup_20261129/run_20261129/independent24"
BASE = WORK / "h200_completion_20261127"
sys.path.insert(0, str(HISTORICAL))
sys.path.insert(0, str(STUDY / "development"))
from prepare_development import HIST, kernel, load_field
from certificate_model import baseline, eta, fit_baseline


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    geometry = HERE / "geometry.csv"
    single = HERE / "generic_single_track_grid.csv"
    devlock = HISTORICAL / "development_lock.json"
    previous = read(devlock)
    if sha(geometry) != read(HERE / "geometry_lock.json")["sha256"] or sha(single) != read(HERE / "world_design_lock.json")["grid_sha256"]:
        raise ValueError("S3 design changed")
    if sha(HISTORICAL / "prepare_development.py") != previous["code"]:
        raise ValueError("Archived predictor code changed")
    archive = BASE / "world_design.json"
    spec = read(archive)
    known = spec["candidate"] + spec["train_target"]
    assert len(known) == 13 and len(spec["candidate"]) == 9
    audited = {}
    depth = []
    for case, length, lag in known:
        values = []
        for history in HIST:
            for law in (113, 129):
                path = BASE / "thermal/fields" / case / "ultra" / history / f"model_{law}.npz"
                values.append(load_field(path, law, history, audited))
        depth.append(np.concatenate(values))
    assert len(audited) == 52 and all(previous["development_fields"][p] == h for p,h in audited.items())
    train_mean = np.stack(depth).mean(axis=1).astype(float)
    locations = np.log(np.asarray([a[1:] for a in known], dtype=float))
    origin = locations[:9].min(0)
    span = np.ptp(locations[:9], axis=0)
    xy = (locations - origin) / span
    trend_matrix = np.column_stack([np.ones(13), xy])
    coefficients = np.linalg.lstsq(trend_matrix, train_mean, rcond=None)[0]
    residual = np.linalg.solve(kernel(xy, xy) + .015 * np.eye(13), train_mean - trend_matrix @ coefficients)

    def predict(points):
        xs = (np.log(points) - origin) / span
        return (np.column_stack([np.ones(len(xs)), xs]) @ coefficients + kernel(xs, xy) @ residual).astype(np.float32)

    historic_geometry = HISTORICAL / "panel.csv"
    historical_zero = HISTORICAL / "zero_call.npz"
    assert sha(historical_zero) == read(HISTORICAL / "zero_call_lock.json")["artifact"]
    check = pd.read_csv(historic_geometry)
    replay = predict(check[["length_mm","lag_ms"]].to_numpy())
    with np.load(historical_zero, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["program"], check.program)
        np.testing.assert_array_equal(z["depth_um"], replay)
        np.testing.assert_allclose(z["fractions"], spec["section_fraction"], rtol=0, atol=1.e-12)
    grid = pd.read_csv(geometry)
    assert grid.groupby("block").size().eq(4).all() and len(grid) == 48
    pred = predict(grid[["length_mm", "lag_ms"]].to_numpy()).reshape(48,3,45)
    if not np.isfinite(pred).all() or pred.min() <= 0:
        raise ValueError("Invalid common forecast")

    # These physical F parameters define the synthetic generator reference only.
    # Method fitting for a simulated world uses that world's own F campaigns.
    f_path = STUDY / "development/fit_only.csv"
    locked_files = read(STUDY / "s0/prediction_code_lock.json")["files"]
    assert sha(f_path) == locked_files["development/fit_only.csv"]
    assert sha(STUDY / "development/certificate_model.py") == locked_files["development/certificate_model.py"]
    data = pd.read_csv(f_path)
    f_x = data[["power_w","speed_mm_s","spot_um","temperature_c"]].to_numpy()
    w = (1 / (data.campaign.nunique() * data.groupby("campaign").condition.transform("size"))).to_numpy()
    fitted = fit_baseline(f_x, data.depth_um.to_numpy(), w)
    single_grid = pd.read_csv(single)
    x_single = single_grid[["power_W","speed_mm_s","spot_um","preheat_C"]].to_numpy()
    single_a, single_ap = baseline(x_single, fitted)
    assert len(single_grid) == 36

    fields = {"program": grid.program.to_numpy(dtype=str), "block": grid.block.to_numpy(),
              "length_mm": grid.length_mm.to_numpy(), "lag_ms": grid.lag_ms.to_numpy(),
              "fraction": np.asarray(spec["section_fraction"]), "track": np.arange(1,46),
              "multitrack_common_um": pred, "single_condition": single_grid.condition.to_numpy(dtype=str),
              "single_generator_raw_um": single_a, "single_generator_aprime_um": single_ap,
              "single_eta": eta(x_single)}
    target = HERE / "zero_call_inputs.npz"
    receipt = HERE / "zero_call_inputs_lock.json"
    source_files = [Path(__file__), geometry, single, f_path, archive, historic_geometry, historical_zero,
                    devlock, HISTORICAL / "zero_call_lock.json", HISTORICAL / "prepare_development.py",
                    STUDY / "development/certificate_model.py", STUDY / "s0/prediction_code_lock.json"]
    metadata = {"source_sha256": {p.relative_to(WORK).as_posix(): sha(p) for p in source_files},
                "archival_thermal_inputs": audited, "replayed_old_programs": 24,
                "old_coordinates_bit_identical": int(replay.size), "new_programs": len(grid),
                "new_multitrack_coordinates": int(pred.size), "thermal_calls_on_new_programs": 0,
                "single_input_conditions": len(single_grid), "fitted_units": int(data.campaign.nunique()),
                "formal_S3_worlds_scored": 0, "real_K_scores": 0,
                "role": "M0 predictions for the new multitrack designs and the single-track generator reference. This file contains no held thermal field or synthetic test response."}
    if receipt.exists():
        old = read(receipt)
        if any(old.get(k) != v for k,v in metadata.items()) or old["array_sha256"] != sha(target):
            raise ValueError("Existing baseline lock does not match the current inputs")
        with np.load(target, allow_pickle=False) as z:
            for name, v in fields.items():
                np.testing.assert_array_equal(z[name], v)
    else:
        tmp = target.with_suffix(".part")
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, **fields)
        tmp.replace(target)
        metadata.update(utc=datetime.now(timezone.utc).isoformat(), array_sha256=sha(target))
        with receipt.open("x", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
            handle.write("\n")
    print("Old coordinates reproduced:", replay.size, "Issued S3 multitrack:", pred.size,
          "single-track:", len(single_grid), "new field calls: 0")


if __name__ == "__main__":
    main()
