"""Freeze calibrated method parameters before any retrospective S2.4 outcome panel is opened."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY / "s4"))
from campaign_pipeline import normalize, radii, require_deposit, training


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def calibrated_views(scores):
    views = {}
    for label, excluded in [("all_eligible_single_track", set()), ("exclude_AMMT", set()),
                            ("Florence_family_evaluation", {"Florence"})]:
        qs, counts = radii(scores, excluded)
        views[label] = {"calibration_campaigns": counts,
                        "q": {m: q if counts[m] else None for m, q in qs.items()}}
    return views


def main():
    public_file = STUDY / "s0/public_deposit.json"
    if not public_file.exists():
        raise SystemExit("A verified public deposit is required before the S2.4 method lock")
    public = require_deposit(public_file)
    status = read(STUDY / "s0/registration_status.json")
    if (public.get("doi") != status["zenodo"]["reserved_doi"]
            or public.get("published_utc") != status["zenodo"]["public_protocol_timestamp"]):
        raise ValueError("The publication proof and registration record disagree")
    public_time = datetime.fromisoformat(public["published_utc"])
    if public_time.tzinfo is None or public_time > datetime.now(timezone.utc):
        raise ValueError("Invalid public protocol time")
    cal = HERE / "calibration"
    raw = cal / "registered_K_scores.json"
    summary = cal / "calibration_sensitivity.json"
    inputs = cal / "calibration_inputs_lock.json"
    campaigns = cal / "manifest.json"
    scores = read(raw)
    if scores["public_deposit"] != sha(public_file) or scores["manifest"] != sha(campaigns):
        raise ValueError("K calibration lineage differs from the published protocol")
    sensitivity = read(summary)
    if sensitivity["registered_scores_sha256"] != sha(raw) or read(campaigns)["input_lock"] != sha(inputs):
        raise ValueError("K calibration hashes disagree")
    initial = STUDY / "s0/prediction_code_lock.json"
    initial_lock = read(initial)
    for name, expected in initial_lock["files"].items():
        if sha(STUDY / name) != expected:
            raise ValueError(f"Registered predictive component changed: {name}")
    state, slopes, price = training()
    slopes = normalize(slopes)
    if scores["kappa"] != slopes:
        raise ValueError("Fit-only reliability differs from the version used to calibrate")
    views = calibrated_views(scores)
    checks = {"all_eligible_single_track": "all_input_eligible", "exclude_AMMT": "exclude_AMMT",
              "Florence_family_evaluation": "exclude_Florence_family"}
    for label, evidence in checks.items():
        original = sensitivity["views"][evidence]
        if (views[label]["q"] != original["q"] or views[label]["calibration_campaigns"] != original["n"]):
            raise ValueError("Campaign exclusion or calibration radius differs from registered calculation")
    files = [Path(__file__), public_file, initial, raw, summary, inputs, campaigns,
             HERE / "operator_selection.json", HERE / "2022_development_fit.json",
             HERE / "2022_development_bias.csv", HERE / "2022_development_slopes.csv",
             HERE / "k_fields/masked/eligibility.json", STUDY / "s1/fit_feasibility_receipt.json"]
    receipt = {"public_doi": public["doi"], "public_verified_utc": public["published_utc"],
               "files_sha256": {f.relative_to(STUDY).as_posix(): sha(f) for f in files},
               "precalibration_model_lock_sha256": sha(initial),
               "single_track": {"fit_parameters": normalize(state), "kappa": slopes,
                                "acquisition_reference_price_um_per_call": price, "calibration": views},
               "multitrack": {"active_operator": read(HERE / "operator_selection.json")["selected"],
                              "fit_2022": read(HERE / "2022_development_fit.json"),
                              "independent_K_campaigns": 0, "calibrated_multitrack_radius": None},
               "external_independent_campaigns": 0,
               "scope": "Freeze of F-trained method and K radius before S2.4. The already exposed physical panels are retrospective. This step does not open a retrospective outcome table."}
    out = cal / "method_parameter_lock.json"
    if out.exists():
        prior = read(out)
        if {k: prior[k] for k in receipt} != receipt:
            raise ValueError("Previously locked calibration parameters differ")
    else:
        receipt["locked_utc"] = datetime.now(timezone.utc).isoformat()
        data = (json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        # Link publishes the complete file once, including on Windows. A concurrent winner is verified.
        import os
        import tempfile
        with tempfile.NamedTemporaryFile(dir=cal, delete=False) as temporary:
            temporary.write(data)
            path = Path(temporary.name)
        try:
            try:
                os.link(path, out)
            except FileExistsError:
                prior = read(out)
                if {k: v for k, v in prior.items() if k != "locked_utc"} != {k: v for k, v in receipt.items() if k != "locked_utc"}:
                    raise ValueError("Concurrent S2.4 lock disagrees")
        finally:
            path.unlink(missing_ok=True)
    print("S2.4 method lock", sha(out))


if __name__ == "__main__":
    main()
