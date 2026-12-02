"""Verify the v1 Temmler issued and H200 fit lineage, then call the archived score."""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import sys
import zipfile

ORIGINAL = "844152ae42f6f03a1b05083890e05805e94607354a83aa809676ea50f5a573c2"

# Pairs are (H200 K calibration, published issuance), in exact binary64.
DIAGNOSTICS = (
    ("campaign_slopes", 1, "0x1.b701587cf23d5p-2", "0x1.b701587cf23eap-2"),
    ("khat", None, "-0x1.953ba35de1e20p-4", "-0x1.953ba35de1eb1p-4"),
    ("se", None, "0x1.e71c92f642214p-3", "0x1.e71c92f642238p-3"),
)


def compare_fits(primary, issued):
    comparison = copy.deepcopy(primary)
    differences = {}
    for name, index, expected_primary, expected_issued in DIAGNOSTICS:
        left, right = primary["M9"][name], issued["M9"][name]
        if index is not None:
            left, right = left[index], right[index]
        if left == right:
            continue
        if (left.hex(), right.hex()) != (expected_primary, expected_issued):
            raise ValueError(f"Unrecognized M9 diagnostic difference in {name}")
        differences[name] = abs(left - right)
        if index is None:
            comparison["M9"][name] = right
        else:
            comparison["M9"][name][index] = right
    if comparison != issued:
        raise ValueError("Another fitted value, including a score input, differs")
    return differences


def main(study):
    folder = study / "s2/temmler_stress"
    sys.path.insert(0,str(folder))
    import evaluate_sensitivity as frozen

    assert frozen.STUDY == study and frozen.sha(Path(frozen.__file__)) == ORIGINAL

    def verified_calibration():
        deposit = study / "s0/public_deposit.json"
        public = frozen.cp.require_deposit(deposit)
        registered = frozen.read(study / "s0/registration_status.json")["zenodo"]
        when = datetime.fromisoformat(public["published_utc"])
        assert public["doi"] == registered["reserved_doi"]
        assert when.tzinfo and when <= datetime.now(timezone.utc)
        assert public["published_utc"] == registered["public_protocol_timestamp"]
        archive = study / "s0" / frozen.SUPPLEMENT
        assert public["public_files_sha256"][archive.name] == frozen.sha(archive)
        with zipfile.ZipFile(archive) as z:
            for p in (Path(frozen.__file__), frozen.LOCK, frozen.INPUTS):
                assert z.read(p.relative_to(study).as_posix()) == p.read_bytes()
        k = study / "s2/calibration/registered_K_scores.json"
        method = study / "s2/calibration/method_parameter_lock.json"
        lock = frozen.read(method)
        assert lock["public_doi"] == public["doi"] and lock["public_verified_utc"] == public["published_utc"]
        for name, value in lock["files_sha256"].items():
            assert frozen.sha(study / name) == value, name
        assert lock["files_sha256"][k.relative_to(study).as_posix()] == frozen.sha(k)
        primary, spec = frozen.read(k), frozen.read(frozen.LOCK)
        assert set(primary["scores"]) == {"Florence"} and primary["public_deposit"] == frozen.sha(deposit)
        assert frozen.sha(frozen.INPUTS) == spec["forecast_sha256"]
        for name, value in spec["study_files"].items():
            assert frozen.sha(study / name) == value, name
        differences = compare_fits(primary["kappa"], spec["F_only_slopes"])
        proof = {"deposit":frozen.sha(deposit), "method_lock":frozen.sha(method), "primary_K":frozen.sha(k),
                 "issued":frozen.sha(frozen.LOCK)}
        frozen.record(frozen.OUT / "numeric_reconciliation.json", {
            "lineage":proof, "adapter_sha256":frozen.sha(Path(__file__)), "source_sha256":ORIGINAL,
            "M9_diagnostic_absolute_differences":differences, "all_score_input_klo_exact":True,
            "issued_forecast_sha256":spec["forecast_sha256"], "measurement_rows_read_at_check":0})
        return primary, proof

    frozen.verified_calibration = verified_calibration
    frozen.score_after_deposit()


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--study", type=Path, required=True)
    main(args.parse_args().study.resolve(strict=True))
