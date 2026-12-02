"""Build or run the S3-b grid package with the registered single-track worker."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
FIRST_DAY = "2026-12-08T00:00:00+09:00"
LAWS = (1100, 1105)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_bytes(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as staged:
        staged.write(content)
        tmp = Path(staged.name)
    os.replace(tmp, path)


def package():
    study = HERE.parent
    staged = HERE / "single_field_bank"
    staged.mkdir(exist_ok=True)
    grid = HERE / "generic_single_track_grid.csv"
    locked = read(HERE / "world_design_lock.json")
    if sha(grid.read_bytes()) != locked["grid_sha256"]:
        raise ValueError("Issued single-track grid changed")
    with grid.open(newline="", encoding="utf-8-sig") as fp:
        settings = list(csv.DictReader(fp))
    assert len(settings) == len({s["condition"] for s in settings}) == 36
    col = ["campaign_id", "stratum_id", "condition_id", "power_W", "speed_mm_s", "spot_um", "preheat_C"]
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, col, lineterminator="\n")
    writer.writeheader()
    for s in settings:
        assert s["powder_present"] == "False"
        row = {k: s[k] for k in col[3:]}
        writer.writerow(dict(row, campaign_id="S3b_generic_grid", stratum_id="bare", condition_id=s["condition"]))

    files = {p.name: p.read_bytes() for p in [Path(__file__), study / "s4/locked_field.py",
             study / "s4/single_field.py", study / "s0/prediction_code_lock.json",
             study / "development/h200_solver_runtime.json"]}
    files["generic_solver_inputs.csv"] = buf.getvalue().encode("utf-8")
    locks = read(study / "s0/prediction_code_lock.json")["files"]
    for registered in ("s4/locked_field.py", "s4/single_field.py", "development/h200_solver_runtime.json"):
        assert sha(files[Path(registered).name]) == locks[registered]
    design = {"earliest_start": FIRST_DAY, "conditions": 36, "laws": list(LAWS), "individual_H200_fields": 72,
              "world_grid_sha256": locked["grid_sha256"], "scope": "Generic synthetic grid, no measured inputs, responses or policy decisions.",
              "files": {name: sha(data) for name, data in sorted(files.items())}}
    files["single_field_bank_design.json"] = (json.dumps(design, indent=2) + "\n").encode("utf-8")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo(name, date_time=(2026, 12, 2, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(entry, data)
    for name, data in [("generic_solver_inputs.csv", files["generic_solver_inputs.csv"]),
                       ("single_field_bank_design.json", files["single_field_bank_design.json"]),
                       ("dca_S3b_grid_worker.zip", archive.getvalue())]:
        path = staged / name
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"Previously issued S3-b grid package changed: {name}")
        else:
            atomic_bytes(path, data)
    print("S3-b package verified", sha(archive.getvalue()), "36 conditions, 72 scheduled source evaluations")


def run(solver, out):
    design_path = HERE / "single_field_bank_design.json"
    design = read(design_path)
    assert design["earliest_start"] == FIRST_DAY and design["laws"] == list(LAWS)
    if datetime.now(timezone.utc) < datetime.fromisoformat(FIRST_DAY):
        raise ValueError("S3 field generation opens on 8 December 2026 KST")
    for name, expected in design["files"].items():
        if sha((HERE / name).read_bytes()) != expected:
            raise ValueError("S3-b package integrity mismatch at " + name)
    # Linux flock is needed only on the H200. A duplicate invocation may verify a completed run.
    import fcntl
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".bank.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = HERE / "generic_solver_inputs.csv"
        with source.open(encoding="utf-8", newline="") as fp:
            input_rows = list(csv.DictReader(fp))
        issued = out / "field_manifest.json"
        target = out / "generic_fields.csv"
        receipt = target.with_suffix(".receipt.json")
        start = datetime.now(timezone.utc)
        if not issued.exists():
            with tempfile.TemporaryDirectory(dir=out) as scratch:
                path = Path(scratch) / target.name
                subprocess.run([sys.executable, str(HERE / "locked_field.py"), "--solver-root", str(solver),
                                "--inputs", str(source), "--output", str(path), "--runtime",
                                str(HERE / "h200_solver_runtime.json"), "--model-lock", str(HERE / "prediction_code_lock.json")], check=True)
                path.replace(target)
                path.with_suffix(".receipt.json").replace(receipt)
        proof = read(receipt)
        assert proof["input_condition_rows"] == input_rows
        assert proof["input_sha256"] == sha(source.read_bytes())
        assert proof["field_sha256"] == sha(target.read_bytes())
        for key, filename in [("model_lock_sha256", "prediction_code_lock.json"),
                              ("runtime_sha256", "h200_solver_runtime.json"), ("worker_sha256", "single_field.py")]:
            assert proof[key] == design["files"][filename]
        expected = {(r["condition_id"], law) for r in input_rows for law in LAWS}
        calls = proof["calls"]
        assert len(calls) == len(expected) == design["individual_H200_fields"]
        assert {(c["condition"], c["source"]) for c in calls} == expected
        assert all(c["device"] == "NVIDIA H200 NVL" and c["campaign"] == "S3b_generic_grid" and c["seconds"] > 0 for c in calls)
        with target.open(encoding="utf-8", newline="") as fp:
            field_rows = list(csv.DictReader(fp))
        assert len(field_rows) == 36 and {r["condition_id"] for r in field_rows} == {r["condition_id"] for r in input_rows}
        depths = [float(r[f"sim_{law}"]) for r in field_rows for law in LAWS]
        assert all(math.isfinite(v) and 0 <= v < 649.99 for v in depths)
        ident = {"stage": "S3b_input_thermal_fields", "model_lock_sha256": proof["model_lock_sha256"],
                 "design_sha256": sha(design_path.read_bytes()), "files": {f.name: sha(f.read_bytes()) for f in (target, receipt)},
                 "conditions": len(input_rows), "source_calls": len(calls), "device": calls[0]["device"],
                 "individual_call_wall_seconds_in_receipt": True, "formal_world_scores": 0}
        if issued.exists():
            prior = read(issued)
            assert {k: prior[k] for k in ident} == ident
        else:
            ident.update(start_utc=start.isoformat(), finish_utc=datetime.now(timezone.utc).isoformat())
            atomic_bytes(issued, (json.dumps(ident, indent=2) + "\n").encode("utf-8"))
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as bundle:
            for f in (issued, target, receipt):
                bundle.write(f, f.name)
        atomic_bytes(out / "dca_S3b_generic_fields.zip", packed.getvalue())
        print("S3B_INPUT_FIELDS_COMPLETE", len(calls), sha(packed.getvalue()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("package")
    runner = modes.add_parser("run")
    runner.add_argument("--solver-root", type=Path, required=True)
    runner.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "package":
        package()
    else:
        run(args.solver_root, args.out)
