"""Execute the fixed field worker after verifying the registered H200 runtime and masked solver input."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import subprocess
import sys

def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    for name in ["solver-root","inputs","output","runtime","model-lock"]:
        parser.add_argument("--"+name,required=True,type=Path)
    args=parser.parse_args()
    root=args.solver_root.resolve(strict=True)
    lock=json.loads(args.model_lock.read_text());receipt=json.loads(args.runtime.read_text())
    worker=Path(__file__).with_name("single_field.py")
    if sha(args.runtime)!=lock["files"]["development/h200_solver_runtime.json"] or sha(worker)!=receipt["new_field_worker"]:
        raise ValueError("Runtime or field worker changed")
    if sha(Path(__file__))!=lock["files"]["s4/locked_field.py"]:raise ValueError("Launcher changed")
    for name,expected in {**receipt["actual_modules"],**receipt["runtime_assets"]}.items():
        p=(root/name).resolve(strict=True)
        if not p.is_relative_to(root) or sha(p)!=expected:raise ValueError(f"Runtime mismatch in {name}")
    subprocess.run([sys.executable,str(worker),"--solver-root",str(root),"--inputs",str(args.inputs),"--output",str(args.output)],check=True)
    report=args.output.with_suffix(".receipt.json")
    r=json.loads(report.read_text());r["runtime_sha256"]=sha(args.runtime);r["model_lock_sha256"]=sha(args.model_lock)
    with args.inputs.open(encoding="utf-8-sig",newline="") as fp:r["input_condition_rows"]=list(csv.DictReader(fp))
    report.write_text(json.dumps(r,indent=2)+"\n")
if __name__=="__main__":
    main()
