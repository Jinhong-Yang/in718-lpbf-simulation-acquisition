"""H200 single-track field with an enthalpy initial condition; no measured outcomes are accepted."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

def simulate(root,power,speed,diameter,temperature,law):
    sys.path.insert(0,str(Path(root)/"q1_followup_20261129/run_20261129/independent24"))
    from field_reader import heat,torch,union
    from continuum_fields import parameters
    if "H200" not in torch.cuda.get_device_name():raise RuntimeError("Expected an H200")
    if law not in (1100,1105) or min(power,speed,diameter)<=0:raise ValueError("Invalid solver input")
    start=time.perf_counter()
    liquid=float(heat.thermal.htemp(heat.thermal.material.LIQUIDUS))
    base=float(heat.thermal.htemp(temperature))
    if base>=liquid:raise ValueError("Invalid substrate initial enthalpy")
    scale=960./speed
    trace=heat.j.ex.straight(speed,power,heat.j.GRIDS["ultra"][2])
    wave=heat.law.partition.initial.optics.multiplier(trace,"single")
    drive=np.concatenate([s.power for s in trace])[:,None]*(67./diameter)**2
    with torch.inference_mode(),parameters():
        pars=[dict(heat.law.spec(law),kappa=.9)]
        src=heat.law.build(trace,drive*scale,wave,pars,"ultra",diameter,speed,np.ones_like(drive),[.9])
        # Linear deposited enthalpy field plus initial enthalpy. The union kernel uses a fixed liquidus.
        readout=dict(src,q=src["q"]*(liquid/(liquid-base))/scale)
        field,audit=union(trace,[4.9,6.],readout,"ultra",9.375,81,diameter)
        torch.cuda.synchronize()
    if not np.isfinite(field).all() or np.any(field<0) or float(np.max(field))>=649.99:
        raise ArithmeticError("Invalid liquidus root")
    return float(field[:,0,0].mean()),{"seconds":time.perf_counter()-start,"device":torch.cuda.get_device_name(),
        "operator":"all-time substrate liquidus; arithmetic mean of two interior stations",
        "initial_temperature_C":temperature,"powder_model":"homogeneous substrate-equivalent half-space; no independent granular front",
        "readout":audit}

if __name__=="__main__":
    import argparse,csv
    parser=argparse.ArgumentParser()
    parser.add_argument("--solver-root",type=Path,required=True)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    required=["campaign_id","stratum_id","condition_id","power_W","speed_mm_s","spot_um","preheat_C"]
    with args.inputs.open(encoding="utf-8-sig",newline="") as fp:
        rows=list(csv.DictReader(fp))
    if not rows or set(rows[0])!=set(required):raise ValueError("Provide only the prepared solver input columns")
    table=[];records=[]
    for r in rows:
        result={k:r[k] for k in required[:3]}
        for law in (1100,1105):
            value,audit=simulate(args.solver_root,*[float(r[k]) for k in required[3:]],law)
            result["sim_"+str(law)]=value
            records.append(dict(campaign=r["campaign_id"],condition=r["condition_id"],source=law,**audit))
        table.append(result)
    with args.output.open("x",newline="",encoding="utf-8") as fp:
        writer=csv.DictWriter(fp,list(table[0]));writer.writeheader();writer.writerows(table)
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    args.output.with_suffix(".receipt.json").write_text(json.dumps({"input_sha256":digest(args.inputs),
       "field_sha256":digest(args.output),"worker_sha256":digest(Path(__file__)),"calls":records},indent=2)+"\n")
