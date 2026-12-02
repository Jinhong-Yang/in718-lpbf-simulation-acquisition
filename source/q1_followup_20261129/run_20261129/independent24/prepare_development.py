"""Freeze zero-call forecasts and a development-only policy input bank."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
BASE = ROOT/"h200_completion_20261127"
BENEFIT = ROOT/"benefit_gate_20261128"
POS = ROOT/"position_policy_20261129"
HIST = ("saturate_hue", "alternate_hue")
STATES = [()] + [(i,) for i in range(9)] + list(combinations(range(9), 2))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def freeze(path, obj):
    with Path(path).open("x", encoding="utf-8") as out:
        json.dump(obj, out, indent=2, allow_nan=False)
        out.write("\n")


def utc():
    return datetime.now(timezone.utc).isoformat()


def kernel(a, b):
    diff = (a[:, None]-b) / np.array([.55, .6])
    return np.exp(-.5*np.square(diff).sum(-1))


def interpolation(target, sites, idx):
    if not len(idx):
        return np.zeros((len(target),0))
    x = sites[list(idx)]
    return np.linalg.solve(kernel(x,x)+np.eye(len(x))*.012, kernel(x,target)).T


def load_field(path, model, h, audited):
    record = read(path.with_suffix(".json"))
    assert record["output_sha256"] == sha(path) and "H200" in record["gpu"]
    assert record["max_energy_closure_J"] < 1e-9 and record["retention_balance_J"] < 1e-9
    assert record["max_absorbed_fraction"] <= 1.00000001
    with np.load(path, allow_pickle=False) as f:
        names = f["world"].tolist()
        order = [names.index(f"m{model}_k{k}_a{a}_{h}") for k in (900,945,1000) for a in range(3)]
        data = f["depth_um"].reshape(135,9)[:,order].T.copy()
    audited[str(path.relative_to(ROOT).as_posix())] = record["output_sha256"]
    assert np.isfinite(data).all() and (data>=0).all() and (data<650).all()
    return data


def run():
    lock = D/"development_lock.json"
    if lock.exists():
        for key, hexsum in read(lock)["artifacts"].items():
            assert sha(D/key)==hexsum, key
        return
    assert sha(D/"panel.csv") == read(D/"panel_lock.json")["panel_sha256"]
    spec = read(BASE/"world_design.json")
    plan = read(BENEFIT/"design.json")
    chosen = read(POS/"results/selection.json")["chosen"]
    assert chosen["ppo"] == "ppo_12007" and chosen["regression"] == "regression_12007"
    with (D/"panel.csv").open(encoding="utf-8",newline="") as src:
        held = list(csv.DictReader(src))
    units = [[p["program"],float(p["length_mm"]),float(p["lag_ms"])] for p in held]
    ref = spec["candidate"] + spec["train_target"]
    all_rows = ref + plan["development"] + plan["calibration"] + units
    coord = np.log(np.asarray([row[1:] for row in all_rows]))
    xy = (coord-coord[:9].min(0))/np.ptp(coord[:9],axis=0)
    xd, xc, xn = xy[13:55], xy[55:71], xy[71:]
    assert [len(xd),len(xc),len(xn)] == [42,16,24]
    audited = {}
    def original(case, mesh, model, history):
        path = BASE/"thermal/fields"/case/mesh/history/f"model_{model}.npz"
        return load_field(path,model,history,audited)
    high = np.stack([np.concatenate([original(n,"ultra",m,h) for h in HIST for m in (113,129)])
                     for n,*_ in ref])
    train_mean = high.mean(axis=1).astype(float)
    design = np.c_[np.ones(len(xy)),xy]
    coef = np.linalg.lstsq(design[:13],train_mean,rcond=None)[0]
    trend = design@coef
    p0 = (trend + kernel(xy,xy[:13]) @ np.linalg.solve(
          kernel(xy[:13],xy[:13]) + .015*np.eye(13),train_mean-trend[:13])).astype(np.float32)
    zero_path = D/"zero_call.npz"
    with zero_path.open("xb") as file:
        np.savez_compressed(file,program=np.array([u[0] for u in units]),xy=xn,depth_um=p0[71:],
                            fractions=spec["section_fraction"],tracks=np.arange(1,46))
    freeze(D/"zero_call_lock.json",dict(utc=utc(),artifact=sha(zero_path),panel=sha(D/"panel_lock.json"),
           purchase_count=0,new_target_outcomes_accessed=0,developer_prior_training_geometries=13))
    def cohort(group,models):
        # nuisance world x optical history x location x coordinate. Both histories share each world.
        query = np.stack([np.concatenate([np.stack([original(n,"refined",m,h) for n,*_ in ref[:9]],axis=1)
                                          for m in models],axis=0) for h in HIST],axis=1)
        data = []
        for law in ("dynamic","fixed"):
            histories = []
            for h in HIST:
                worlds = []
                for model in models:
                    vals = [load_field(BENEFIT/"fields"/group/f"{n}_{model}_{h}_{law}.npz",
                                       model,h,audited) for n,*_ in plan[group]]
                    worlds.append(np.stack(vals,1))
                histories.append(np.concatenate(worlds))
            data.append(np.stack(histories,1))
        return query, np.stack(data,axis=2)
    train_q, train_y = cohort("development",[113,129])
    cal_q, cal_y = cohort("calibration",[213])
    def raw_signals(q):
        s = q.reshape(*q.shape[:-1],3,45)
        return np.concatenate((s[...,:5].mean(-1),s[...,10:].mean(-1)),axis=-1)
    z = raw_signals(train_q)
    center = z.reshape(-1,9,6).mean(0)
    scale = np.maximum(z.reshape(-1,9,6).std(0),1)
    sh = .5*(train_q.astype(float)-p0[:9]).reshape(*train_q.shape[:-1],3,45).mean(-1)
    loss = []
    for idx in STATES:
        delta = np.einsum("ca,whas->whcs",interpolation(xd,xy[:9],idx),sh[:,:,list(idx)])
        pred = np.clip(p0[13:55].reshape(42,3,45) + delta[...,None],0,650).reshape(18,2,42,135)
        loss.append(np.abs(pred[:,:,None]-train_y).mean(-1).transpose(0,1,3,2))
    loss = np.stack(loss,axis=3).astype(np.float32)
    archive = D/"development.npz"
    target = p0[13:55]
    cal_target = p0[55:71]
    # No test source, hidden world ID, or unpurchased test response is serialized.
    with archive.open("xb") as stream:
        np.savez_compressed(stream,sites=xy[:9],train_xy=xd,cal_xy=xc,new_xy=xn,site_prior=p0[:9],
             train_q=train_q,cal_q=cal_q,train_discrepancy=train_y-target,cal_discrepancy=cal_y-cal_target,
             train_loss=loss,center=center,scale=scale,site_geometry=np.asarray([r[1:] for r in ref[:9]]),
             site_seconds=np.array([[read((BASE/"thermal/fields"/n/"refined"/h/"model_113.json"))["seconds"]
                    for n,*_ in ref[:9]] for h in HIST]),
             train_z=np.clip((z-center)/scale,-8,8),new_prior=p0[71:],train_prior=target,cal_prior=cal_target)
    inputs = {k:sha(p) for k,p in [("prior_spec",BASE/"policy_spec.json"),("protocol",POS/"protocol.json"),
              ("selection",POS/"results/selection.json"),("AI-Hub",POS/"domestic/domestic.json")]}
    np.testing.assert_array_equal([read(POS/"domestic/domestic.json")[k] for k in ("past","same_day")],[8,1])
    for k in ("ppo","regression"):
        model = POS/"results"/(chosen[k]+".pt")
        inputs[k] = sha(model)
        assert inputs[k] == read(model.with_suffix(".json"))["weights"]
    freeze(lock,dict(utc=utc(),panel=sha(D/"panel_lock.json"),code=sha(__file__),inputs=inputs,
                   development_fields=audited,common_prior_geometries=13,
                   training_geometries=42,calibration_geometries=16,test_target_files_read=0,
                   artifacts={p.name:sha(p) for p in [archive,zero_path,D/"zero_call_lock.json"]}))
    print("Frozen",archive.stat().st_size,sha(archive),sha(zero_path),utc())


if __name__ == "__main__":
    run()
