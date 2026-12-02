"""Load pre-issued actions, matched wall clocks and one-pass auxiliary fields for S3-a."""
from datetime import datetime
from pathlib import Path
import hashlib
import io
import json
import sys
import zipfile

import numpy as np
import pandas as pd

from world_generator import HERE, STUDY, LAWS, read, sha
sys.path.insert(0,str(HERE/"multitrack_acquisition"))
from decision_prior import Prior

CAND=HERE/"candidate_fields"
CONTROLS=STUDY/"s6/synthetic_controls"
READOUT=HERE/"multitrack_readouts"


def static_inputs():
    setup=read(HERE/"zero_call_inputs_lock.json")
    p=HERE/"zero_call_inputs.npz"
    assert sha(p)==setup["array_sha256"]
    with np.load(p,allow_pickle=False) as z:
        common=z["multitrack_common_um"].reshape(12,4,3,45).astype(float)
        coord=common.shape
        track=np.broadcast_to(z["track"],coord)
        lag=np.broadcast_to(np.where(z["track"]==1,0.,z["lag_ms"].reshape(12,4,1,1)),coord)
        station=np.broadcast_to(z["length_mm"].reshape(12,4,1,1)*z["fraction"].reshape(1,1,3,1),coord)
        features=np.stack([track,lag,station],-1).astype(float)
        programs=z["program"]
    verification=read(CAND/"source_update_verification.json")
    p=CAND/"all_design_source_updates.npz"
    assert sha(p)==verification["output_sha256"][p.name]
    with np.load(p,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["program"],programs)
        actions=z["delta_um"]
        acquired=z["candidate_station_residuals"]
        state_sites=z["sites"]
    assert actions.shape==(2,12,46,4,3)
    m=read(CONTROLS/"results/control_manifest.json")
    for n,h in m["files"].items():
        assert sha(CONTROLS/"results"/n)==h
    with np.load(CONTROLS/"results/issued_controls.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(z["program"][4:],programs)
        np.testing.assert_array_equal(z["common_um"][4:],common.reshape(48,135))
        np.testing.assert_array_equal(z["state_sites"],state_sites)
        always=z["always_apply_um"][1:].reshape(12,46,540)
        gated=z["historical_gate_um"][1:].reshape(12,46,540)
    paths=pd.read_csv(CONTROLS/"results/matched_site_paths.csv").query("block > 0")
    states=[tuple(int(i) for i in pair if i>=0) for pair in state_sites]
    assert all(tuple(sorted(json.loads(r.ordered_sites)))==states[r.state] for r in paths.itertuples())
    designer=read(CONTROLS/"control_design.json")
    with zipfile.ZipFile(CONTROLS/"dca_synthetic_control_worker.zip") as archive:
        raw=archive.read("control_inputs.npz")
        assert hashlib.sha256(raw).hexdigest()==designer["files"]["control_inputs.npz"]
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
            gp={k:z[k] for k in ("sites","xy","ymean","ycross","yvar","qcov","qmean")}
    return dict(common=common,features=features,actions=actions,acquired=acquired,always=always,gated=gated,
                paths=paths,states=states,programs=programs,gp=gp,prior=Prior())


def read_extra(folder,stage="s3a"):
    """All timings refer to real separate candidate purchases, direct reads, or six-lane theta batches."""
    design_path=READOUT/"readout_design.json"
    d=read(design_path)
    manifest=read(folder/"readout_manifest.json")
    s=manifest["stamp"]
    assert s["stage"]==stage and s["design"]==sha(design_path) and s["worker"]==sha(READOUT/"h200_readouts.py")
    assert s["thermal_runtime"]==d["runtime_sha256"] and "H200" in manifest["device"]
    target=d["s3_programs"] if stage=="s3a" else [d["old_candidates"][0]]
    buy=d["old_candidates"] if stage=="s3a" else [d["old_candidates"][0]]
    assert manifest["standalone_or_batched_invocations"] == (726 if stage=="s3a" else 20)
    direct=np.empty((len(target),2,3,45))
    theta=np.empty((len(target),3,2,3,2,3,45))
    lines=np.empty((len(target),3,2,3,5,3))
    direct_t=np.zeros(len(target))
    theta_t=np.zeros(len(target))
    clocks=np.empty((3,len(buy),2))
    names=set()
    def field(program,h,kind,wi,laws,rates):
        p=folder/f"{program[0]}_{h}_{kind}_w{wi}.npz"
        r=p.with_suffix(".json")
        names.update((p.name,r.name))
        assert sha(p)==manifest["files"][p.name] and sha(r)==manifest["files"][r.name]
        info=read(r)
        assert info["stamp"]==s and info["program"]==program and info["history"]==h
        assert info["kind"]==kind and info["wind_index"]==wi and info["device"]==manifest["device"]
        assert info["output_sha256"]==manifest["files"][p.name] and info["elapsed_s"]>0
        if stage=="s3a":
            assert datetime.fromisoformat(info["start_utc"])>=datetime.fromisoformat(d["s3_field_start"])
        with np.load(p,allow_pickle=False) as z:
            values=z["depth_um"]
            n=1 if kind=="line" else 45
            assert info["passes"]==n and values.shape==(3,n,len(laws)*len(rates))
            np.testing.assert_array_equal(z["source"],np.repeat(laws,len(rates)))
            np.testing.assert_allclose(z["attenuation"],np.tile(rates,len(laws)),rtol=0,atol=0)
            np.testing.assert_allclose(z["section_mm"],np.array(d["section_fractions"])*program[1],rtol=0,atol=1e-12)
            assert np.isfinite(values).all() and values.min()>0
            return values.reshape(3,n,len(laws),len(rates)), info["elapsed_s"]
    for i,p in enumerate(target):
        for hi,h in enumerate(d["histories"]):
            v,t=field(p,h,"direct",1,[1100],d["attenuation"][1:2])
            direct[i,hi]=v[:,:,0,0]; direct_t[i]+=t
            for wi in range(3):
                v,t=field(p,h,"theta",wi,[1100,1105],d["attenuation"])
                theta[i,wi,hi]=v.transpose(3,2,0,1);theta_t[i]+=t
                v,_=field(p,h,"line",wi,list(LAWS),d["attenuation"])
                lines[i,wi,hi]=v[:,0].transpose(2,1,0)
    for i,p in enumerate(buy):
        for hi,h in enumerate(d["histories"]):
            for j,(kind,law) in enumerate([("buy1100",1100),("buy1105",1105),("legacy229",229)]):
                _,clocks[j,i,hi]=field(p,h,kind,1,[law],d["attenuation"][1:2])
    assert names==set(manifest["files"])
    return dict(direct=direct.mean(axis=1),direct_by_history=direct,theta=theta,line=lines,
                direct_seconds=direct_t,theta_seconds=theta_t,site_seconds=clocks.sum(axis=2),
                programs=[p[0] for p in target],manifest_sha256=sha(folder/"readout_manifest.json"))


def single_line_response(row,k,phys,inputs,spec,parent):
    # Four separate single sweeps, with three sections each. The four first tracks in a
    # completed pad are never released. Only the synthetic campaign offset and residual
    # template origin are shared with the pad; the residual indices use a separate stream.
    mask=inputs["multitrack_block"]==int(row.geometry_block)
    ref=inputs["multitrack_reference_um"][mask,:,0]
    struct=inputs["multitrack_structure_um"][mask,:,0]
    if phys.shape!=ref.shape or ref.shape!=(4,3):
        raise ValueError("Expected four independent single-line readouts at three sections")
    pool=inputs["residual_"+parent.empirical_source]
    rng=np.random.default_rng(np.random.SeedSequence([int(row.seed),2026120208]))
    eps=pool[:,rng.integers(pool.shape[1],size=4)].T
    fixed=ref+k*(phys-ref)+spec["multi_mean_offset_um"]+row.phi*struct+eps
    matched=fixed+parent.beta
    return matched, fixed+2*parent.beta if row.role=="test" else matched.copy()
