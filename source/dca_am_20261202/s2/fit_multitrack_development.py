"""Descriptive 2022 calibration of the frozen multitrack common forecast; one physical campaign."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
WORK = STUDY.parent
LEGACY = WORK / "benefit_gate_20261128"
Q = WORK / "q1_followup_20261129/run_20261129/independent24/operator_qualification"
KEYS = ["plate","section","track"]
FEATURES = ["track","incoming_gap_ms","section"]


def signature(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def l1_slope(delta, residual, weights):
    use = abs(delta)>1.e-10
    if not use.any():
        return None, 0
    ratios = residual[use]/delta[use]
    mass = weights[use]*abs(delta[use])
    order = np.argsort(ratios,kind="stable")
    index = order[np.searchsorted(np.cumsum(mass[order]),.5*mass.sum())]
    return float(ratios[index]), int(use.sum())


def main():
    old = LEGACY / "native_pad"
    old_protocol = LEGACY / "native_pad_protocol.json"
    old_lock = old/"forecast_lock.json"
    geometry = read(old_protocol)
    lock = read(old_lock)
    committed = old/"frozen.npz"
    assert signature(committed) == lock["frozen"] and lock["physical_measurements_read"] == 0
    observations = Q/"observations.json"
    assert signature(observations) == read(HERE/"operator_selection.json")["observations"]
    obs = pd.DataFrame(read(observations)["tracks"]).sort_values(KEYS)
    assert len(obs)==186 and not obs.duplicated(KEYS).any()
    timing = WORK / "paired_direction_budget_20261126/command_passes.csv"
    assert signature(timing)==geometry["public_commands_sha256"]
    commands = pd.read_csv(timing).sort_values(["axis","track"])
    # The first scan sees the substrate before a preceding track; all later gaps are actual off-times.
    commands["incoming_gap_ms"] = commands.groupby("axis").off_before_next_ms.shift()
    commands.loc[commands.track.eq(1),"incoming_gap_ms"] = 0.
    frames=[]
    with np.load(committed,allow_pickle=False) as z:
        for plate in ("BP2","BP3"):
            geom = geometry["plates"][plate]
            name = geom["primary_case"]
            ci = z["case"].tolist().index(name)
            _,length,lag = next(case for case in geometry["cases"] if case[0]==name)
            src_station = z["station_fraction"]*length
            prefix = geom["n_traces"]
            part = obs[obs.plate.eq(plate) & obs.track.le(prefix)].copy()
            for method in ("common","ppo","nonrl"):
                values = z["common" if method=="common" else method+"_pred"][:,ci,:].reshape(2,3,45)
                vals = [np.mean([np.interp(row.section,src_station,v[:,row.track-1]) for v in values])
                        for row in part.itertuples(index=False)]
                part[method+"_um"] = vals
            part["h200_history_calls_per_selector"] = 2*int(z["budget"][ci])
            part["section_clamped"] = ~part.section.between(src_station.min(),src_station.max())
            cmd=commands.loc[commands.axis.eq(geom["axis"]),["track","incoming_gap_ms"]]
            frames.append(part.merge(cmd,on="track",how="left",validate="many_to_one"))
    coords=pd.concat(frames,ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    assert len(coords)==182 and not coords[FEATURES].isna().any().any()
    original = LEGACY/"evaluation/native_2022_tracks.csv.gz"
    prior=pd.read_csv(original).query("law=='midpoint' and transfer=='raw' and case in ('BP2_log','BP3_log')")
    check = prior.pivot(index=KEYS,columns="role",values="pred").loc[coords.set_index(KEYS).index]
    for method in ("common","ppo","nonrl"):
        np.testing.assert_allclose(coords[method+"_um"],check[method],atol=.0001,rtol=0)
    # Baseline and structure are fitted on this entire development campaign. Each plate receives half the weight.
    w = (1./(coords.plate.nunique()*coords.groupby("plate").track.transform("size"))).to_numpy()
    y = coords.observed_um.to_numpy()
    a = coords.common_um.to_numpy()
    x = coords[FEATURES].to_numpy(dtype=float)
    center = w @ x
    mu = float(w @ (y-a))
    centered=x-center
    beta,_,rank,_=np.linalg.lstsq(centered*np.sqrt(w[:,None]), (y-a-mu)*np.sqrt(w),rcond=None)
    assert rank==3
    coords["equal_plate_weight"]=w
    coords["a_plus_offset_um"]=a+mu
    coords["structure_um"]=centered @ beta
    coords["aprime_um"]=a+mu+coords.structure_um
    coords["residual_from_common_um"]=y-a
    coords["residual_from_aprime_um"]=y-coords.aprime_um
    assert abs(w @ coords.residual_from_aprime_um)<1.e-9
    for method in ("ppo","nonrl"):
        coords["delta_"+method+"_um"]=coords[method+"_um"]-a
    # Direct full-field difference is an additional comparator; it is not the frozen paid update.
    o1_path=HERE/"recorded_track_predictions.csv"
    physics=pd.read_csv(o1_path).query("operator=='O1'")[KEYS+["prediction_um"]]
    assert len(physics)==186 and not physics.duplicated(KEYS).any()
    coords=coords.merge(physics,on=KEYS,how="left",validate="one_to_one").sort_values(KEYS).reset_index(drop=True)
    coords["delta_direct_um"]=coords.prediction_um-coords.aprime_um
    metrics=[]; slopes=[]
    for plate,part in [("combined",coords),*list(coords.groupby("plate"))]:
        wt = part.equal_plate_weight.to_numpy().copy()
        wt/=wt.sum()
        for method in ("common_um","a_plus_offset_um","aprime_um"):
            r=(part.observed_um-part[method]).to_numpy()
            bias=float(wt@r)
            metrics.append(dict(plate=plate,method=method,coordinates=len(part),bias_um=bias,
                               mae_um=wt@abs(r),mean_centered_mae_um=wt@abs(r-bias)))
        for method in ("ppo","nonrl","direct"):
            delta=part["delta_"+method+"_um"].to_numpy()
            residual=part.residual_from_aprime_um.to_numpy()
            slope,nonzero=l1_slope(delta,residual,wt)
            slopes.append(dict(plate=plate,method=method,coordinates=len(part),nonzero_delta=nonzero,
                matched_history_calls=int(part.h200_history_calls_per_selector.max()) if method!="direct" else None,
                khat_descriptive=slope,mean_signed_delta_um=wt@delta,mean_abs_delta_um=wt@abs(delta),
                gain_if_full_shift_um=wt@(abs(residual)-abs(residual-delta)),
                mae_after_fitted_slope_um=wt@abs(residual-(slope or 0)*delta)))
    coords.to_csv(HERE/"2022_development_coordinates.csv",index=False)
    pd.DataFrame(metrics).to_csv(HERE/"2022_development_bias.csv",index=False)
    pd.DataFrame(slopes).to_csv(HERE/"2022_development_slopes.csv",index=False)
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),independent_physical_campaigns=1,
        plates=2,observed_coordinates=186,common_forecast_supported_coordinates=182,
        missing_forecast="The frozen three-station, 45-track forecast has no tracks 46 or 47 for BP2 at two sections.",
        structure_definition="Weighted least squares on centred chronological track index, preceding laser-off interval in ms (0 before first track), and section position in mm, intercept fixed at mu_a, equal plate and within-plate weights.",
        structure_centers=dict(zip(FEATURES,center)),structure_coefficients=dict(zip(FEATURES,beta)),mu_a_um=mu,
        retrospective_locked_selector_scope="Previously frozen 2022 transfer paths, two history calls per plate and selector; direct O1 uses an explicit equal average over the archived full nuisance grid and is reported separately.",
        independent_K=0,calibrated_envelope=False,source_sha256={str(p.relative_to(WORK).as_posix()):signature(p)
            for p in [Path(__file__).resolve(),old_protocol,old_lock,committed,observations,timing,original,o1_path]})
    (HERE/"2022_development_fit.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(pd.DataFrame(metrics).query("plate=='combined'").to_string(index=False))
    print(pd.DataFrame(slopes).query("plate=='combined'").to_string(index=False))


if __name__=="__main__":
    main()
