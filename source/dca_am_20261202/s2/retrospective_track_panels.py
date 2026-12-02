"""After calibration and G−1, rescore the exposed 2025 plates and eight FLaMI coordinates with 2022 fit fixed."""
import numpy as np
import pandas as pd

from florence_retrospective import (DEST, STUDY, WORK, checked_lock, read, record, sha, structure, table)

ARCHIVE = STUDY / "s1/exposed_predictions.csv.gz"
ID = ["panel","run","method","unit","coord"]
X = ["panel","run","method","unit","coord","stratum","lag_ms","a","p"]


def coordinates(rows, spec, lengths, flami_x):
    q = rows.copy()
    if set(q.panel) - {"flami","nist2025_0"} or q.duplicated(ID).any():
        raise ValueError("Unexpected panel or duplicate forecast coordinate")
    nist = q.panel.eq("nist2025_0")
    n = q.loc[nist]
    track = n.coord.str.rsplit("_",n=1).str[-1].astype(int).to_numpy()
    section = n.stratum.str[1:].astype(int).to_numpy() - 1
    lag = n.lag_ms.to_numpy(dtype=float)
    assert set(section) <= {0,1,2} and set(lag) <= {.75,5.} and ((track>=1)&(track<=45)).all()
    case = 2*(section<2).astype(int) + (lag==5.).astype(int)
    length = np.array([c[1] for c in spec["gminus1_programs"]])
    q.loc[nist,"feature_track"] = track
    q.loc[nist,"feature_incoming_gap_ms"] = np.where(track==1, 0., lag)
    q.loc[nist,"section_mm"] = length[case]*np.asarray(spec["section_fractions"])[section]
    f = q.loc[~nist]
    idx = f.coord.str[1:].astype(int).to_numpy()-1
    trans = f.stratum.eq("transverse").to_numpy()
    along = f.stratum.eq("longitudinal").to_numpy()
    assert np.all(trans ^ along) and np.all(idx >= 0) and np.all(idx[trans]<5) and np.all(idx[along]<3)
    assert np.array_equal(trans,f.coord.str.startswith("T").to_numpy())
    at = np.full(len(f),lengths["laser_on_mm"]/2)
    at[along] = np.asarray(flami_x)[idx[along]]
    tr = np.where(trans,idx+1,int(lengths["track"]))
    q.loc[~nist,"feature_track"] = tr
    q.loc[~nist,"feature_incoming_gap_ms"] = np.where(tr==1,0.,lengths["lag_ms"])
    q.loc[~nist,"section_mm"] = at
    if not np.isfinite(q[["feature_track","feature_incoming_gap_ms","section_mm"]].to_numpy()).all():
        raise ValueError("Undefined 2022 structural covariates")
    return q


def metrics(g, w):
    w = np.asarray(w,dtype=float)
    np.testing.assert_allclose(w.sum(),1.)
    y = g.y.to_numpy()
    rows = []
    for variant, base in (("archived_common",g.a.to_numpy()),("2022_adjusted",g.aprime_um.to_numpy())):
        d = g.delta_um.to_numpy()
        pred = base + d
        residual = y-pred
        offset = float(w@residual)
        common_mae = float(w@abs(y-base))
        mae = float(w@abs(residual))
        rows.append({"baseline":variant,"coordinates":len(g),"units":g.unit.nunique(),
                     "mean_y_minus_prediction_um":offset,"mean_centered_mae_um":float(w@abs(residual-offset)),
                     "baseline_mae_um":common_mae,"mae_um":mae,"gain_vs_own_baseline_um":common_mae-mae,
                     "gain_vs_archived_common_um":float(w@abs(y-g.a.to_numpy()))-mae,
                     "mean_absolute_shift_um":float(w@abs(d))})
    return rows


def summarise(joined):
    results = []
    for (panel,run,method),g in joined.groupby(["panel","run","method"], sort=True):
        attrs = {"panel":panel,"run":run,"method":method,"independent_new_physical_campaigns":0}
        nist = panel=="nist2025_0"
        if nist:
            assert g.unit.nunique()==6 and len(g)==810 and g.groupby("unit").size().eq(135).all()
            sizes=g.groupby("unit").unit.transform("size").to_numpy()
            schemes=[("equal_plate",g,1/(6*sizes))]
            for unit,sub in g.groupby("unit"):
                schemes.append(("plate_"+str(unit),sub,np.full(len(sub),1./len(sub))))
        else:
            assert g.stratum.value_counts().to_dict()=={"transverse":5,"longitudinal":3} and g.unit.nunique()==1
            sizes=g.groupby("stratum").stratum.transform("size").to_numpy()
            schemes=[("equal_coordinate",g,np.full(8,1./8)),("equal_section",g,1/(2*sizes))]
            for section,sub in g.groupby("stratum"):
                schemes.append((section,sub,np.full(len(sub),1./len(sub))))
        for name, sub, weights in schemes:
            for row in metrics(sub,weights):
                results.append(dict(**attrs,weighting=name,**row))
    return pd.DataFrame(results)


def main():
    m, lineage = checked_lock()
    s1 = read(STUDY/"s1/diagnostics_receipt.json")
    assert sha(ARCHIVE) == s1["outputs"][ARCHIVE.name]
    bank = STUDY/"development/multitrack_bank/bank_design.json"
    spec = read(bank)
    g1 = read(STUDY/"s1/gate_G1.json")
    assert g1["input_sha256"][bank.name] == sha(bank)
    old = WORK/"position_policy_20261129"
    protocol = old/"lengthwise_protocol.json"
    loc_file = old/"lengthwise/fields/proxy_31_saturate_hue_midpoint.npz"
    assert sha(loc_file) == s1["inputs"][loc_file.relative_to(WORK).as_posix()]
    with np.load(loc_file,allow_pickle=False) as block:
        flami_x = block["positions_mm"].copy()
    assert flami_x.shape==(3,)
    forecast = pd.read_csv(ARCHIVE,usecols=X,float_precision="round_trip",dtype={"unit":str,"coord":str})
    forecast = forecast[forecast.panel.isin(["nist2025_0","flami"])].reset_index(drop=True)
    x = coordinates(forecast,spec,read(protocol),flami_x)
    x["aprime_um"] = x.a + structure(x,m["multitrack"]["fit_2022"],"feature_")
    x["delta_um"] = x.p - x.a
    forecast_file = DEST/"2025_flami_issued.csv"
    h = table(forecast_file,x[ID+["stratum","a","aprime_um","delta_um"]])
    receipt = DEST/"2025_flami_issuance.json"
    record(receipt,{"upstream_sha256":lineage,"inputs_sha256":{p.relative_to(WORK).as_posix():sha(p) for p in [ARCHIVE,bank,protocol,loc_file]},
                    "issuance_program_sha256":sha(Path(__file__)),"forecast_sha256":h,"outcome_column_accessed_during_issuance":False,
                    "independent_multitrack_calibration_campaigns":0,"FLaMI_operator":"Existing window-limited native-minus-proxy transfer. Report two aggregation schemes. No certified adoption or physical endpoint decision."})
    obs = pd.read_csv(ARCHIVE,usecols=["panel","unit","coord","y"],float_precision="round_trip",dtype={"unit":str,"coord":str})
    obs = obs[obs.panel.isin(["nist2025_0","flami"])].drop_duplicates()
    k = ["panel","unit","coord"]
    if obs.duplicated(k).any() or len(obs)!=818:
        raise ValueError("Inconsistent repeated observed depths or incomplete historical campaign")
    joined = x.merge(obs,on=k,validate="many_to_one")
    assert len(joined)==len(x)
    out = summarise(joined)
    metrics_file = DEST/"2025_flami_depth_metrics.csv"
    h = table(metrics_file,out)
    record(DEST/"2025_flami_evaluation.json",{"issuance_sha256":sha(receipt),"metrics_sha256":h,
           "2025_exposed_campaigns":1,"2025_plates":6,"2025_lags":2,"FLaMI_exposed_pads":1,
           "FLaMI_coordinates":8,"input_only_2022_adjustment":True,"formal_external_campaigns":0,
           "already_verified_2025_radius_table_sha256":g1["tables"]["gate_G1_bounds.csv"],
           "FLaMI_declared_weightings":["equal_coordinate","equal_section"],"physical_multitrack_certificates":0})
    print("2025 and FLaMI retrospective scores verified")


if __name__ == "__main__":
    main()
