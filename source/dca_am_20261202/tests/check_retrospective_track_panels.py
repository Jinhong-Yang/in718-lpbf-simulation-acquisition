"""Check chronological features, repeated-plate weights and the unequal FLaMI section sizes on fabricated errors."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

STUDY=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STUDY/"s2"))
from florence_retrospective import read, sha
from retrospective_track_panels import coordinates, summarise


def main():
    labels=[]
    for plate in range(6):
        lag=(.75,5.)[plate//3]
        for sec in (1,2,3):
            for tr in range(1,46):
                labels.append(("nist2025_0","fixture","selector",str(plate),f"P{sec}_{tr}",f"P{sec}",lag,
                               100.,101.,100.+(1 if plate<3 else -1)))
    for index in range(8):
        transverse=index<5
        labels.append(("flami","fixture","selector","pad",("T"+str(index+1)) if transverse else ("L"+str(index-4)),
                       "transverse" if transverse else "longitudinal",np.nan,100.,102. if transverse else 103.,
                       102. if transverse else 97.))
    q=pd.DataFrame(labels,columns=["panel","run","method","unit","coord","stratum","lag_ms","a","p","y"])
    spec=read(STUDY/"development/multitrack_bank/bank_design.json")
    lengths={"laser_on_mm":4.84,"track":5,"lag_ms":.75}
    xp=np.array([.4,2.5,2.8])
    x=coordinates(q,spec,lengths,xp)
    n=x[x.panel.eq("nist2025_0")]
    assert n.feature_track.min()==1 and n.feature_track.max()==45
    np.testing.assert_array_equal(n.feature_incoming_gap_ms,np.where(n.feature_track==1,0,n.lag_ms))
    for sec,length in enumerate([4.84,4.84,.84],1):
        assert np.allclose(n.loc[n.stratum.eq(f"P{sec}"),"section_mm"],length*spec["section_fractions"][sec-1])
    f=x[x.panel.eq("flami")]
    np.testing.assert_array_equal(f[f.stratum.eq("transverse")].feature_track,np.arange(1,6))
    assert f[f.stratum.eq("transverse")].section_mm.eq(2.42).all()
    np.testing.assert_array_equal(f[f.stratum.eq("longitudinal")].section_mm,xp)
    assert f[f.stratum.eq("longitudinal")].feature_track.eq(5).all()
    x["delta_um"]=x.p-x.a
    x["aprime_um"]=x.a+1
    out=summarise(x)
    measures=out[out.baseline.eq("archived_common")].set_index(["panel","weighting"]).gain_vs_own_baseline_um
    for weighting,value in [("equal_coordinate",.125),("equal_section",-.5),("transverse",2.),("longitudinal",-3.)]:
        assert np.isclose(measures.loc[("flami",weighting)],value)
    assert np.isclose(measures.loc[("nist2025_0","equal_plate")],0.)
    assert len(out)==22 and out.independent_new_physical_campaigns.eq(0).all()
    receipt={"synthetic_2025_like_coordinates":810,"synthetic_FLaMI_like_coordinates":8,"weighted_result_rows":22,
             "opposite_section_weighting_signs_verified":True,"real_retrospective_scores_computed":0,
             "files_sha256":{p.relative_to(STUDY).as_posix():sha(p) for p in [Path(__file__).resolve(),STUDY/"s2/retrospective_track_panels.py"]}}
    (STUDY/"tests/retrospective_track_fixture_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(receipt))


if __name__=="__main__":
    main()
