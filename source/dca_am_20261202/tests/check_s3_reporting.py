"""Exercise cell estimands and clustered paired comparisons on fifty known analytic worlds."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"s3"))
from summarize_worlds import ClusterIntervals,summarize_cell
from world_generator import sha


def main():
    i=np.arange(1,51)
    design=pd.DataFrame({"world":i,"geometry_block":1+(i%4),"physical":np.where(i%3,1100,113),
                         "joint_weight":np.where(i%4,1.,3.)})
    infos={}
    for w in i:
        if w==50:
            infos[w]={"status":"unfit_log_baseline","results":[]};continue
        rows=[]
        gain=float((w%5)-1)
        head=float(1+(w%3))
        for j,s in enumerate(("exchangeable","double_test_offset")):
            for name,g,mae in [("M0",-1.,10.),("M1",0.,9.),("M6",gain,9.-gain),
                               ("M10_oracle_M6",head,9.-head),("M3_ppo_12007_4",.25,8.75),
                               ("M3_regression_12007_4",0.,9.)]:
                rec={"method":name,"mae_um":mae+j*.5,"gain_own_um":g,"gain_zero_um":g+1.,
                     "scope":"pad","scenario":s}
                if name=="M6":
                    rec["event_covered"]=None if w%7==0 else bool(w%2)
                rows.append(rec)
        infos[w]={"status":"scored","results":rows,"post_release_oracle_headroom":{sc:[
              {"history_calls":n,"oracle_minus_fixed_gain_um":.2} for n in (2,4)] for sc in ("exchangeable","double_test_offset")}}
    tables,pairs,counts=summarize_cell("multitrack",(1,1,.5),infos,design)
    stats=pd.DataFrame(tables); contrasts=pd.DataFrame(pairs)
    y=np.array([(w%5)-1 for w in i[:-1]],float); o=np.array([1+w%3 for w in i[:-1]],float)
    for unit,weights in [("registered_source_ID_mixture",np.ones(49)),("equal_unique_source_joint",design.joint_weight.to_numpy()[:-1])]:
        v=stats[(stats.source_weighting==unit)&(stats.scenario=="exchangeable")&(stats.method=="M6")].set_index("metric")
        assert abs(v.loc["gain_own_um","estimate"]-np.average(y,weights=weights))<1e-12
        assert abs(v.loc["oracle_recovery","estimate"]-(weights@y)/(weights@o))<1e-12
        assert int(v.loc["event_covered","observed_worlds"])==42
        pi=contrasts[(contrasts.policy=="M3_ppo_12007_4")&(contrasts.reference=="M3_regression_12007_4")&
                     (contrasts.source_weighting==unit)&(contrasts.scenario=="exchangeable")].iloc[0]
        np.testing.assert_allclose([pi.estimate,pi.lo95,pi.hi95],[.25]*3,rtol=0,atol=1e-12)
    offsets=contrasts.query("metric=='doubled_minus_matched_MAE_um'")
    np.testing.assert_allclose(offsets[["estimate","lo95","hi95"]],.5,rtol=0,atol=1.e-12)
    assert all(x["assigned_worlds"]==50 and x["scored_worlds"]==49 and x["unscored_worlds"]==1 for x in counts)
    special=ClusterIntervals(["s"]*5,[1]*5,(1,1,.5),"singletrack")
    zero=special.ratio(np.ones(5),np.zeros(5)); one=special.ratio(np.ones(5),np.ones(5))
    assert np.isnan(zero["estimate"]) and zero["valid_bootstrap_draws"]==0 and np.isnan(one["lo95"])
    result={"fixture_worlds":50,"intentional_invalid_fit":1,"evaluable_fixture_event_worlds":42,"verified_weighting_views":2,
            "paired_constant_shift_um":.5,"matched_budget_PPO_gain_um":.25,"ratio_of_sums_verified":True,
            "zero_oracle_denominator_undefined":True,"single_cluster_interval_suppressed":True,
            "formal_synthetic_worlds_scored":0,"production_code_sha256":sha(ROOT/"s3/summarize_worlds.py"),
            "fixture_code_sha256":sha(Path(__file__))}
    (ROOT/"tests/s3_reporting_fixture_receipt.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    main()
