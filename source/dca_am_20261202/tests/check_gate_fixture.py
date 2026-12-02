"""Numerically exercise the 2025 gate arithmetic without loading any 2025 or K observations."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

STUDY=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STUDY/"s1"))
from gate_math import evaluate, gain, offset_diagnostic


def main():
    rng=np.random.default_rng(2026120208)
    worst_difference=0.
    npositive=0
    for count in range(300):
        n=int(rng.integers(3,30));base=rng.normal(60,7,n);weights=rng.dirichlet(np.ones(n))
        d=rng.normal(0,3,n)
        if count%3==0:d[:]=2
        center=base+(d if count%2==0 else 0)+rng.normal(0,.5,n)
        radius=rng.uniform(0,.6,n);B=float(rng.uniform(0,8))
        lo=center-radius;hi=center+radius;vertex=np.where(d>0,lo,hi)-base
        knots=np.unique(np.r_[-B,B,np.clip(-vertex,-B,B),np.clip(d-vertex,-B,B)])
        direct=(abs(knots[:,None]+vertex)-abs(knots[:,None]+vertex-d))@weights
        lb,star=offset_diagnostic(lo,hi,base,d,weights,B)
        difference=abs(lb-direct.min())
        worst_difference=max(worst_difference,difference)
        assert difference < 1.e-10
        if star>0:
            npositive+=1
            before=star*.999
            v=offset_diagnostic(lo,hi,base,d,weights,before)[0]
            assert v>=-1.e-9 and ((lb>0)==(B<star) or abs(lb)<1.e-9)
            end=min(float(gain(np.where(d>0,lo,hi)+s*star,base,d,weights)) for s in (-1,1))
            assert abs(end)<1.e-8
    # A coordinate-wise worst case is negative although both coherent realisations support the change.
    theta=np.array([[1.9,.4],[.4,1.9]])
    base=np.zeros(2);delta=np.ones(2);w=np.full(2,.5)
    result=evaluate(theta,np.array([-.2,-.5]),base,delta,w)
    assert result["m4_adopt"] and result["measured_gain_um"]<0
    assert offset_diagnostic(theta.min(0),theta.max(0),base,delta,w,0)[0]<0
    tie=evaluate(np.array([[.5,.5]]),np.ones(2),base,delta,w)
    assert tie["minimum_theta_gain_um"]==0 and not tie["m4_adopt"]
    assert offset_diagnostic(base,theta.max(0),base,np.zeros(2),w,5)==(0.,0.)
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    record={"utc":datetime.now(timezone.utc).isoformat(),"seed":2026120208,"random_cases":300,
            "positive_radius_cases":npositive,"max_breakpoint_disagreement_um":worst_difference,
            "coherent_vs_coordinatewise_rule_test":True,"exact_tie_abstains":True,"zero_shift_test":True,
            "real_K_scores":0,"formal_2025_evaluations":0,
            "code_sha256":{p.name:digest(p) for p in [Path(__file__),STUDY/"s1/gate_math.py",STUDY/"s1/evaluate_gminus1.py"]}}
    out=STUDY/"tests/gminus1_fixture_receipt.json"
    out.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(record))


if __name__=="__main__":
    main()
