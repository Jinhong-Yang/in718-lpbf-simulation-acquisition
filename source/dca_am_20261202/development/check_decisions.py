"""Numerical unit checks without K outcomes or prospective S4 information."""
from pathlib import Path
import json
import numpy as np
from certificate_model import campaign_bound,score_event,centered_anchors,anchor_indices,choose

def main():
    rng=np.random.default_rng(2026120203)
    smallest=1e4;gaps=[]
    for j in range(180):
        n=int(rng.integers(2,12));base=rng.uniform(40,140,n);w=rng.uniform(.2,1,n);w/=w.sum()
        scale=base/(w@base);d=rng.normal(0,12,n);klo=rng.uniform(0,1);sigma=.05*(w@base)
        y=base+rng.normal(0,16,n)+rng.uniform(0,2)*d
        q,k,b=score_event(y,base,d,klo,scale,w,sigma,sigma)
        for t in (klo,(klo+1)/2,1.):
            lb=campaign_bound(d,klo,t,q*sigma,q*sigma,scale,w)[0]
            got=w@(abs(y-base)-abs(y-base-t*d))
            smallest=min(smallest,got-lb)
            x=np.linspace(-q*sigma,q*sigma,3001)
            g=klo*d+x[:,None]*scale
            brut=np.min((abs(g)-abs(g-t*d))@w)-2*q*sigma
            gaps.append(brut-lb)
            assert got>=lb-1e-7 and -1e-8<=brut-lb<.03
        labels=np.array(["A","B"]*n)[:n];ids=np.arange(n).astype(str)
        inputs=np.column_stack([np.arange(1,n+1),np.ones(n),np.ones(n),np.ones(n)])
        anchors=anchor_indices(ids,labels,inputs,np.ones(n,dtype=bool))
        targets={k:y[v] for k,v in anchors.items()}
        adj,dd=centered_anchors(base,d,labels,anchors,targets,w)
        for label,i in anchors.items():assert np.isclose(adj[i],y[i]) and np.isclose(dd[i],0)
    u=np.zeros(3);cov=np.zeros((3,3))
    assert choose([u],[cov],np.full(3,100.),1.)==((),0.)
    assert choose([u,u],[cov,cov],np.full(3,100.),1.)==((),0.)
    rec=dict(tests=180,LB_tests=len(gaps),minimum_measured_gain_minus_LB_um=smallest,
             max_grid_minus_exact_um=max(gaps),calibration_source="generated unit fixtures only; zero K scores")
    (Path(__file__).resolve().parent.parent/"tests/decision_receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    print(rec)
if __name__=="__main__":
    main()
