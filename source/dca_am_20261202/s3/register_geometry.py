"""Lock input geometry for twelve synthetic blocks using only old input specifications."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
I=ROOT/"q1_followup_20261129/run_20261129/independent24"
sys.path.insert(0,str(I))
from register_panel import old_coordinates,LOG_LO,LOG_HI

def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def main():
    old,files=old_coordinates()
    coords={tuple(map(float,row[-2:])) for group in old.values() for row in group}
    panel=I/"panel.csv"
    assert len(coords)==328
    coords.update(pd.read_csv(panel)[["length_mm","lag_ms"]].itertuples(index=False,name=None))
    assert len(coords)==352
    unit=lambda xy:(np.log(xy)-LOG_LO)/(LOG_HI-LOG_LO)
    old_xy=unit(np.array(sorted(coords)))
    rng=np.random.default_rng(2026120201)
    kept=[];rows=[]
    for ix in range(3):
        for iy in range(4):
            block=ix*4+iy+1
            for sx,sy in [(0,0),(0,1),(1,0),(1,1)]:
                offset=np.array([ix+(sx/2),iy+(sy/2)])
                extent=np.array([3.,4.])
                u=(offset+rng.uniform(.035,.465,(8192,2)))/extent
                actual=np.round(np.exp(LOG_LO+u*(LOG_HI-LOG_LO)),7)
                u=unit(actual)
                old_gap=np.linalg.norm(u[:,None]-old_xy,axis=2).min(1)
                inside=np.linalg.norm(u[:,None]-kept,axis=2).min(1) if kept else np.ones(len(u))
                lattice=np.linalg.norm(u-np.round(u*60)/60,axis=1)
                eligible=(old_gap>=.034)&(inside>=.045)&(lattice>=.003)
                options=np.flatnonzero(eligible)
                if not len(options):raise ValueError(f"No disjoint point in B{block} subcell {sx},{sy}")
                pick=options[0];kept.append(u[pick])
                rows.append(dict(block=block,program=f"D{block:02d}P{2*sx+sy+1}",length_mm=actual[pick,0],
                                 lag_ms=actual[pick,1],prior_geometry_gap=old_gap[pick],
                                 prior_policy_grid_gap=lattice[pick]))
    frame=pd.DataFrame(rows)
    new=set(frame[["length_mm","lag_ms"]].itertuples(index=False,name=None))
    assert not new&coords and len(new)==48 and frame.groupby("block").size().eq(4).all()
    table=HERE/"geometry.csv"
    content=frame.to_csv(index=False,lineterminator="\n").encode()
    lock=HERE/"geometry_lock.json"
    if lock.exists():
        previous=json.loads(lock.read_text())
        if table.read_bytes()!=content or previous["sha256"]!=sha(table):
            raise ValueError("Geometry differs from the existing lock")
        print("verified",len(frame),previous["minimum_gap_to_old"])
        return
    table.write_bytes(content)
    gaps=np.linalg.norm(np.array(kept)[:,None]-np.array(kept),axis=2)[np.triu_indices(48,1)]
    lock.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),seed=2026120201,
       count=48,blocks=12,previous_unique=352,overlap=0,minimum_gap_to_old=frame.prior_geometry_gap.min(),
       minimum_gap_internal=gaps.min(),geometry_source_hashes={str(f.relative_to(ROOT)):sha(f) for f in [*files,panel]},
       sha256=sha(table),script=sha(__file__),coordinate_definition="Normalized log length and lag, inherited support.",
       scope="Input geometry only. No fields or synthetic outcomes were read or scored."),indent=2)+"\n")
    print("registered 48",frame.prior_geometry_gap.min(),gaps.min())

if __name__=="__main__":
    main()
