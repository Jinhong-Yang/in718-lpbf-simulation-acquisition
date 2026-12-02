"""Issue only synthetic design coordinates, roles and random seeds. No thermal outcomes or scores."""
from pathlib import Path
import csv
from datetime import datetime,timezone
import gzip
import hashlib
import itertools
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    dom=HERE.parent/"development/domain_inputs.json";domain=json.loads(dom.read_text())
    grid=domain["ranges"];p=np.linspace(*grid["power_w"],6);v=np.linspace(*grid["speed_mm_s"],6)
    d=np.linspace(*grid["spot_um"],6)
    single=[]
    for i,j in itertools.product(range(6),repeat=2):
        single.append(dict(condition=f"S{i+1}{j+1}",power_W=p[i],speed_mm_s=v[j],spot_um=d[(i+j)%6],
                           preheat_C=23.5,powder_present=False))
    csvout=HERE/"generic_single_track_grid.csv"
    sites=pd.DataFrame(single).to_csv(index=False,lineterminator="\n").encode()
    base_seed=2026120205
    rng=np.random.default_rng(base_seed);rows=[]
    for panel in ("multitrack","singletrack"):
        for scale,phi,kappa in itertools.product((0,1,2,4),(0,1,2),(0.,.5,1.)):
            for repeat in range(50):
                # The split is coupled across the matched and shifted scenarios for a paired stress contrast.
                for role in ("F1","F2","K1","K2","K3","K4","test"):
                    seed=int(rng.integers(2**31))
                    block=int(rng.integers(1,13));law=int(rng.choice([1100,1105,113,129,213] if panel=="multitrack" else [1100,1105]))
                    wind,att,hist=(int(rng.integers(3)),int(rng.integers(3)),int(rng.integers(2))) if panel=="multitrack" else (-1,-1,-1)
                    row=dict(panel=panel,S=scale,phi=phi,kappa_center=kappa,world=repeat,role=role,seed=seed,
                             geometry_block=block if panel=="multitrack" else 0,source_id=law,
                             unique_physical_source=1100 if law==213 else law,wind_index=wind,
                             attenuation_index=att,optical_history_index=hist)
                    for shift in ("exchangeable","double_test_offset"):
                        rows.append(dict(**row,scenario=shift,offset_scale_multiplier=2 if shift=="double_test_offset" and role=="test" else 1))
    contract=HERE/"world_design_lock.json"
    data=pd.DataFrame(rows)
    if len(data)!=50400 or len(single)!=36:raise ArithmeticError("Incorrect design size")
    content=data.to_csv(index=False,lineterminator="\n").encode();worlds=HERE/"world_design.csv.gz"
    if contract.exists():
        j=json.loads(contract.read_text())
        if csvout.read_bytes()!=sites or hashlib.sha256(content).hexdigest()!=j["uncompressed_world_sha256"]:raise ValueError("Issued design changed")
        print("Verified existing design");return
    csvout.write_bytes(sites);worlds.write_bytes(gzip.compress(content,mtime=0))
    lock=dict(date_utc=datetime.now(timezone.utc).isoformat(),seed=base_seed,panels=2,per_panel_scenarios=2,
        per_panel_scenario_cells=36,worlds_per_cell=50,campaigns_per_world=7,total_campaign_role_rows=len(data),
        independent_worlds_per_panel_before_paired_shift=1800,total_rows_do_not_count_as_independent=True,
        grid_sha256=digest(csvout),compressed_design_sha256=digest(worlds),
        uncompressed_world_sha256=hashlib.sha256(content).hexdigest(),F_K_input_domain_sha256=digest(dom),
        geometry_lock_sha256=digest(HERE/"geometry_lock.json"),program_sha256=digest(Path(__file__)),
        randomization="Parameters shared across the matched/shifted pair apart from the multiplicative test offset. Report cluster intervals at block x unique physical source. Repeats and pseudo-campaigns are not physical experiments.",
        scope="Unscored assignment. No fresh multitrack fields generated and no synthetic endpoint calculated.")
    contract.write_text(json.dumps(lock,indent=2)+"\n");print(len(data),"design rows",len(single),"single-track conditions")
if __name__=="__main__":
    main()
