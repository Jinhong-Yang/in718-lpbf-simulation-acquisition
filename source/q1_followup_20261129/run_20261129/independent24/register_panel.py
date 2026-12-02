"""Choose held-out scan programs using only previous input coordinates."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import csv
import json

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
Q = ROOT / "position_policy_20261129"
B = ROOT / "benefit_gate_20261128"
H = ROOT / "h200_completion_20261127"
SEED = 2026113007
SUPPORT = np.array([[.74, 5.9], [.38, 7.3]])
LOG_LO, LOG_HI = np.log(SUPPORT).T
X_BLOCKS = [(.035, .295), (.370, .630), (.705, .965)]
Y_BLOCKS = [(.035, .455), (.545, .965)]
PREVIOUS_MIN = .034
INTERNAL_MIN = .065


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def old_coordinates():
    plan = B / "design.json"
    world = H / "world_design.json"
    missed = ROOT / "selective_ppo_20261127/start_abstention/protocol.json"
    geom = Q / "geometry.json"
    factorial = Q / "factorial_geometry.json"
    pool_spec = Q / "pool_protocol.json"
    selected = Q / "disagreement/selected.csv"
    table = read(plan)
    world_design = read(world)
    rows = {**table, **{k: world_design[k] for k in
            ("candidate", "train_target", "selection_target", "held_target", "archive_target")},
            "missed_programs": read(missed)["cases"], "position64": read(geom),
            "factorial32": read(factorial)}
    spec = read(pool_spec)
    rng = np.random.default_rng(spec["seed"])
    n = spec["strata"]
    lo, hi = np.log([spec["length_mm"], spec["lag_ms"]]).T
    rows["pool49"] = []
    for i in range(n):
        for j in range(n):
            u = (np.array([i, j]) + rng.uniform(*spec["jitter"], 2)) / n
            rows["pool49"].append([f"pool{i*n+j:02d}", *np.exp(lo+u*(hi-lo)).round(6)])
    with selected.open(encoding="utf-8-sig", newline="") as stream:
        rows["disagreement16"] = [[r["case"], float(r["length_mm"]), float(r["lag_ms"])]
                                  for r in csv.DictReader(stream)]
    return rows, [plan, world, missed, geom, factorial, pool_spec, selected]


def register():
    rows, sources = old_coordinates()
    old = [(group, name, float(l), float(t)) for group, cases in rows.items() for name, l, t in cases]
    xy = (np.log(np.array([x[-2:] for x in old])) - LOG_LO) / (LOG_HI - LOG_LO)
    rng = np.random.default_rng(SEED)
    taken, points = [], []
    for ix, (xl, xh) in enumerate(X_BLOCKS):
        for iy, (yl, yh) in enumerate(Y_BLOCKS):
            block = f"B{2*ix+iy+1}"
            for a in range(2):
                for b in range(2):
                    scale = .5 * np.array([xh-xl, yh-yl])
                    uv = [xl, yl] + (np.array([a, b]) + rng.uniform(.07, .93, (4096, 2))) * scale
                    geom = np.exp(LOG_LO + uv * (LOG_HI-LOG_LO)).round(7)
                    uv = (np.log(geom)-LOG_LO)/(LOG_HI-LOG_LO)
                    d = np.linalg.norm(uv[:, None] - xy, axis=2)
                    nearest = np.argmin(d, axis=1)
                    gap = d[np.arange(len(d)), nearest]
                    internal = (np.linalg.norm(uv[:, None]-taken, axis=2).min(1)
                                if len(taken) else np.ones(len(d)))
                    # The earlier policy-only 61x61 lattice had no target at most points.
                    lattice = np.linalg.norm(uv-np.round(uv*60)/60, axis=1)
                    ok = (gap >= PREVIOUS_MIN) & (internal >= INTERNAL_MIN) & (lattice >= .003)
                    if not ok.any():
                        raise ValueError(f"No eligible geometry in {block}, subcell {a},{b}")
                    k = np.flatnonzero(ok)[0]
                    taken.append(uv[k])
                    i = nearest[k]
                    points.append(dict(block=block, program=f"{block}P{2*a+b+1}",
                                       length_mm=float(geom[k, 0]), lag_ms=float(geom[k, 1]),
                                       previous_gap=float(gap[k]), nearest_group=old[i][0], nearest_id=old[i][1],
                                       previous_policy_lattice_gap=float(lattice[k])))
    assert len({(p["length_mm"],p["lag_ms"]) for p in points}) == 24
    panel = OUT/"panel.csv"
    if (OUT/"panel_lock.json").exists():
        raise FileExistsError("An issued panel is immutable")
    with panel.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, list(points[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)
    separation = np.linalg.norm(np.array(taken)[:,None] - taken, axis=2)
    lock = dict(issued_utc=datetime.now(timezone.utc).isoformat(), seed=SEED,
                research_plan_sha256=digest(OUT.parents[1]/"Research_Plan_v2_KO.md"),
                input_files={p.relative_to(ROOT).as_posix():digest(p) for p in sources},
                prior_input_rows={k:len(v) for k,v in rows.items()}, distinct_prior_coordinates=len(set(x[-2:] for x in old)),
                support=SUPPORT.tolist(), x_blocks=X_BLOCKS, y_blocks=Y_BLOCKS,
                distance="Euclidean in log(length), log(lag), each normalized to the registered support",
                minimum_previous_gap=float(min(r["previous_gap"] for r in points)),
                minimum_within_panel_gap=float(separation[np.triu_indices(24,1)].min()),
                program_count=24, block_count=6, programs_per_block=4, target_depth_files_accessed=0,
                prior_policy_lattice_screen=0.003, design_code=digest(Path(__file__)), panel_sha256=digest(panel))
    with (OUT/"panel_lock.json").open("x", encoding="utf-8") as fp:
        json.dump(lock, fp, indent=2)
        fp.write("\n")
    print(panel, lock["panel_sha256"], lock["minimum_previous_gap"], lock["minimum_within_panel_gap"])


if __name__ == "__main__":
    register()
