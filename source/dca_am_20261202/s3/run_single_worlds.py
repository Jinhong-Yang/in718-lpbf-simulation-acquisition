"""Score the frozen S3-b worlds after G−1 and store restartable paired campaign results."""
import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sqlite3

import numpy as np

from world_generator import (CELLS, HERE, ROLES, STUDY, catalog_single, draw_campaign,
                             draw_kappa, load_inputs, load_worlds, physical_for_role, read, sha)
from single_world_methods import (accounting, anchors_only, array_hash, calibrate, evaluate, fit_world,
                                issue_anchor, issue_unanchored)


def calculate(rows, field, seconds, inputs, spec, price):
    ordered = {row.role: row for row in rows}
    if set(ordered) != set(ROLES) or len(rows) != 7:
        raise ValueError("Incorrect synthetic roles")
    r = ordered["test"]
    assert r.panel == "singletrack"
    if any(tuple(getattr(row, k) for k in CELLS) != tuple(getattr(r, k) for k in CELLS) for row in rows):
        raise ValueError("Mixed world identifiers")
    k = draw_kappa(spec["frozen_world_seed"], r.panel, r.S, r.phi, r.kappa_center, r.world)
    def response(role):
        row = ordered[role]
        return draw_campaign(row, k, physical_for_role(row, field, inputs), inputs, spec)

    F = [response(role).matched for role in ROLES[:2]]
    # The baseline is logarithmic. Keep the assigned world and report this observation failure
    # explicitly if the printed generator gives a nonpositive fit response; never redraw it.
    if any(np.any(y <= 0) for y in F):
        return {"status": "unfit_log_baseline", "kappa_truth": k, "min_F_um": float(np.min(F)),
                "F_nonpositive_values": int(np.sum(np.array(F) <= 0)), "results": []}
    res, ks, lookup = fit_world(inputs["single_x"], inputs["single_ids"], inputs["single_primary"],
                                F, np.stack([field, field]), price)
    calibration = [response(role).matched for role in ROLES[2:6]]
    q, by_campaign = calibrate(res, ks, calibration)
    unanchored, decisions, before_test = issue_unanchored(res, ks, q, lookup)
    costs = accounting(res, seconds)
    test = response("test")
    out = []
    after_anchor = {}
    for label, y in [("exchangeable", test.matched), ("double_test_offset", test.shifted)]:
        anchored, flags, adec = issue_anchor(res, ks, q, anchors_only(res, y))
        after_anchor[label] = array_hash(anchored)
        table = evaluate(res, ks, q, unanchored, decisions, anchored, adec, flags, y, costs)
        out.extend(dict(scenario=label, **line) for line in table)
    return {"status": "scored", "kappa_truth": k, "estimated_kappa": ks, "four_K_scores": by_campaign,
            "calibrated_maxima": q, "pre_test_predictions_sha256": before_test,
            "predictions_after_single_anchor_sha256": after_anchor,
            "fit_outcomes_sha256": array_hash(dict(zip(ROLES[:2], F))),
            "cal_outcomes_sha256": array_hash(dict(zip(ROLES[2:6], calibration))),
            "purchased_indices_M6": list(res["m6"]), "purchased_indices_M7": list(res["m7"]),
            "anchor_condition_ids": [str(res["ids"][idx]) for idx in res["anchors"].values()],
            "true_test_source": int(r.source_id), "empirical_test_residual_campaign": test.empirical_source,
            "matched_beta": test.beta, "test_shift_only_max_error_um": float(
                 np.max(np.abs(test.shifted - test.matched - test.offset_component))),
            "test_min_um": {"exchangeable": float(test.matched.min()), "double_test_offset": float(test.shifted.min())},
            "results": out}


def require_gate():
    pub = STUDY / "s0/public_deposit.json"
    gate = STUDY / "s1/gate_G1.json"
    if not pub.is_file() or not gate.is_file():
        raise ValueError("Formal synthetic scoring requires the public protocol and the completed one-time G−1")
    proof, observation = read(pub), read(gate)
    initial = read(STUDY / "s0/registration_status.json")
    assert proof["doi"] == initial["zenodo"]["reserved_doi"] and proof["published_utc"] == initial["zenodo"]["public_protocol_timestamp"]
    assert proof["protocol_sha256"] == sha(STUDY / "s0/protocol_v1.md")
    assert observation["input_sha256"][pub.name] == sha(pub)
    assert datetime.fromisoformat(proof["published_utc"]) < datetime.fromisoformat(observation["completed_utc"]) <= datetime.now(timezone.utc)
    for file, expected in observation["tables"].items():
        assert sha(gate.parent / file) == expected, file
    return pub, gate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fields", type=Path, required=True, help="Verified S3-b H200 result directory")
    parser.add_argument("--first", type=int, default=0, help="Inclusive issued world ordinal")
    parser.add_argument("--stop", type=int, default=1800, help="Exclusive issued world ordinal")
    args = parser.parse_args()
    if not 0 <= args.first < args.stop <= 1800:
        parser.error("Select an interval within the 1,800 issued worlds")
    pub, gate = require_gate()
    catalog, seconds = catalog_single(args.fields)
    inputs, spec = load_inputs()
    assignment = load_worlds("singletrack")
    price_path = STUDY / "s1/fit_feasibility_receipt.json"
    price = read(price_path)["price_um_per_call"]
    files = [Path(__file__), HERE / "world_generator.py", HERE / "single_world_methods.py",
             HERE / "generator_inputs_lock.json", HERE / "world_design_lock.json", price_path,
             STUDY / "s0/prediction_code_lock.json", pub, gate, args.fields / "field_manifest.json",
             STUDY / "s4/registered_forecast.py", STUDY / "development/certificate_model.py"]
    code_lock = read(STUDY / "s0/prediction_code_lock.json")
    for path in [STUDY / "s4/registered_forecast.py", STUDY / "development/certificate_model.py"]:
        assert sha(path) == code_lock["files"][path.relative_to(STUDY).as_posix()]
    identity = {p.name: sha(p) for p in files}
    contract = json.dumps(identity, sort_keys=True)
    dest = HERE / "single_world_results.sqlite"
    with sqlite3.connect(dest, timeout=120) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS origin (id INTEGER PRIMARY KEY CHECK(id=1), contract TEXT NOT NULL)")
        connection.execute("INSERT OR IGNORE INTO origin VALUES(1,?)", (contract,))
        if connection.execute("SELECT contract FROM origin WHERE id=1").fetchone() != (contract,):
            raise ValueError("Synthetic result database belongs to a different protocol or field bank")
        connection.execute("CREATE TABLE IF NOT EXISTS worlds (ordinal INTEGER PRIMARY KEY, world_key TEXT NOT NULL UNIQUE, evidence BLOB NOT NULL)")
        connection.commit()
        for ordinal, (key, group) in enumerate(assignment.groupby(CELLS, sort=True)):
            if not args.first <= ordinal < args.stop:
                continue
            world_key = json.dumps([str(key[0]), int(key[1]), int(key[2]), float(key[3]), int(key[4])])
            seen = connection.execute("SELECT world_key FROM worlds WHERE ordinal=?", (ordinal,)).fetchone()
            if seen:
                if seen != (world_key,):
                    raise ValueError("Stored world order differs from randomization")
                continue
            info = calculate(list(group.itertuples(index=False)), catalog, seconds, inputs, spec, price)
            info["key"] = json.loads(world_key)
            data = gzip.compress(json.dumps(info, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
            connection.execute("INSERT OR IGNORE INTO worlds VALUES(?,?,?)", (ordinal, world_key, data))
            stored = connection.execute("SELECT world_key,evidence FROM worlds WHERE ordinal=?", (ordinal,)).fetchone()
            if stored != (world_key, data):
                raise ValueError("Concurrent synthetic result disagrees")
            connection.commit()
            if (ordinal + 1) % 25 == 0:
                print("S3-b worlds issued", ordinal + 1, flush=True)
        total = connection.execute("SELECT COUNT(*) FROM worlds").fetchone()[0]
        print("S3-b stored", total, "of 1800 primary worlds with both offset scenarios", flush=True)


if __name__ == "__main__":
    main()
