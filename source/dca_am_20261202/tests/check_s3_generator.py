"""Verify both response equations and the synthetic F/K/test sequence with analytic fields."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "s3"))
from run_single_worlds import calculate, require_gate
from world_generator import ROLES, draw_campaign, draw_kappa, load_inputs


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_roles(panel, seed, S, phi, kc):
    return [SimpleNamespace(panel=panel, S=S, phi=phi, kappa_center=kc, world=10001,
             role=role, seed=seed + 1031 * i, geometry_block=1, wind_index=1, attenuation_index=1,
             optical_history_index=0, source_id=1100 if i % 2 == 0 else 1105) for i, role in enumerate(ROLES)]


def main():
    inputs, spec = load_inputs()
    multi = fixture_roles("multitrack", 37381, 2, 2, .5)
    multi_k = draw_kappa(spec["frozen_world_seed"], "multitrack", 2, 2, .5, 10001)
    assert .3 <= multi_k < .7
    block = inputs["multitrack_block"] == 1
    multi_a = inputs["multitrack_reference_um"][block]
    mfield = multi_a + np.arange(multi_a.size).reshape(multi_a.shape) * .02
    max_multi = 0.
    for role in multi:
        resp = draw_campaign(role, multi_k, mfield, inputs, spec)
        direct = (multi_a + multi_k * (mfield - multi_a) + spec["multi_mean_offset_um"] +
                  resp.beta + role.phi * inputs["multitrack_structure_um"][block] + resp.residual)
        max_multi = max(max_multi, float(np.max(abs(direct - resp.matched))))
        np.testing.assert_allclose(resp.shifted - resp.matched, resp.offset_component if role.role == "test" else 0.,
                                   atol=1e-12, rtol=0)
        # Each sampled track position carries all its measured-section residuals together.
        support = inputs["residual_" + resp.empirical_source].T
        assert all(np.any((support == column).all(axis=1)) for program in resp.residual for column in program.T)
    assert max_multi < 1e-12
    single = fixture_roles("singletrack", 91639, 1, 1, .5)
    n = len(inputs["single_ids"])
    ids = np.arange(n)
    ap = inputs["single_reference_um"]
    fields = np.column_stack([ap + 25 + 11 * np.sin(ids * .4), ap + 31 + 8 * np.cos(ids * .37)])
    seconds = np.column_stack([.04 + ids * .0001, .047 + ids * .0001])
    price = .004569
    max_single = 0.
    for role in single:
        k = draw_kappa(spec["frozen_world_seed"], role.panel, role.S, role.phi, role.kappa_center, role.world)
        phys = fields[:, [1100,1105].index(role.source_id)]
        r = draw_campaign(role, k, phys, inputs, spec)
        independent = (ap + k * (phys - ap)) * (1. + r.beta) + role.phi * inputs["single_structure_um"] + r.residual
        max_single = max(max_single, float(np.max(abs(independent - r.matched))))
    assert max_single < 1e-12

    first = calculate(single, fields, seconds, inputs, spec, price)
    alternative = list(single)
    alternative[-1] = SimpleNamespace(**{**vars(single[-1]), "seed": 4100041, "source_id": 1105})
    perturbed = calculate(alternative, fields, seconds, inputs, spec, price)
    assert first["status"] == perturbed["status"] == "scored"
    for key in ("estimated_kappa", "four_K_scores", "calibrated_maxima", "fit_outcomes_sha256",
                "cal_outcomes_sha256", "pre_test_predictions_sha256", "purchased_indices_M6", "purchased_indices_M7"):
        assert first[key] == perturbed[key], key
    assert first["predictions_after_single_anchor_sha256"] != perturbed["predictions_after_single_anchor_sha256"]
    assert first["test_shift_only_max_error_um"] < 1e-12
    assert len(first["four_K_scores"]) == 4
    for m, radius in first["calibrated_maxima"].items():
        assert radius == max(v[m] for v in first["four_K_scores"])
    look = {(r["scenario"], r["scope"], r["method"]): r for r in first["results"]}
    for scenario in ("exchangeable", "double_test_offset"):
        for scope, count in [("all_primary", 9), ("nonanchor_primary", 8), ("stress", 27)]:
            free = look[scenario, scope, "F_map_reuse"]
            paid = look[scenario, scope, "M9_direct"]
            assert free["n"] == count and free["mae_um"] == paid["mae_um"]
            assert free["registered_source_calls"] == 0 and paid["registered_source_calls"] == n
            assert paid["new_target_geometry_calls_if_F_bank_reused"] == 0
        m6 = look[scenario, "all_primary", "M6"]
        m7 = look[scenario, "all_primary", "M7"]
        m8 = look[scenario, "nonanchor_primary", "M8"]
        assert m6["registered_source_calls"] == len(first["purchased_indices_M6"])
        assert m7["registered_source_calls"] == 2 * len(first["purchased_indices_M7"])
        assert look[scenario, "all_primary", "M4_theta_only"]["registered_source_calls"] == m6["registered_source_calls"] + 2*n
        assert m8["paid_anchor_readings"] == 1 and m8["own_baseline"] == "M2"
        assert (scenario, "all_primary", "M8") not in look
        for r in (m6, m7, m8):
            assert not r["event_covered"] or r["gain_own_um"] >= r["deployed_lb_um"] - 1e-6
    zero_roles = fixture_roles("singletrack", 33171, 0, 1, 1.)
    zero = calculate(zero_roles, fields, seconds, inputs, spec, price)
    assert zero["status"] == "scored"
    zr = [[{k:v for k,v in r.items() if k != "scenario"} for r in zero["results"] if r["scenario"] == s]
          for s in ("exchangeable", "double_test_offset")]
    assert zr[0] == zr[1]
    if not (STUDY / "s1/gate_G1.json").exists():
        try:
            require_gate()
        except ValueError as ex:
            assert "completed one-time" in str(ex)
        else:
            raise AssertionError("Synthetic endpoint guard allowed scoring before G−1")

    files = [Path(__file__), STUDY / "s3/prepare_generator_inputs.py", STUDY / "s3/generator_inputs_lock.json",
             STUDY / "s3/world_generator.py", STUDY / "s3/single_world_methods.py", STUDY / "s3/run_single_worlds.py"]
    report = {"utc": datetime.now(timezone.utc).isoformat(), "physical_K_scores": 0, "registered_worlds_scored": 0,
              "role_generator_checks": 14, "fixture_world_executions": 3,
              "single_formula_max_abs_error_um": max_single, "multi_formula_max_abs_error_um": max_multi,
              "test_only_perturbation_kept_F_K_and_issued_unanchored_predictions_identical": True,
              "zero_shift_scenarios_identical": True, "H200_fields_read_in_fixture": 0,
              "single_primary": 9, "single_nonanchor_primary": 8, "single_stress": 27,
              "methods_in_generated_fixture": sorted({r["method"] for r in first["results"]}),
              "M9_and_F_cache_equal": True, "integral_costs_and_anchor_exclusion_checked": True,
              "checked_sha256": {p.relative_to(STUDY).as_posix(): sha(p) for p in files}}
    output = STUDY / "tests/s3_generator_fixture_receipt.json"
    existing = json.loads(output.read_text(encoding="utf-8")) if output.exists() else None
    if existing is None or any(existing.get(k) != v for k, v in report.items() if k != "utc"):
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("role_generator_checks", "fixture_world_executions",
                                             "single_formula_max_abs_error_um", "multi_formula_max_abs_error_um")}))


if __name__ == "__main__":
    main()
