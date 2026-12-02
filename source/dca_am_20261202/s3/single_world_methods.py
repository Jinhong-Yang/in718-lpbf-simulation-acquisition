"""Estimate and evaluate a synthetic S3-b deployment using two F and four K campaigns."""
from pathlib import Path
import hashlib
import sys

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "s4"))
from registered_forecast import anchor_terms, fit_state, propose, stage_one, stage_two
from certificate_model import fit_kappa, score_event


def array_hash(named):
    h = hashlib.sha256()
    for name, values in sorted(named.items()):
        a = np.asarray(values, dtype="<f8", order="C")
        h.update(name.encode("ascii") + b"\0")
        h.update(np.array(a.shape, dtype="<i8").tobytes())
        h.update(a.tobytes())
    return h.hexdigest()


def components(res, anchor_values):
    base = res["ap"]
    active = res["active"]
    anc, delta, flag = anchor_terms(res, anchor_values)
    return {"M6": (base, res["d6"], active), "M7_1100": (base, res["d7"][0], active),
            "M7_1105": (base, res["d7"][1], active), "M8": (anc, delta, flag),
            "M9": (base, res["direct"], active)}


def anchors_only(res, readings):
    return {label: float(readings[idx]) for label, idx in res["anchors"].items()}


def fit_world(x, ids, active, fit_readings, fit_simulations, price):
    if len(fit_readings) != 2 or fit_simulations.shape != (2, len(x), 2):
        raise ValueError("A world requires exactly two F campaigns and both fitted source fields")
    if not np.isfinite(fit_readings).all() or np.min(fit_readings) <= 0:
        raise ValueError("Nonpositive or nonfinite F depth in logarithmic baseline fit")
    group = np.repeat(["F1", "F2"], len(x))
    state = fit_state(np.tile(x, (2, 1)), np.concatenate(fit_readings),
                      fit_simulations.reshape(-1, 2), group)
    # F and deployment have identical process inputs. The physical simulator has no dependence
    # on synthetic measurement offsets or true-source labels. Reusing this map costs zero new calls.
    np.testing.assert_array_equal(fit_simulations[0], fit_simulations[1])
    at_F = fit_simulations[0]
    res = propose(state, x, ids, np.repeat("bare", len(ids)), active, price,
                  lambda indices, j: at_F[indices, j], controls=True)
    blocks = {}
    for y in fit_readings:
        for name, (b, d, use) in components(res, anchors_only(res, y)).items():
            n = int(use.sum())
            if n == 0:
                raise ValueError("No scored coordinates for the F reliability fit")
            blocks.setdefault(name, []).append((d[use], y[use] - b[use], np.full(n, 1 / n)))
    ks = {name: fit_kappa(block) for name, block in blocks.items()}
    ks["M7"] = [ks.pop("M7_1100"), ks.pop("M7_1105")]
    return res, ks, at_F[:, 0].copy()


def event_scores(res, ks, readings):
    out = {}
    for method, (base, delta, use) in components(res, anchors_only(res, readings)).items():
        w = np.full(int(use.sum()), 1. / int(use.sum()))
        b = base[use]
        avg = float(w @ b)
        if method.startswith("M7_"):
            k = ks["M7"][0 if method.endswith("1100") else 1]
        else:
            k = ks[method]
        q, _, _ = score_event(readings[use], b, delta[use], k["klo"], b / avg, w, .05 * avg, .05 * avg)
        out[method] = q
    out["M7"] = max(out.pop("M7_1100"), out.pop("M7_1105"))
    return out


def calibrate(res, ks, calibration_readings):
    if len(calibration_readings) != 4:
        raise ValueError("A synthetic world requires four calibration campaigns")
    per_campaign = [event_scores(res, ks, y) for y in calibration_readings]
    return {m: max(k[m] for k in per_campaign) for m in ("M6", "M7", "M8", "M9")}, per_campaign


def issue_unanchored(res, ks, q, f_lookup):
    preds, decisions = stage_one(res, ks, q)
    np.testing.assert_array_equal(preds["M9_direct"], f_lookup)
    preds["F_map_reuse"] = f_lookup.copy()
    return preds, decisions, array_hash(preds)


def issue_anchor(res, ks, q, anchor_values):
    return stage_two(res, anchor_values, ks, q)


def accounting(res, seconds):
    n = len(res["ap"])
    assert seconds.shape == (n, 2) and np.isfinite(seconds).all() and (seconds > 0).all()
    all_sites = list(range(n))
    sites = {m: list(sel) for m, (_, sel) in res["checks"].items()}
    sites.update(M6=list(res["m6"]), M7=list(res["m7"]), M8=list(res["m6"]),
                 M2=[], M9_certified=all_sites, F_map_reuse=[])
    tally = {}
    for name, chosen in sites.items():
        calls = len(chosen)
        wall = float(seconds[chosen, 0].sum())
        if name == "M7":
            calls *= 2
            wall += float(seconds[chosen, 1].sum())
        if name == "M4_theta_only":
            calls += 2 * n
            wall += float(seconds.sum())
        tally[name] = (calls, wall)
    return tally


def evaluate(res, ks, q, unanchored, decisions, anchored, anchor_decision, nonanchor, y, costs):
    all_preds = {**unanchored, **anchored}
    active = res["active"]
    if not np.isfinite(y).all():
        raise ValueError("Missing generated test depth")
    events = event_scores(res, ks, y)
    info = {"M6": decisions["M6"], "M8": anchor_decision, "M9_certified": decisions["M9_certified"]}
    m7 = decisions["M7"]
    info["M7"] = (None, float(np.mean([d[1] for d in m7["laws"]])), m7["joint_adopted"])
    rows = []
    for scope, mask in [("all_primary", active), ("nonanchor_primary", nonanchor), ("stress", ~active)]:
        if not np.any(mask):
            continue
        for original, pred in all_preds.items():
            is_anchored = original in ("M8", "M2", "M10_candidate_M8")
            if is_anchored and scope == "all_primary":
                continue
            reference = "M2" if original in ("M8", "M10_candidate_M8") else "M1"
            compare = all_preds[reference]
            residual = y[mask] - pred[mask]
            errbase = np.abs(y[mask] - compare[mask]).mean()
            gain = float(errbase - np.abs(residual).mean())
            name = original
            if name.startswith("M10_candidate"):
                # Hindsight oracle is computed separately on each declared scope, as in the registered scorer.
                name = name.replace("candidate", "oracle")
                if gain <= 0:
                    residual = y[mask] - compare[mask]
            mae = float(np.abs(residual).mean())
            gain = float(errbase - mae)
            calls, seconds = costs.get(name, (None, None))
            out = dict(method=name, scope=scope, n=int(mask.sum()), own_baseline=reference,
                       mae_um=mae, signed_observed_minus_predicted_um=float(residual.mean()),
                       centered_mae_um=float(np.abs(residual - residual.mean()).mean()),
                       gain_own_um=gain, gain_zero_um=float(np.abs(y[mask] - all_preds["M0"][mask]).mean() - mae),
                       registered_source_calls=calls, source_wall_seconds_charged=seconds,
                       new_target_geometry_calls_if_F_bank_reused=0 if calls is not None else None,
                       paid_anchor_readings=1 if is_anchored else 0,
                       post_release_oracle=name.startswith("M10_oracle"))
            calibration_name = "M9" if name == "M9_certified" else name
            if name in info and scope == ("nonanchor_primary" if name == "M8" else "all_primary"):
                _, lb, adopted = info[name]
                test_q = events[calibration_name]
                tol = 1e-7 * max(1., abs(q[calibration_name]))
                on_event = test_q <= q[calibration_name] + tol
                effective_lb = float(lb) if adopted else 0.
                h = max(.5, .05 * float(errbase))
                if on_event and gain + 1.e-6 < effective_lb:
                    raise ArithmeticError(f"Deterministic event-bound violation: {name}, {gain=} {effective_lb=}")
                out.update(adopted=bool(adopted), event_covered=bool(on_event), K_radius=q[calibration_name],
                           test_score=test_q, issued_lb_um=float(lb), deployed_lb_um=effective_lb,
                           harmful_adoption=bool(adopted and gain < 0), practical_harm=bool(adopted and gain < -h),
                           meaningful_gain=bool(adopted and gain >= h))
            rows.append(out)
    return rows
