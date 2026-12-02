"""Evaluate the locked Giorgetti overlap decisions at every distinct value in the 42–48 µm threshold interval."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY / "s2"))
from florence_retrospective import DEST as S2, KEY, METHODS, checked_lock, original_observations, read, record, sha, table

HATCH = np.array([90, 100, 110])
LOW, PRIMARY, HIGH = 42., 45., 48.
OWN = {"M0":"M0", "M1":"M0", "M2":"M1", "M8":"M2", "ellipse":"M0"}


def arrays(frame, cols):
    keys = frame[KEY]
    if keys.duplicated().any() or keys.isna().any().any() or set(frame.hatch) != set(HATCH):
        raise ValueError("Incomplete or duplicate hatch candidates")
    recipes = np.sort(frame.recipe.unique())
    ix = pd.MultiIndex.from_product([recipes, HATCH], names=KEY)
    ordered = frame.set_index(KEY).reindex(ix)
    if ordered[cols].isna().any().any():
        raise ValueError("Every recipe must contain all three hatches")
    fields = {key: ordered[key].to_numpy().reshape(len(recipes), 3) for key in cols}
    return recipes, fields


def boundaries(parts):
    points = np.concatenate([np.ravel(p) for p in parts]).astype(float)
    if not np.isfinite(points).all():
        raise ValueError("Non-finite threshold datum")
    edges = np.unique(np.r_[LOW, PRIMARY, HIGH, points[(points > LOW) & (points < HIGH)]])
    return [(LOW, LOW), *zip(edges[:-1], edges[1:])]


def choose(mask):
    return np.max(mask * HATCH, axis=1)


def decision_bank(pred):
    recipes, p = arrays(pred, METHODS + ["width_ok"])
    committed, summary = {}, []
    for joint in (False, True):
        width = p["width_ok"] if joint else np.ones(p["width_ok"].shape, dtype=bool)
        zones = boundaries([p[m][width] for m in METHODS])
        for _, right in zones:
            for method in METHODS:
                passes = (p[method] >= right) & width
                committed[joint, right, method] = passes
                for recipe, h in zip(recipes, choose(passes)):
                    summary.append((joint, right, method, int(recipe), int(h)))
    frame = pd.DataFrame(summary, columns=["joint_width","right_um","method","recipe","choice_um_or_hold0"])
    return recipes, p, committed, frame


def score(obs, frozen):
    recipes, p, commitments, _ = frozen
    observed_recipes, measured = arrays(obs, ["depth_obs", "width_ok"])
    if not np.array_equal(recipes, observed_recipes):
        raise ValueError("Unmatched measurement and forecast recipe IDs")
    rows, primary, interval_rows = [], [], []
    for joint in (False, True):
        wp = p["width_ok"] if joint else np.ones_like(p["width_ok"], dtype=bool)
        wt = measured["width_ok"] if joint else np.ones_like(measured["width_ok"], dtype=bool)
        zones = boundaries([*[p[m][wp] for m in METHODS], measured["depth_obs"][wt]])
        edges = np.array(sorted({x[1] for x in commitments if x[0] == joint}))
        for left, right in zones:
            needed = float(edges[np.searchsorted(edges, right, side="left")])
            passing = {m: commitments[joint, needed, m] for m in METHODS}
            actual = (measured["depth_obs"] >= right) & wt
            optimum = choose(actual)
            actions = {m: choose(passing[m]) for m in METHODS}
            for m in METHODS:
                evaluated = actions[m]
                matches = evaluated == optimum
                feasible_selected = ((evaluated[:, None] == HATCH) & actual).any(axis=1)
                false_pass = (evaluated > 0) & ~feasible_selected
                false_hold = (evaluated == 0) & (optimum > 0)
                base = actions[OWN[m]]
                base_correct = base == optimum
                changed = evaluated != base
                rescued = matches & ~base_correct
                lost = ~matches & base_correct
                rows.append(dict(joint_width=joint, left_um=float(left), right_um=float(right),
                                 interval="[42,42]" if left == right else "(left,right]", method=m,
                                 recipe_n=len(recipes), regions_n=actual.size, exact=int(matches.sum()),
                                 false_pass=int(false_pass.sum()), false_hold=int(false_hold.sum()),
                                 over=int((evaluated > optimum).sum()), under=int((evaluated < optimum).sum()),
                                 changed_vs_M0=int((evaluated != actions["M0"]).sum()), comparator=OWN[m],
                                 changed_vs_comparator=int(changed.sum()), right_changes=int(rescued.sum()),
                                 wrong_changes=int(lost.sum()), wrong_to_other_wrong=int((changed & ~matches & ~base_correct).sum()),
                                 region_false_pass=int((passing[m] & ~actual).sum()),
                                 region_false_hold=int((~passing[m] & actual).sum())))
                if right in (LOW, PRIMARY, HIGH):
                    for j, recipe in enumerate(recipes):
                        primary.append((joint, right, m, int(recipe), int(evaluated[j]), int(optimum[j]),
                                        bool(matches[j]), bool(false_pass[j]), bool(false_hold[j]),
                                        bool(rescued[j]), bool(lost[j])))
    counts = pd.DataFrame(rows)
    named = ["exact","false_pass","false_hold","changed_vs_comparator","right_changes","wrong_changes","region_false_pass","region_false_hold"]
    for (joint, method), group in counts.groupby(["joint_width","method"]):
        w = (group.right_um - group.left_um) / (HIGH - LOW)
        assert np.isclose(w.sum(), 1.)
        for metric in named:
            interval_rows.append(dict(joint_width=joint, method=method, metric=metric, min_over_closed_interval=int(group[metric].min()),
                                      max_over_closed_interval=int(group[metric].max()), uniform_threshold_mean_count=float(w @ group[metric])))
    details = pd.DataFrame(primary, columns=["joint_width","threshold_um","method","recipe","selected","optimum","exact",
                                            "false_pass","false_hold","right_change_vs_comparator","wrong_change_vs_comparator"])
    return counts, details, pd.DataFrame(interval_rows)


def main():
    _, lineage = checked_lock()
    issuance = S2 / "florence_issuance.json"
    deptheval = S2 / "florence_evaluation.json"
    path = S2 / "florence_issued.csv"
    if not issuance.exists() or not deptheval.exists():
        raise SystemExit("The Florence S2.4 evaluation must precede S5.")
    ins, dep = read(issuance), read(deptheval)
    assert ins["forecasts_sha256"] == sha(path) and ins["upstream_sha256"] == lineage
    assert dep["issuance_sha256"] == sha(issuance) and ins["independent_multitrack_K"] == 0
    assert dep["metrics_sha256"] == sha(S2 / "florence_depth_metrics.csv")
    pred = pd.read_csv(path, float_precision="round_trip")
    assert pred.recipe.nunique() == 25 and len(pred) == 75 and np.array_equal(pred.M2, pred.M8)
    frozen = decision_bank(pred)
    out = HERE / "retrospective"
    before = table(out / "forecast_choice_boundaries.csv", frozen[3])
    record(out / "forecast_choice_lock.json", {"s2_issuance_sha256":sha(issuance), "s2_evaluation_sha256":sha(deptheval),
           "forecast_choices_sha256":before, "S5_program_sha256":sha(Path(__file__)), "rules":["depth","depth and overlap width of at least 20%"],
           "total_recipes":25, "regions":75, "independent_test_campaigns":0})
    truth = original_observations()
    counts, at_thresholds, averaged = score(truth, frozen)
    assert not counts.loc[counts.method.eq("M8"), "changed_vs_comparator"].any()
    result = {name:table(out/name, value) for name, value in [
        ("full_threshold_intervals.csv",counts), ("coupon_decisions_at_42_45_48.csv",at_thresholds),
        ("interval_range_and_mean_counts.csv",averaged)]}
    record(out / "hatch_evaluation.json", {"forecast_choice_lock_sha256":sha(out/"forecast_choice_lock.json"),
           "tables_sha256":result, "original_observation_proof_sha256":dep["original_observation_proof_sha256"],
           "one_exposed_physical_campaign":True, "independent_keyhole_endpoint":"unavailable",
           "threshold_interpretation":"Include the singleton 42 and every following interval open at the left and closed at the right. Fractions across thresholds are sensitivity summaries, not new physical replicates."})
    print("S5 complete for one previously exposed 25-recipe campaign")


if __name__ == "__main__":
    main()
