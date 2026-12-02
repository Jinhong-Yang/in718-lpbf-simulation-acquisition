"""Exact shared-offset curves for the retrospective multitrack diagnostics, in micrometres."""
import numpy as np


def absolute_curve(points, mass, x):
    order = np.argsort(points)
    p, w = points[order], mass[order]
    cumulative_w = np.r_[0., np.cumsum(w)]
    cumulative_wp = np.r_[0., np.cumsum(w*p)]
    k = np.searchsorted(p, x, side="right")
    return x*(2*cumulative_w[k]-cumulative_w[-1]) + cumulative_wp[-1]-2*cumulative_wp[k]


def offset_diagnostic(low, high, base, delta, weights, B):
    """Coordinate interval extremum, followed by an exact sweep of one shared offset."""
    low, high, base, delta, weights = map(lambda v: np.asarray(v,dtype=float), (low,high,base,delta,weights))
    if (not np.isfinite(np.r_[low,high,base,delta,weights,B]).all() or np.any(low>high)
            or B<0 or np.any(weights<0) or not np.isclose(weights.sum(),1)):
        raise ValueError("Invalid campaign envelope or weights")
    worst = np.where(delta>0,low,high)-base
    knots_a = -worst
    knots_p = delta-worst
    x = np.unique(np.r_[knots_a,knots_p,-B,B,0.])
    f = absolute_curve(knots_a,weights,x)-absolute_curve(knots_p,weights,x)
    f[np.abs(f)<1.e-10] = 0.
    middle = np.searchsorted(x,0.)
    lb = float(np.min(f[(x>=-B)&(x<=B)]))
    if f[middle] <= 0:
        return lb, 0.
    crossings = []
    for u,v in [(x[middle:],f[middle:]),(-x[middle::-1],f[middle::-1])]:
        hits = np.flatnonzero(v<=0)
        if len(hits):
            i = int(hits[0])
            crossings.append(float(u[i-1]+(u[i]-u[i-1])*v[i-1]/(v[i-1]-v[i])))
    if not crossings:
        raise ArithmeticError("Opposite far-offset limits imply a finite zero")
    return lb, min(crossings)


def gain(target, base, delta, weights):
    return (np.abs(target-base)-np.abs(target-base-delta)) @ weights


def evaluate(theta, measured, base, delta, weights):
    """One theta row is a coherent physical configuration held across every campaign coordinate."""
    if theta.ndim != 2 or theta.shape[1] != len(measured) or not np.isfinite(theta).all():
        raise ValueError("Missing physical parameter setting or target coordinate")
    curve = gain(theta, base, delta, weights)
    actual = float(gain(measured,base,delta,weights))
    return {"theta_gains":curve,"measured_gain_um":actual,"m4_adopt":bool(curve.min()>0),
            "minimum_theta_gain_um":float(curve.min()),"maximum_theta_gain_um":float(curve.max()),
            "realized_if_gated_um":actual if curve.min()>0 else 0.}
