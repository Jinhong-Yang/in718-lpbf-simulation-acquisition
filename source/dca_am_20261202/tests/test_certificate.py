import numpy as np
rng = np.random.default_rng(0)

def g(y, a, d):                      # pointwise gain |y-a| - |y-a-d|
    return np.abs(y - a) - np.abs(y - a - d)

def g_clip(y, a, d):                 # P1 closed form
    s = np.sign(d)
    return np.clip(s * (2*y - 2*a - d), -np.abs(d), np.abs(d))

def lb_interval(lo, hi, a, d, w):    # P2
    return np.sum(w * g(np.where(d > 0, lo, hi), a, d))

def lb_offset(B, c, r, a, d, w, s=None):   # P3 (scaled offsets s>0), exact via breakpoints
    s = np.ones_like(a) if s is None else s
    base = c - np.sign(d) * r
    bp = np.concatenate([(a - base) / s, (a + d - base) / s])
    cand = np.concatenate([[-B, B], bp[(bp > -B) & (bp < B)]])
    return min(np.sum(w * g(base + s*b, a, d)) for b in cand)

def radius(c, r, a, d, w, s=None):   # exact B*: nearest |beta| with f(beta) <= 0 (f piecewise linear)
    s = np.ones_like(a) if s is None else s
    f = lambda b: np.sum(w * g(c - np.sign(d)*r + s*b, a, d))
    if f(0.0) <= 0: return 0.0
    base = c - np.sign(d) * r
    bp = np.unique(np.concatenate([(a - base) / s, (a + d - base) / s, [0.0]]))
    best = np.inf
    for side in (+1, -1):
        pts = np.sort(bp[side*bp >= 0] * side)          # distances along this side
        pts = np.concatenate([[0.0], pts[pts > 0], [pts.max() + 1.0 if pts.size else 1.0]])
        for t0, t1 in zip(pts[:-1], pts[1:]):
            f0, f1 = f(side*t0), f(side*t1)
            if f1 <= 0:                                  # linear on [t0,t1]
                best = min(best, t0 + (t1 - t0) * f0 / (f0 - f1) if f0 > 0 else t0)
                break
    assert np.isfinite(best), "LB stays positive beyond all breakpoints"
    return best

def cert_P5(a1, D, t, klo, B, E, w, s=None):     # P5: LB for adopted correction t*D (t > 0, klo > 0)
    if t <= 0 or klo <= 0: return -np.inf
    s = np.ones_like(a1) if s is None else s
    return lb_offset(B, a1 + klo*D, np.zeros_like(a1), a1, t*D, w, s) - 2*E

def cert_P5_best(a1, D, khat, klo, B, E, w, s=None):  # registered grid for t
    grid = (klo, 0.5*(klo + khat), khat)
    vals = [cert_P5(a1, D, t, klo, B, E, w, s) for t in grid]
    j = int(np.argmax(vals)); return grid[j], vals[j]

# P1
y, a, d = rng.normal(0, 10, 10**5), rng.normal(0, 5, 10**5), rng.normal(0, 3, 10**5)
assert np.max(np.abs(g(y, a, d) - g_clip(y, a, d))) < 1e-12
# P2 validity, midpoint iff, Cor 2a, Cor 2b, P2'
for _ in range(2000):
    n = rng.integers(1, 30); w = rng.dirichlet(np.ones(n))
    a, d = rng.normal(0, 5, n), rng.normal(0, 3, n)
    lo = rng.normal(0, 6, n); hi = lo + rng.exponential(4, n)
    Y = lo + (hi - lo) * rng.random((200, n))
    assert ((w * g(Y, a, d)).sum(1) >= lb_interval(lo, hi, a, d, w) - 1e-12).all()
    lb_i = g(np.where(d > 0, lo, hi), a, d); mid = a + d/2
    assert np.all((lb_i > 1e-12) == np.where(d > 0, lo > mid, hi < mid))
    inside = (lo <= a) & (a <= hi); assert np.allclose(lb_i[inside], -np.abs(d[inside]))
    r = rng.exponential(2, n); c = a + d
    lb_c = g(np.where(d > 0, c - r, c + r), a, d)
    assert np.all((lb_c > 1e-12) == (np.abs(d) > 2*r))
    U = rng.random(n) < 0.3; yy = lo + (hi - lo) * rng.random(n); yy[U] = rng.normal(0, 30, U.sum())
    assert np.sum(w*g(yy, a, d)) >= np.sum(w[~U]*lb_i[~U]) - np.sum(w[U]*np.abs(d[U])) - 1e-12
# P3 two-sided vs grid, monotone, large-B limit, LB(B)>0 <=> B*>B
for _ in range(300):
    n = rng.integers(1, 20); w = rng.dirichlet(np.ones(n))
    a, d = rng.normal(0, 5, n), rng.normal(0, 3, n)
    c = a + d + rng.normal(0, 2, n); r = rng.exponential(1, n); B = rng.exponential(3)
    s = rng.uniform(0.5, 1.5, n)
    grid = np.linspace(-B, B, 4001)
    gm = min(np.sum(w * g(c - np.sign(d)*r + s*b, a, d)) for b in grid)
    lb = lb_offset(B, c, r, a, d, w, s)
    assert lb <= gm + 1e-12 and gm - lb <= 2*np.sum(w*s)*(grid[1]-grid[0]) + 1e-12
    v = [lb_offset(b, c, r, a, d, w, s) for b in np.linspace(0, 10, 30)]
    assert np.all(np.diff(v) <= 1e-12)
    assert lb_offset(1e4, c, r, a, d, w, s) <= -abs(np.sum(w * d)) + 1e-9
    R = radius(c, r, a, d, w, s)
    for B0 in (0.5*R, 0.99*R, 1.01*R + 1e-9, 2*R + 0.1):
        assert (lb_offset(B0, c, r, a, d, w, s) > 1e-12) == (B0 < R - 1e-9) or abs(B0 - R) < 1e-6
# P4 transfer
for _ in range(2000):
    n = rng.integers(1, 30); w = rng.dirichlet(np.ones(n))
    a, d = rng.normal(0, 5, n), rng.normal(0, 3, n)
    yt = rng.normal(0, 6, n); y = yt + rng.normal(0, rng.exponential(4), n)
    G, Gt = np.sum(w * g(y, a, d)), np.sum(w * g(yt, a, d))
    assert G >= Gt - 2*np.sum(w*np.minimum(np.abs(y - yt), np.abs(d))) - 1e-12
# P5: event uses kappa >= klo only; bound valid for every t on the grid; kappa monotonicity
cnt = 0
for _ in range(20000):
    n = rng.integers(1, 40); w = rng.dirichlet(np.ones(n))
    a1 = rng.normal(50, 20, n); D = rng.normal(0, 6, n)
    kh = rng.uniform(0.2, 1.2); klo = max(0.05, kh - rng.uniform(0, 0.5))
    s = a1/np.mean(a1) if rng.random() < 0.5 else np.ones(n)
    B = rng.exponential(2); E = rng.exponential(1.5)
    k = klo + rng.exponential(0.5); beta = rng.uniform(-B, B)
    e = rng.normal(0, 1, n); e = e/np.sum(w*np.abs(e))*E*rng.random()
    y = a1 + k*D + s*beta + e
    for t in (klo, 0.5*(klo + kh), kh):
        assert np.sum(w*g(y, a1, t*D)) >= cert_P5(a1, D, t, klo, B, E, w, s) - 1e-9
    tb, cb = cert_P5_best(a1, D, kh, klo, B, E, w, s)
    assert np.sum(w*g(y, a1, tb*D)) >= cb - 1e-9
    cnt += cb > 0
    ks = np.linspace(-1, 2, 31); vals = [np.sum(w*g(a1 + kk*D + s*beta, a1, kh*D)) for kk in ks]
    assert np.all(np.diff(vals) >= -1e-12)
print("all certificate checks passed; P5 certified cases:", cnt)
