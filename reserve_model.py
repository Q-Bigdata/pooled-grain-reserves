"""
Model engine for national stockpiling and pooled grain reserves.

Physical model (used for every reported number):
  coverage            y = B r
  uncovered exposure  z = max(m - B r, 0)              (capped: unused grain has no value)
  leverage            x_i = z_i / n_i, with n_i >= m_i  (n = m: share of imports; n = U: share of
                                                        consumption; n = max(m): volume)
  targeting           q = s + K z,  K = gamma (diag(s) - s s') diag(1/n)   (Lemma 1)
  member cost         C_i = h_i r_i + c_i r_i^2 / 2 - subsidy_i(r_i)
                            + p_i [ (1 - alpha) q_i z_i + alpha (m_i - r_i)^+ ]
alpha is the share of episodes that are common shocks (all members hit, only own stock usable).
"""
import itertools
import numpy as np
from scipy.optimize import minimize

TOL = 1e-11


# ----------------------------------------------------------------------------- primitives
def K_matrix(s, n, gamma):
    return gamma * (np.diag(s) - np.outer(s, s)) @ np.diag(1.0 / n)


class Economy:
    """Container for one parameterization. All quantities in Mt and model money units."""

    def __init__(self, m, s, n, p, h, c, gamma, alpha=0.0, names=None):
        self.m = np.asarray(m, float); self.s = np.asarray(s, float); self.n = np.asarray(n, float)
        self.p = np.asarray(p, float); self.h = np.asarray(h, float); self.c = np.asarray(c, float)
        self.gamma = float(gamma); self.alpha = float(alpha)
        self.N = len(self.m); self.names = names if names is not None else [str(i) for i in range(self.N)]
        assert np.all(self.n >= self.m - 1e-12), "leverage normalizer must be >= requirement"
        self.K = K_matrix(self.s, self.n, self.gamma)

    # targeted-episode exposures, targeting and member costs
    def exposures(self, r, B):
        z = np.maximum(self.m - B @ r, 0.0)
        q = self.s + self.K @ z
        return z, q

    def loss(self, r, B):
        z, q = self.exposures(r, B)
        own = np.maximum(self.m - r, 0.0)
        return self.p * ((1 - self.alpha) * q * z + self.alpha * own), z, q

    def holding(self, r):
        return self.h * r + 0.5 * self.c * r**2

    def member_costs(self, r, B, c_priv=None, h_priv=None):
        """Private costs (with private holding slopes) and resource costs (true slopes)."""
        L, z, q = self.loss(r, B)
        cp = self.c if c_priv is None else c_priv
        hp = self.h if h_priv is None else h_priv
        private = hp * r + 0.5 * cp * r**2 + L
        resource = self.holding(r) + L
        return private, resource, z, q

    def system_cost(self, r, B):
        return self.member_costs(r, B)[1].sum()

    def S0(self):
        """System cost without reserves (q = s because K m = 0 when n = m; general formula)."""
        return self.system_cost(np.zeros(self.N), np.eye(self.N))


# ----------------------------------------------------------------------------- best responses
def _own_cost(eco, i, t, r, B, cp, hp):
    rr = r.copy(); rr[i] = t
    L, _, _ = eco.loss(rr, B)
    return hp[i] * t + 0.5 * cp[i] * t * t + L[i]


def _own_cost_vec(eco, i, ts, base, col, cp, hp):
    """Member i's cost at own reserve levels ts (array), others fixed (coverage base + col*t)."""
    y = base[:, None] + col[:, None] * ts[None, :]
    z = np.maximum(eco.m[:, None] - y, 0.0)
    qi = eco.s[i] + eco.K[i] @ z
    own = np.maximum(eco.m[i] - ts, 0.0)
    L = eco.p[i] * ((1 - eco.alpha) * qi * z[i] + eco.alpha * own)
    return hp[i] * ts + 0.5 * cp[i] * ts**2 + L


def best_response(eco, i, r, B, cp, hp):
    """Exact global minimizer of member i's cost over t >= 0.
    The cost is continuous and quadratic between breakpoints where some exposure hits zero,
    so we fit the quadratic on each piece from three evaluations and minimize piece by piece."""
    col = B[:, i]
    base = B @ r - col * r[i]
    with np.errstate(divide="ignore", invalid="ignore"):
        tj = np.where(col > 1e-14, (eco.m - base) / col, -1.0)
    bps = [0.0] + [t for t in tj if t > 0]
    if eco.alpha > 0:
        bps.append(eco.m[i])
    bps = sorted(set(bps))
    upper = bps[-1] + max(1.0, bps[-1])
    if cp[i] > 0 and hp[i] < 0:
        unconst = -hp[i] / cp[i]
        upper = max(upper, unconst + max(1.0, unconst))
    bps.append(upper)                           # beyond the last breakpoint: convex holding + constant
    a = np.array(bps[:-1]); b = np.array(bps[1:]); keep = b - a > 1e-14; a, b = a[keep], b[keep]
    ts = np.concatenate([a, 0.5 * (a + b), b])
    fs = _own_cost_vec(eco, i, ts, base, col, cp, hp)
    k = len(a)
    fa, fm, fb = fs[:k], fs[k:2 * k], fs[2 * k:]
    # quadratic through (a,fa),(mid,fm),(b,fb): curvature and vertex
    hw = 0.5 * (b - a)
    curv = (fa - 2 * fm + fb) / (2 * hw**2)           # second-derivative / 2
    slope_mid = (fb - fa) / (2 * hw)
    with np.errstate(divide="ignore", invalid="ignore"):
        tv = np.where(curv > 1e-15, 0.5 * (a + b) - slope_mid / (2 * curv), np.nan)
    inside = (tv > a) & (tv < b)
    cands = np.concatenate([[0.0], a, b, tv[inside]])
    fc = _own_cost_vec(eco, i, cands, base, col, cp, hp)
    return float(cands[np.argmin(fc)])


def nash(eco, B, c_priv=None, h_priv=None, r0=None, tol=1e-12, maxit=20000):
    """Gauss-Seidel iteration of exact best responses. Returns (r, info)."""
    cp = eco.c if c_priv is None else np.asarray(c_priv, float)
    hp = eco.h if h_priv is None else np.asarray(h_priv, float)
    r = np.zeros(eco.N) if r0 is None else np.array(r0, float)
    converged = False
    termination = "iteration_limit"
    two_sweeps_ago = None
    repeated_sweeps = 0
    for it in range(maxit):
        previous = r.copy()
        delta = 0.0
        for i in range(eco.N):
            t = best_response(eco, i, r, B, cp, hp)
            delta = max(delta, abs(t - r[i])); r[i] = t
        if delta < tol:
            converged = True
            termination = "fixed_point"
            break
        if two_sweeps_ago is not None and delta > 1e-10:
            # At a coverage boundary, the two sides can prescribe different private optima.
            repeat = np.max(np.abs(r - two_sweeps_ago)) <= tol
            repeated_sweeps = repeated_sweeps + 1 if repeat else 0
            if repeated_sweeps == 3:
                termination = "two_cycle"
                break
        else:
            repeated_sweeps = 0
        two_sweeps_ago = previous
    # certificate: every member is at a global best response
    resid = max(abs(best_response(eco, i, r, B, cp, hp) - r[i]) for i in range(eco.N))
    return r, dict(converged=converged, iterations=it + 1, br_residual=resid, termination=termination)


# ----------------------------------------------------------------------------- planner
def _pattern_qp(eco, B, idx, rf, sat, x0):
    N = eco.N

    def full(x):
        r = rf.copy(); r[idx] = x; return r

    def obj(x):
        return eco.member_costs(full(x), B)[1][idx].sum()

    cons = []
    for j in range(N):
        if j in sat:
            cons.append(dict(type="ineq", fun=lambda x, j=j: (B[j] @ full(x)) - eco.m[j]))
        else:
            cons.append(dict(type="ineq", fun=lambda x, j=j: eco.m[j] - (B[j] @ full(x))))
    res = minimize(obj, x0, method="SLSQP", bounds=[(0, None)] * len(idx), constraints=cons,
                   options=dict(ftol=1e-15, maxiter=1000))
    x = np.maximum(res.x, 0)
    feas = all(c["fun"](x) >= -1e-8 for c in cons)
    return (obj(x), full(x)) if feas else (np.inf, None)


def planner_fast(eco, B, idx=None, r_fixed=None, starts=None):
    """Multi-start minimization of the continuous piecewise-quadratic cost, then a polishing
    QP on the saturation pattern found and on all patterns that differ by one member."""
    N = eco.N
    idx = list(range(N)) if idx is None else list(idx)
    rf = np.zeros(N) if r_fixed is None else np.array(r_fixed, float)

    def full(x):
        r = rf.copy(); r[idx] = x; return r

    def obj(x):
        return eco.member_costs(full(np.maximum(x, 0)), B)[1][idx].sum()

    x_inits = [np.zeros(len(idx)), np.full(len(idx), 0.05), np.full(len(idx), 0.2)]
    if starts:
        x_inits += [np.asarray(s0, float)[idx] for s0 in starts]
    best = (np.inf, None, set())
    for x0 in x_inits:
        res = minimize(obj, x0, method="L-BFGS-B", bounds=[(0, None)] * len(idx),
                       options=dict(ftol=1e-15, gtol=1e-12, maxiter=5000))
        r = full(np.maximum(res.x, 0))
        z = eco.m - B @ r
        sat = set(np.where(z <= 1e-9)[0])
        f = obj(res.x)
        if f < best[0]:
            best = (f, r, sat)
    sat0 = best[2]
    pats = [sat0] + [sat0 ^ {j} for j in range(N)]
    for sat in pats:
        f, r = _pattern_qp(eco, B, idx, rf, sat, best[1][idx])
        if f < best[0] - 1e-13:
            best = (f, r, sat)
    return best[1], dict(objective=best[0], saturated=sorted(best[2]))


def planner(eco, B, idx=None, r_fixed=None, starts=None):
    """Minimize the (sub)system cost of members idx over their reserves, others fixed.
    Enumerates targeted-saturation patterns: on each pattern the objective is quadratic and the
    region is polyhedral, solved by SLSQP; the best feasible solution is returned."""
    N = eco.N
    idx = list(range(N)) if idx is None else list(idx)
    rf = np.zeros(N) if r_fixed is None else np.array(r_fixed, float)

    def full(x):
        r = rf.copy(); r[idx] = x; return r

    def obj(x):
        r = full(x)
        return eco.member_costs(r, B)[1][idx].sum()

    best = None
    patterns = []
    for k in range(N + 1):
        patterns += list(itertools.combinations(range(N), k))
    x_init = [np.zeros(len(idx))] + ([np.asarray(s0, float)[idx] for s0 in starts] if starts else [])
    for sat in patterns:
        sat = set(sat)
        cons = []
        for j in range(N):
            row = B[j]
            if j in sat:
                cons.append(dict(type="ineq", fun=lambda x, j=j: (B[j] @ full(x)) - eco.m[j]))
            else:
                cons.append(dict(type="ineq", fun=lambda x, j=j: eco.m[j] - (B[j] @ full(x))))
        # quick feasibility screen: saturating j requires enough reach
        if sat:
            reach = B[np.ix_(list(sat), idx)].sum(axis=1)
            if np.any(reach <= 1e-12):
                continue
        for x0 in x_init:
            res = minimize(obj, x0, method="SLSQP", bounds=[(0, None)] * len(idx), constraints=cons,
                           options=dict(ftol=1e-14, maxiter=500))
            x = np.maximum(res.x, 0)
            r = full(x)
            feas = all(c["fun"](x) >= -1e-8 for c in cons)
            if not feas:
                continue
            f = obj(x)
            if best is None or f < best[0] - 1e-13:
                best = (f, r, sat)
    return best[1], dict(objective=best[0], saturated=sorted(best[2]))


# ----------------------------------------------------------------------------- coverage matrices
def B_national(W, theta):
    B = np.eye(W.shape[0]) + theta * W.T          # B[i, j] = theta * w_ji
    np.fill_diagonal(B, 1.0)
    return B


def B_pool(W, eta, reach="full", lam=None, members=None, theta=0.0):
    """Coverage for a pool among `members` (default all). Off-diagonal entry i<-j:
       full reach:   eta                (pool provides logistics to every member)
       channels:     eta * w_ji         (pool uses existing trade channels)
       lam (optional, length N): release to target i scaled by lam_i in [0, 1].
       Pairs not both in the pool keep national commercial coverage theta * w_ji."""
    N = W.shape[0]
    members = set(range(N)) if members is None else set(members)
    B = np.eye(N)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            if i in members and j in members:
                base = eta if reach == "full" else eta * W[j, i]
                B[i, j] = base * (1.0 if lam is None else lam[i])
            else:
                B[i, j] = theta * W[j, i]
    return B


# ----------------------------------------------------------------------------- linear algebra diagnostics
def lcp_matrix(eco, B, c_priv=None):
    """Matrix A of the unsaturated (affine) region, alpha = 0 case plus own common-shock slope."""
    cp = eco.c if c_priv is None else c_priv
    KB = eco.K @ B
    D = np.diag(np.diag(KB)); Bd = np.diag(np.diag(B)); P = np.diag(eco.p * (1 - eco.alpha))
    return np.diag(cp) + P @ (D + Bd @ eco.K) @ B


def diagnostics(eco, B, c_priv=None):
    A = lcp_matrix(eco, B, c_priv)
    d = np.diag(A); off = np.abs(A).sum(1) - np.abs(d)
    own_deflection = np.diag(eco.K @ B)
    P = np.diag(eco.p * (1 - eco.alpha))
    Q = np.diag(eco.c) + B.T @ (P @ eco.K + eco.K.T @ P) @ B
    minors = [np.linalg.det(A[np.ix_(I, I)]) for k in range(1, eco.N + 1)
              for I in itertools.combinations(range(eco.N), k)]
    return dict(min_diag=d.min(), dd_margin=(d - off).min(), rho=(off / d).max(),
                own_deflection=own_deflection, min_minor=min(minors), Q_min_eig=np.linalg.eigvalsh(0.5 * (Q + Q.T)).min(),
                symA_min_eig=np.linalg.eigvalsh(0.5 * (A + A.T)).min())
