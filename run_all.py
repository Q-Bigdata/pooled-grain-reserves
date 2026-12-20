"""Reproduce the pooled grain reserve analysis, tables and figures.

Usage: python run_all.py
Outputs: output/, figures/ and tables/.
The numerical checks use a fixed seed.
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, linprog, minimize, minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reserve_model as rm  # noqa: E402

OUT = HERE / "output"; OUT.mkdir(exist_ok=True)
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
PRICE = 335.0          # US$ per tonne (Thai 100%B export price, 2007 annual average; FAO Food Outlook, November 2008, Table A23); Mt x US$/t = US$ million
R = {}                 # scalar results, written to results.json and numbers.tex
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ============================================================================ 0. engine tests
def test_engine(seed=20261214, ntests=40):
    """(i) Lemma 1 against a numerical QP for the exporter; (ii) exact best responses
    against a dense grid; (iii) the symmetric closed forms against the engine."""
    rng = np.random.default_rng(seed)
    worst_q, worst_br = 0.0, 0.0
    for _ in range(ntests):
        N = rng.integers(3, 8)
        m = rng.uniform(0.2, 2.0, N); s = m / m.sum(); n = m * rng.uniform(1.0, 20.0, N)
        gamma = rng.uniform(0.0, 1.0)
        eco = rm.Economy(m, s, n, np.full(N, 0.2), np.full(N, rng.uniform(0, 0.05)),
                         rng.uniform(2, 20, N), gamma)
        W = rng.uniform(0, 1, (N, N)); np.fill_diagonal(W, 0)
        B = rm.B_national(W, rng.uniform(0, 0.4))
        r = rng.uniform(0, 1.5, N) * m
        z, q = eco.exposures(r, B); x = z / n
        obj = lambda qq: -(qq @ x - ((qq - s) ** 2 / s).sum() / (2 * gamma))
        res = minimize(obj, s, method="SLSQP", bounds=[(0, 1)] * N,
                       constraints=[dict(type="eq", fun=lambda qq: qq.sum() - 1)],
                       options=dict(ftol=1e-15, maxiter=500))
        worst_q = max(worst_q, np.abs(res.x - q).max())
        i = rng.integers(N); t = rm.best_response(eco, i, r, B, eco.c, eco.h)
        grid = np.linspace(0, 2 * m.max() + 1, 40001)
        f = rm._own_cost_vec(eco, i, grid, B @ r - B[:, i] * r[i], B[:, i], eco.c, eco.h)
        fbest = rm._own_cost(eco, i, t, r, B, eco.c, eco.h)
        worst_br = max(worst_br, fbest - f.min())
    R["test_lemma1_maxdev"] = worst_q; R["test_br_excess"] = worst_br
    assert worst_q < 1e-6 and worst_br < 1e-9, (worst_q, worst_br)
    log(f"engine tests passed: Lemma 1 max dev {worst_q:.1e}; best-response excess {worst_br:.1e}")


# ============================================================================ 1. symmetric benchmark
SYM = dict(N=6, m=1.0, n=1.0, p=0.2, c=0.8, h=0.0)


def sym_closed(kappa, gamma, N=6, m=1.0, n=1.0, p=0.2, c=0.8, h=0.0, alpha=0.0):
    beta = 1 + (N - 1) * kappa; g = gamma / (N * n); phi = (N - 1) * (1 - kappa) / N
    bt = (1 - alpha) * beta + alpha * N
    rSO = (p * bt / N - h) / c
    rNE = (p * ((1 - alpha) * (g * phi * m + 1 / N) + alpha) - h) / (c + (1 - alpha) * p * g * phi * beta)
    zNE = m - beta * rNE
    L = ((rNE - rSO) / rSO) ** 2
    S0 = p * (1 - alpha) * m + p * alpha * N * m
    SSO = S0 - N * c / 2 * rSO ** 2
    return dict(rNE=rNE, rSO=rSO, ratio=rNE / rSO, L=L, PoA=1 + L * (S0 - SSO) / SSO, zNE=zNE,
                cap_slack=zNE - 2 * p / (N * c), xSO=1 - beta * rSO / m)


def sym_economy(gamma, alpha=0.0, N=6, m=1.0, n=1.0, p=0.2, c=0.8, h=0.0):
    return rm.Economy(np.full(N, m), np.full(N, 1 / N), np.full(N, n), np.full(N, p),
                      np.full(N, h), np.full(N, c), gamma, alpha)


def B_sym(N, kappa):
    return np.eye(N) + kappa * (np.ones((N, N)) - np.eye(N))


def symmetric_section():
    N, p, c = SYM["N"], SYM["p"], SYM["c"]
    # (a) closed forms against the engine
    dev = 0.0
    for gamma in (0.0, 0.5, 1.0):
        for kappa in (0.0, 0.1, 0.3):
            for alpha in (0.0, 0.3):
                eco = sym_economy(gamma, alpha); B = B_sym(N, kappa)
                rNE, inf = rm.nash(eco, B); rSO, _ = rm.planner_fast(eco, B)
                cf = sym_closed(kappa, gamma, alpha=alpha)
                dev = max(dev, abs(rNE - cf["rNE"]).max(), abs(rSO - cf["rSO"]).max())
    R["test_sym_closed_form_dev"] = dev
    assert dev < 1e-6, dev
    log(f"symmetric closed forms match engine (max dev {dev:.1e})")
    # (b) curves for Figure 1
    rows = []
    for gamma in (0.0, 0.5, 1.0):
        for kappa in np.round(np.linspace(0, 0.6, 121), 4):
            d = sym_closed(kappa, gamma); rows.append(dict(gamma=gamma, kappa=kappa, **d))
    curves = pd.DataFrame(rows); curves.to_csv(OUT / "symmetric_curves.csv", index=False)
    R["sym_min_cap_slack"] = curves.cap_slack.min()
    k0 = sym_closed(0.0, 1.0); R["sym_ratio_k0_g1"] = k0["ratio"]; R["sym_L_k0_g1"] = k0["L"]; R["sym_PoA_k0_g1"] = k0["PoA"]
    R["sym_L_k05_g1"] = sym_closed(0.5, 1.0)["L"]; R["sym_L_k05_g0"] = sym_closed(0.5, 0.0)["L"]
    for gamma in (0.5, 1.0):
        R[f"sym_kappahat_g{gamma}"] = brentq(lambda k: sym_closed(k, gamma)["ratio"] - 1, 1e-9, 0.6)
    # (c) pool decomposition (Theorem 4) with kappa_N = theta*w = 0.2*0.5, channel reach w = 0.5
    theta, w = 0.2, 0.5; bN = 1 + (N - 1) * theta * w
    rowsP = []
    for gamma in (0.0, 0.5, 1.0):
        eps = sym_closed(theta * w, gamma); eps = eps["rNE"] - eps["rSO"]
        coord = N * c / 2 * eps ** 2
        for eta in np.round(np.linspace(0, 1, 101), 3):
            bC = 1 + (N - 1) * eta * w; bP = 1 + (N - 1) * eta
            rowsP.append(dict(gamma=gamma, eta=eta, coordination=coord,
                              commitment=p ** 2 * (bC ** 2 - bN ** 2) / (2 * N * c),
                              reach=p ** 2 * (bP ** 2 - bC ** 2) / (2 * N * c)))
        rad = bN ** 2 - (N * c * eps / p) ** 2
        R[f"sym_etastar_full_g{gamma}"] = (np.sqrt(max(rad, 0)) - 1) / (N - 1) if rad > 1 else 0.0
        R[f"sym_etastar_chan_g{gamma}"] = ((np.sqrt(max(rad, 0)) - 1) / ((N - 1) * w)) if rad > 1 else 0.0
    poolsym = pd.DataFrame(rowsP); poolsym.to_csv(OUT / "symmetric_pool.csv", index=False)
    # engine check of the decomposition at eta = 0.5, gamma = 0.5
    eco = sym_economy(0.5); S0 = eco.S0()
    rNE, _ = rm.nash(eco, B_sym(N, theta * w)); eP, _ = rm.planner_fast(eco, B_sym(N, 0.5))
    lhs = eco.system_cost(rNE, B_sym(N, theta * w)) - eco.system_cost(eP, B_sym(N, 0.5))
    row = poolsym[(poolsym.gamma == 0.5) & (poolsym.eta == 0.5)].iloc[0]
    R["test_decomp_dev"] = abs(lhs - (row.coordination + row.commitment + row.reach))
    assert R["test_decomp_dev"] < 1e-8
    # (d) earmark payment sigma* (Theorem 5) and its engine check
    rowsS = []
    for alpha in (0.0, 0.25, 0.5):
        for gamma in np.round(np.linspace(0, 1, 51), 3):
            eta = 0.5; bP = 1 + (N - 1) * eta; bt = (1 - alpha) * bP + alpha * N
            eSO = p * bt / (N * c); xt = 1 - bP * eSO
            phiP = (1 - eta) * (N - 1) / N
            sig = (1 - alpha) * p / N * (bP - 1 - gamma * phiP * xt)
            rowsS.append(dict(alpha=alpha, gamma=gamma, sigma=sig, eSO=eSO))
    sigsym = pd.DataFrame(rowsS); sigsym.to_csv(OUT / "symmetric_sigma.csv", index=False)
    dev = 0.0
    for alpha, gamma in ((0.0, 0.5), (0.25, 1.0), (0.5, 0.0)):
        rr = sigsym[(sigsym.alpha == alpha) & (sigsym.gamma == gamma)].iloc[0]
        eco = sym_economy(gamma, alpha)
        e, _ = rm.nash(eco, B_sym(N, 0.5), h_priv=eco.h - rr.sigma)
        dev = max(dev, abs(e - rr.eSO).max())
    R["test_sigma_dev"] = dev; assert dev < 1e-7
    R["sym_sigma_g0"] = sigsym.query("alpha==0 and gamma==0").sigma.iloc[0]
    R["sym_sigma_g1"] = sigsym.query("alpha==0 and gamma==1").sigma.iloc[0]
    log("symmetric benchmark done")
    return curves, poolsym, sigsym


# ============================================================================ 2. calibration helpers
CAL = pd.read_csv(HERE / "data" / "calibration_data.csv")
CAL["fao_avg_kt"] = 500 * (CAL.fao_imports_2006_Mt + CAL.fao_imports_2007_Mt)
CAL.loc[CAL.fao_avg_kt.isna(), "fao_avg_kt"] = CAL.imports_2007_kt   # Singapore: not in FAO tables


def dist_W(df, d0=2000.0):
    lat, lon = np.radians(df.lat.values), np.radians(df.lon.values)
    cosang = (np.sin(lat)[:, None] * np.sin(lat)[None, :]
              + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.cos(lon[:, None] - lon[None, :]))
    d = 6371.0 * np.arccos(np.clip(cosang, -1, 1))
    W = np.exp(-d / d0); np.fill_diagonal(W, 0.0)
    return W


BASE = dict(lev="U", cost="U", h0=0.05, gamma=0.5, psi=0.1, Pi=2.0, k=0.2, alpha=0.0,
            mcol="imports_2007_kt", theta=0.1, eta=0.5, d0=2000.0, members="net6")


def make(spec):
    df = CAL[CAL.net_importer_2007 == 1] if spec["members"] == "net6" else CAL
    df = df.reset_index(drop=True)
    m = df[spec["mcol"]].values / 1000.0; s = m / m.sum(); Uu = df.utilization_2007_08_Mt.values
    N = len(m)
    n = {"m": m, "U": Uu, "vol": np.full(N, m.max())}[spec["lev"]]
    scale = {"m": m, "U": Uu, "uniform": np.full(N, m.mean())}[spec["cost"]]
    nu = {"m": 0.15, "U": 0.02, "uniform": 0.15}[spec["cost"]]
    c = spec["k"] / (nu * scale)
    eco = rm.Economy(m, s, n, np.full(N, spec["psi"] * spec["Pi"]), np.full(N, spec["h0"]), c,
                     spec["gamma"], spec["alpha"], names=list(df.iso))
    return eco, dist_W(df, spec["d0"])


def val(eco, r, B):
    return (eco.S0() - eco.system_cost(r, B)) * PRICE


def plan(eco, B, idx=None, r_fixed=None, warm=None):
    """Planner for members idx (others fixed). Quick local solves from several starts, with a
    local saturation-pattern polish when a member is fully covered."""
    N = eco.N; idx = list(range(N)) if idx is None else list(idx)
    rf = np.zeros(N) if r_fixed is None else np.array(r_fixed, float)

    def full(x):
        r = rf.copy(); r[idx] = np.maximum(x, 0); return r

    obj = lambda x: eco.member_costs(full(x), B)[1][idx].sum()
    starts = [np.zeros(len(idx)), np.full(len(idx), 0.1)] + ([np.asarray(warm, float)[idx]] if warm is not None else [])
    best = None
    for x0 in starts:
        res = minimize(obj, x0, method="L-BFGS-B", bounds=[(0, None)] * len(idx),
                       options=dict(ftol=1e-15, gtol=1e-12, maxiter=5000))
        if best is None or res.fun < best.fun:
            best = res
    r = full(best.x)
    if np.any(eco.m - B @ r <= 1e-9):          # a kink is active: polish on neighbouring patterns
        r2, _ = rm.planner_fast(eco, B, idx=idx, r_fixed=rf, starts=[r])
        if obj(r2[idx]) < obj(r[idx]):
            r = r2
    return r


def sigma_member(eco, B, e):
    """Corollary 1: per-ton payments that make e an equilibrium (unsaturated e)."""
    z, q = eco.exposures(e, B); delta = np.diag(eco.K @ B)
    return eco.h + eco.c * e - eco.p * ((1 - eco.alpha) * (delta * z + q) + eco.alpha)


def sigma_external(eco, B, e):
    z, q = eco.exposures(e, B); KB = eco.K @ B; N = eco.N
    out = np.zeros(N)
    for i in range(N):
        out[i] = (1 - eco.alpha) * sum(eco.p[j] * (B[j, i] * q[j] + KB[j, i] * z[j]) for j in range(N) if j != i)
    return out


def certified(info):
    return bool(info["converged"] and np.isfinite(info["br_residual"]) and info["br_residual"] <= 1e-10)


def check(info, what):
    """Safeguard: refuse to report an equilibrium that did not converge or fails its certificate."""
    if not certified(info):
        raise RuntimeError(f"{what}: no certified equilibrium (converged={info['converged']}, "
                           f"best-response residual={info['br_residual']:.2e})")


EPSILON_USD = 1.0


def deviation_gains(eco, B, r, sigma):
    """Maximum annual saving in USD for each member at a uniform payment.
    Enumerate all kinks and stationary points directly from the cost coefficients.
    The last interval is unbounded above. Fixed dues cancel in each comparison.
    """
    hp = eco.h - sigma
    gains = []
    for i in range(eco.N):
        col = B[:, i]
        raw = eco.m - B @ r + col * r[i]
        cuts = np.divide(raw, col, out=np.zeros_like(raw), where=col > 0)
        knots = sorted({0.0, *cuts[cuts > 0], eco.m[i]})
        candidates = knots + [r[i]]
        for lo, hi in zip(knots, knots[1:] + [np.inf]):
            # Within this interval z(t) = a - d*t.
            active = (cuts > lo) | ((col == 0) & (raw > 0))
            a, d = raw * active, col * active
            weight = eco.p[i] * (1 - eco.alpha)
            curvature = eco.c[i] + 2 * weight * d[i] * (eco.K[i] @ d)
            slope = hp[i] - weight * (d[i] * (eco.s[i] + eco.K[i] @ a) + a[i] * (eco.K[i] @ d))
            if lo < eco.m[i]:
                slope -= eco.p[i] * eco.alpha
            if curvature > 0 and lo < -slope / curvature < hi:
                candidates.append(-slope / curvature)
        costs = rm._own_cost_vec(eco, i, np.array(candidates), eco.m - raw, col, eco.c, hp)
        gains.append((costs[len(knots)] - costs.min()) * PRICE * 1e6)
    return np.array(gains)


def payment_trial(eco, B, sigma, warm=None):
    """Apply the same payoff test at optimized and fixed payments.
    For a two-cycle, require both endpoints to pass and rank by the lower value.
    """
    hp = eco.h - sigma
    r, info = rm.nash(eco, B, h_priv=hp, r0=warm, maxit=500)
    profiles = [(r, info)]
    if info["termination"] == "two_cycle":
        profiles.append(rm.nash(eco, B, h_priv=hp, r0=r, maxit=1))
    gains = np.array([deviation_gains(eco, B, x, sigma) for x, _ in profiles])
    values = np.array([val(eco, x, B) for x, _ in profiles])
    worst = float(gains.max())
    valid = bool(np.isfinite(values).all() and np.isfinite(worst) and worst <= EPSILON_USD)
    k = int(values.argmin())
    details = dict(info, epsilon_pass=valid, max_gain_usd=worst, high_value=float(values.max()),
                   br_residual=max(item["br_residual"] for _, item in profiles))
    return profiles[k][0], details, float(values[k]) if valid else None


def best_uniform_sigma(eco, B, warm):
    """Search for the highest-value uniform payment among certified trial equilibria."""
    bounds = (-0.15, 0.4)
    cache = {}

    def score(sigma):
        if sigma not in cache:
            pledges, info, value = payment_trial(eco, B, sigma, warm)
            cache[sigma] = (pledges, info, value)
        value = cache[sigma][2]
        # A bounded, order-preserving score puts failed trials outside the valid range.
        return np.arctan(-value) if value is not None else 2.0

    minimize_scalar(score, bounds=bounds, method="bounded", options=dict(xatol=1e-5))
    score(0.0)
    # A flat zero-pledge segment or a failed trial can conceal a better certified region.
    grid = np.linspace(*bounds, 111)
    scores = [score(sigma) for sigma in grid]
    for i, value in enumerate(scores):
        left = scores[i - 1] if i else np.inf
        right = scores[i + 1] if i + 1 < len(grid) else np.inf
        if value < 2.0 and value <= min(left, right) and value < max(left, right):
            interval = (grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)])
            minimize_scalar(score, bounds=interval, method="bounded", options=dict(xatol=1e-6))

    feasible = [(sigma, state) for sigma, state in cache.items() if state[2] is not None]
    if not feasible:
        raise RuntimeError("uniform payment search found no certified equilibrium")
    sigma, (pledges, info, value) = max(feasible, key=lambda trial: trial[1][2])
    failed = sum(value is None for _, _, value in cache.values())
    return sigma, pledges, value, dict(info, uncertified_trials=failed)


def analyze(spec, full_output=False):
    eco, W = make(spec)
    Bn = rm.B_national(W, spec["theta"])
    Bc = rm.B_pool(W, spec["eta"], "channels"); Bf = rm.B_pool(W, spec["eta"], "full")
    rNE, infN = rm.nash(eco, Bn)
    check(infN, "national Nash")
    rSO = plan(eco, Bn, warm=rNE); eC = plan(eco, Bc, warm=rSO); eF = plan(eco, Bf, warm=eC)
    e0, inf0 = rm.nash(eco, Bf, r0=eF)
    check(inf0, "voluntary pledges without payment")
    sig, eV, vV, full_info = best_uniform_sigma(eco, Bf, eF)
    sigC, eVC, vVC, channel_info = best_uniform_sigma(eco, Bc, eC)
    out = dict(vNE=val(eco, rNE, Bn), vSO=val(eco, rSO, Bn), vChan=val(eco, eC, Bc), vFull=val(eco, eF, Bf),
               vAccessFull=val(eco, rNE, Bf), vAccessChan=val(eco, rNE, Bc),
               vVol0=val(eco, e0, Bf), sigma_u=sig, vVolSig=vV, sigma_u_chan=sigC, vVolSigChan=vVC,
               totNE=1000 * rNE.sum(), totSO=1000 * rSO.sum(), totChan=1000 * eC.sum(), totFull=1000 * eF.sum(),
               convNE=infN["converged"], brNE=infN["br_residual"], convV=full_info["converged"],
               brV=full_info["br_residual"], brVChan=channel_info["br_residual"],
               payment_stop=full_info["termination"], max_gain_usd=full_info["max_gain_usd"],
               max_gain_chan_usd=channel_info["max_gain_usd"], vVolSig_high=full_info["high_value"],
               payment_stop_chan=channel_info["termination"],
               rejected_sigma=full_info["uncertified_trials"], rejected_sigma_chan=channel_info["uncertified_trials"],
               satFull=",".join(eco.names[j] for j in np.where(eco.m - Bf @ eF <= 1e-9)[0]))
    out["L"] = (out["vSO"] - out["vNE"]) / out["vSO"] if out["vSO"] > 1e-12 else np.nan
    if full_output:
        return out, dict(eco=eco, W=W, Bn=Bn, Bc=Bc, Bf=Bf, rNE=rNE, rSO=rSO, eC=eC, eF=eF, e0=e0, eV=eV, eVC=eVC)
    return out


# ============================================================================ 3. coalitions
def coalition_equilibrium(eco, W, S, spec, reach, warm=None, rounds=60):
    """Partition {S, singletons}: S coordinates its earmarks in a pool (reach), outsiders best respond."""
    S = sorted(S); N = eco.N; out_ = [i for i in range(N) if i not in S]
    B = rm.B_pool(W, spec["eta"], reach, members=S, theta=spec["theta"]) if len(S) > 1 else rm.B_national(W, spec["theta"])
    r = np.zeros(N) if warm is None else np.array(warm, float)
    for _ in range(rounds):
        r_old = r.copy()
        if len(S) > 1:
            r = plan(eco, B, idx=S, r_fixed=r, warm=r)
        else:
            r[S[0]] = rm.best_response(eco, S[0], r, B, eco.c, eco.h)
        for i in out_:
            r[i] = rm.best_response(eco, i, r, B, eco.c, eco.h)
        if np.abs(r - r_old).max() < 1e-10:
            break
    return r, B, eco.member_costs(r, B)[1]


def coalition_section(spec, reach):
    eco, W = make(spec); N = eco.N
    rNE, _ = rm.nash(eco, rm.B_national(W, spec["theta"]))
    CNE = eco.member_costs(rNE, rm.B_national(W, spec["theta"]))[1]
    rows, cost = [], {}
    for k in range(2, N + 1):
        for S in itertools.combinations(range(N), k):
            r, B, C = coalition_equilibrium(eco, W, S, spec, reach, warm=rNE)
            cost[S] = C[list(S)].sum()
            rows.append(dict(coalition="+".join(eco.names[i] for i in S), size=k,
                             system_value=(eco.S0() - C.sum()) * PRICE,
                             members_gain=(CNE[list(S)].sum() - C[list(S)].sum()) * PRICE,
                             outsiders_gain=(CNE.sum() - CNE[list(S)].sum() - (C.sum() - C[list(S)].sum())) * PRICE,
                             **{f"gain_{eco.names[i]}": (CNE[i] - C[i]) * PRICE for i in range(N)}))
    for i in range(N):
        cost[(i,)] = CNE[i]
    df = pd.DataFrame(rows).sort_values("system_value", ascending=False)
    # core of the cost game c(S) (partition {S, singletons}); F = 0
    subsets = [S for S in cost if len(S) < N]
    A = np.array([[1.0 if i in S else 0.0 for i in range(N)] for S in subsets]); b = np.array([cost[S] for S in subsets])
    lp = linprog(-np.ones(N), A_ub=A, b_ub=b, bounds=[(None, None)] * N, method="highs")
    grand = cost[tuple(range(N))]
    core_gap = (grand + lp.fun) * PRICE      # > 0: grand-coalition cost exceeds what sub-coalitions guarantee
    exit_cost = {}
    for i in range(N):
        S = tuple(j for j in range(N) if j != i)
        r, B, C = coalition_equilibrium(eco, W, S, spec, reach, warm=rNE)
        exit_cost[eco.names[i]] = C[i]
    return df, core_gap, exit_cost, CNE, eco


# ============================================================================ 4. logit robustness
class LogitEconomy(rm.Economy):
    def exposures(self, r, B):
        z = np.maximum(self.m - B @ r, 0.0); x = z / self.n
        w = self.s * np.exp(self.gamma * (x - x.max())); return z, w / w.sum()


def logit_check(spec):
    eco_q, W = make(spec)
    eco = LogitEconomy(eco_q.m, eco_q.s, eco_q.n, eco_q.p, eco_q.h, eco_q.c, eco_q.gamma, eco_q.alpha, eco_q.names)
    Bn = rm.B_national(W, spec["theta"]); Bc = rm.B_pool(W, spec["eta"], "channels"); Bf = rm.B_pool(W, spec["eta"], "full"); N = eco.N

    def br(i, r, B, hp):
        f = lambda t: (lambda rr: hp[i] * t + 0.5 * eco.c[i] * t * t + eco.loss(rr, B)[0][i])(np.where(np.arange(N) == i, t, r))
        grid = np.linspace(0, 3 * eco.m[i] + 0.5, 601); k = np.argmin([f(t) for t in grid])
        lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, 600)]
        return minimize_scalar(f, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-11)).x

    def nash(B, hp, r0):
        r = np.array(r0, float)
        for _ in range(500):
            old = r.copy()
            for i in range(N):
                r[i] = br(i, r, B, hp)
            if np.abs(r - old).max() < 1e-9:
                break
        return r
    v = lambda r, B: (eco.S0() - eco.system_cost(r, B)) * PRICE
    rNE = nash(Bn, eco.h, np.zeros(N)); rSO = plan(eco, Bn, warm=rNE); eC = plan(eco, Bc, warm=rSO); eF = plan(eco, Bf, warm=rSO)
    vNE, vSO, vChan, vFull = v(rNE, Bn), v(rSO, Bn), v(eC, Bc), v(eF, Bf)
    return dict(vNE=vNE, vSO=vSO, vChan=vChan, vFull=vFull, reach_share=(vFull - vChan) / (vFull - vNE),
                totNE=1000 * rNE.sum(), totSO=1000 * rSO.sum())


# ============================================================================ 5. figures
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
                         "font.family": "DejaVu Sans", "xtick.direction": "out", "ytick.direction": "out"})
    return plt


COL = {0.0: "#7A7A7A", 0.5: "#3B75AF", 1.0: "#C2571A"}
DASH = {0.0: (0, (1, 1.5)), 0.5: (0, (4, 2)), 1.0: "solid"}


def fig1(curves):
    plt = style()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for g in (0.0, 0.5, 1.0):
        d = curves[curves.gamma == g]
        lab = r"$\gamma=0$ (non-strategic)" if g == 0 else rf"$\gamma={g:g}$"
        ax[0].plot(d.kappa, d.ratio, color=COL[g], ls=DASH[g], lw=1.5, label=lab)
        ax[1].plot(d.kappa, 100 * d.L, color=COL[g], ls=DASH[g], lw=1.5)
        if g > 0:
            kh = R[f"sym_kappahat_g{g}"]
            ax[0].plot([kh], [1.0], "o", mfc="white", mec=COL[g], ms=5, zorder=5)
    ax[0].axhline(1, color="#6B6B6B", lw=0.6)
    ax[0].set(xlabel=r"Commercial re-export coverage $\kappa=\theta w$", ylabel="Nash / coordinated reserve")
    ax[1].set(xlabel=r"Commercial re-export coverage $\kappa=\theta w$", ylabel=r"Value loss $L$ (%)")
    ax[0].set_title("Over-stocking turns into under-stocking")
    ax[1].set_title("Both distortions dissipate value")
    ax[0].legend(loc="upper right")
    for a, l in zip(ax, "ab"):
        a.text(-0.03, 1.035, l, transform=a.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")
        a.margins(x=0.02)
    fig.tight_layout(w_pad=2.5)
    return fig


def fig2(poolsym, sigsym):
    plt = style()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    d = poolsym[poolsym.gamma == 0.5]; sc = 1.0 / (SYM["p"] * SYM["m"])  # share of the no-reserve cost p*m
    base = d.coordination.values * sc
    ax[0].fill_between(d.eta, 0, base, color="#9DB9D6", label="Coordination")
    ax[0].fill_between(d.eta, base, base + d.commitment.values * sc, color="#3B75AF", label="Commitment")
    ax[0].fill_between(d.eta, base + d.commitment.values * sc, base + (d.commitment + d.reach).values * sc,
                       color="#C2571A", alpha=0.85, label="Reach")
    ax[0].axhline(0, color="#6B6B6B", lw=0.6)
    ax[0].set(xlabel=r"Release share $\eta$", ylabel="Cost saving vs national Nash\n(share of no-reserve cost)")
    ax[0].set_title("Reach carries most of the gain")
    ax[0].legend(loc="upper left")
    ls = {0.0: "solid", 0.25: (0, (4, 2)), 0.5: (0, (1, 1.5))}
    for a_ in (0.0, 0.25, 0.5):
        e = sigsym[sigsym.alpha == a_]
        ax[1].plot(e.gamma, e.sigma / SYM["p"], color="#3B75AF", ls=ls[a_], lw=1.5,
                   label=rf"common-shock share $\alpha={a_:g}$")
        ax[1].text(0.5, (e.sigma / SYM["p"]).iloc[25] + 0.012, rf"$\alpha={a_:g}$", ha="center", va="bottom",
                   fontsize=8, color="#2F5F8F")
    ax[1].set(xlabel=r"Exporter's targeting sensitivity $\gamma$", ylabel=r"Earmark payment $\sigma^*/p$")
    ax[1].set_title(r"Payment falls with $\gamma$ and $\alpha$")
    for a, l in zip(ax, "ab"):
        a.text(-0.03, 1.035, l, transform=a.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")
        a.margins(x=0.02)
    fig.tight_layout(w_pad=2.5)
    return fig


def fig3(det, names):
    plt = style()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1]))
    x = np.arange(len(names)); wd = 0.2
    series = [("National Nash", det["rNE"], "#9A9A9A", ""), ("Coordinated, national", det["rSO"], "#5C5C5C", "///"),
              ("Pooled, full reach", det["eF"], "#3B75AF", ""), ("Voluntary + payment", det["eV"], "#C2571A", "...")]
    for k, (lab, v, col, hat) in enumerate(series):
        ax[0].bar(x + (k - 1.5) * wd, 1000 * v, wd, color=col, hatch=hat, edgecolor="white", lw=0.3, label=lab)
    ax[0].set_xticks(x, names); ax[0].set_ylabel("Reserve or earmark (kt)")
    ax[0].set_title("Pooling moves stock into the large importers")
    ax[0].legend(loc="upper right", ncol=1)
    labs = ["National\nNash", "Coord.\nnational", "Channel\npool", "Full\npool", "Volun-\ntary"]
    vals = [R["vNE"], R["vSO"], R["vChan"], R["vFull"], R["vVolSig"]]
    cols = ["#9A9A9A", "#5C5C5C", "#7FA7CF", "#3B75AF", "#C2571A"]
    ax[1].bar(range(5), vals, color=cols, width=0.65)
    for i, v in enumerate(vals):
        ax[1].text(i, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax[1].set_xticks(range(5), labs, fontsize=7); ax[1].set_ylabel("Value created (US$ million / year)")
    ax[1].set_title("Value comes from reach")
    ax[1].set_ylim(0, max(vals) * 1.15)
    for a, l in zip(ax, "ab"):
        a.text(-0.03, 1.035, l, transform=a.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")
    fig.tight_layout(w_pad=2.0)
    return fig


def fig4(coal_full, coal_chan):
    plt = style()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=False)
    for a, df, ttl in ((ax[0], coal_full, "Full-reach pools"), (ax[1], coal_chan, "Channel-constrained pools")):
        sub = df[df["size"] < df["size"].max()]
        jit = (np.arange(len(sub)) % 7 - 3) * 0.03
        a.scatter(sub["size"] + jit, sub.system_value, s=12, color="#7FA7CF", edgecolor="none")
        g = df[df["size"] == df["size"].max()]
        a.scatter(g["size"], g.system_value, s=30, color="#C2571A", zorder=5)
        a.annotate("all six", (g["size"].iloc[0], g.system_value.iloc[0]), xytext=(-8, -3), ha="right",
                   textcoords="offset points", fontsize=7, color="#A8481A")
        a.axhline(R["vNE"], color="#6B6B6B", lw=0.6, ls=(0, (4, 2)))
        a.text(6.35, R["vNE"], "national\nNash", va="center", ha="left", fontsize=7, color="#6B6B6B")
        a.set(xlabel="Members in the pool", ylabel="System value (US$ million / year)")
        a.set_title(ttl); a.set_xticks(range(2, 7)); a.set_xlim(1.6, 6.3)
    for a, l in zip(ax, "ab"):
        a.text(-0.03, 1.035, l, transform=a.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")
    fig.tight_layout(w_pad=2.5)
    return fig


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png")


# ============================================================================ 6. main
def side_stock_gains(eco, e, Bp, Bn):
    """Maximum cost saving from national stocks, holding all pledges fixed."""
    e = np.asarray(e, dtype=float)
    residual = eco.m - Bp @ e
    gains = np.zeros(eco.N)
    for i in range(eco.N):
        col = Bn[:, i]
        end = max(0., eco.m[i] - e[i])
        # Split where any remaining exposure reaches zero. The common
        # shortage disappears at end and holding cost increases beyond it.
        cuts = sorted({0., end} | {a / b for a, b in zip(residual, col)
                                  if b > 0 and 0 < a < b * end})
        def cost(u):
            z = np.maximum(residual - col * u, 0.)
            q = eco.s[i] + eco.K[i] @ z
            t = e[i] + u
            return (eco.h[i] * t + .5 * eco.c[i] * t**2
                    + eco.p[i] * ((1 - eco.alpha) * q * z[i]
                                  + eco.alpha * max(0., eco.m[i] - t)))
        candidates = cuts.copy()
        for lo, hi in zip(cuts, cuts[1:]):
            mid = (lo + hi) / 2
            z = np.maximum(residual - col * mid, 0.)
            q = eco.s[i] + eco.K[i] @ z
            dz = -col * (z > 0)
            dq = eco.K[i] @ dz
            weight = eco.p[i] * (1 - eco.alpha)
            slope = (eco.h[i] + eco.c[i] * (e[i] + mid) - eco.p[i] * eco.alpha
                     + weight * (q * dz[i] + dq * z[i]))
            curvature = eco.c[i] + 2 * weight * dq * dz[i]
            if curvature > 0:
                vertex = mid - slope / curvature
                if lo < vertex < hi:
                    candidates.append(vertex)
        gains[i] = cost(0.) - min(map(cost, candidates))
    return gains


def main(make_figures=True):
    test_engine()
    curves, poolsym, sigsym = symmetric_section()

    # ---------------- baseline calibration
    out, det = analyze(BASE, full_output=True)
    R.update(out)
    eco, W, Bn, Bf, Bc = det["eco"], det["W"], det["Bn"], det["Bf"], det["Bc"]
    R["coordination"] = R["vSO"] - R["vNE"]; R["commitment"] = R["vChan"] - R["vSO"]; R["reach"] = R["vFull"] - R["vChan"]
    R["S0"] = eco.S0() * PRICE
    names = eco.names; N = eco.N
    sig_i = sigma_member(eco, Bf, det["eF"]); sig_x = sigma_external(eco, Bf, det["eF"])
    eI, infI = rm.nash(eco, Bf, h_priv=eco.h - sig_i, r0=det["eF"])
    R["test_member_sigma_impl"] = np.abs(eI - det["eF"]).max(); R["test_member_sigma_extern"] = np.abs(sig_i - sig_x).max()
    dN = rm.diagnostics(eco, Bn); dF = rm.diagnostics(eco, Bf)
    R.update(nat_min_diag=dN["min_diag"], nat_dd=dN["dd_margin"], nat_rho=dN["rho"], pool_min_diag=dF["min_diag"],
             pool_dd=dF["dd_margin"], pool_rho=dF["rho"], pool_min_minor=dF["min_minor"])
    zF, qF = eco.exposures(det["eF"], Bf)
    side = eco.p * (1 - eco.alpha) * (np.diag(eco.K @ Bn) - np.diag(eco.K @ Bf)) * zF
    # proportional cost-sharing benchmark: varsigma = 0.40
    e40, inf40 = rm.nash(eco, Bf, c_priv=0.6 * eco.c, r0=det["eF"])
    R["v_varsigma040"] = val(eco, e40, Bf); R["minA_varsigma040"] = np.diag(rm.lcp_matrix(eco, Bf, 0.6 * eco.c)).min()
    CNE = eco.member_costs(det["rNE"], Bn)[1]; CF = eco.member_costs(det["eF"], Bf)[1]
    CV = eco.member_costs(det["eV"], Bf, h_priv=eco.h - R["sigma_u"])[0]
    # dues under unanimity: O_i = C_i^NE; F = 0
    priv_I = eco.member_costs(det["eF"], Bf, h_priv=eco.h - sig_i)[0]
    cross = np.array([sum(sig_i[k] * det["eF"][k] for k in range(N) if k != i) / (N - 1) for i in range(N)])
    surplus = CNE.sum() - CF.sum()
    tau = CNE - surplus / N - (priv_I + cross)
    member = pd.DataFrame({
        "imports_kt": 1000 * eco.m, "util_Mt": eco.n, "share_s": eco.s,
        "rNE_kt": 1000 * det["rNE"], "rSO_kt": 1000 * det["rSO"], "eChan_kt": 1000 * det["eC"],
        "eFull_kt": 1000 * det["eF"], "eVol0_kt": 1000 * det["e0"], "eVolSig_kt": 1000 * det["eV"],
        "qNE": eco.exposures(det["rNE"], Bn)[1], "qFull": qF,
        "own_defl_nat": np.diag(eco.K @ Bn), "own_defl_pool": np.diag(eco.K @ Bf),
        "A_ii_pool": np.diag(rm.lcp_matrix(eco, Bf)),
        "sigma_i": sig_i, "side_stock_bound": side, "no_side_stock": side_stock_gains(eco, det["eF"], Bf, Bn) <= 1e-12,
        "gain_full_before_dues_USDm": (CNE - CF) * PRICE, "gain_voluntary_USDm": (CNE - CV) * PRICE,
        "tau_USDm": tau * PRICE}, index=names)
    member.to_csv(OUT / "member_table.csv")
    R["sigma_i_min"], R["sigma_i_max"] = sig_i.min(), sig_i.max()
    R["n_losers_full"] = int((CNE - CF < 0).sum())
    R["no_side_all"] = bool(member.no_side_stock.all())
    log("baseline:", {k: round(v, 4) for k, v in out.items() if isinstance(v, float)})

    # Philippine full-loss stress test (supply available to the Philippines if it loses its whole requirement)
    iP = names.index("PHL")
    rows = []
    for lab, r, B in (("National Nash", det["rNE"], Bn), ("Coordinated national", det["rSO"], Bn),
                      ("Channel pool", det["eC"], Bc), ("Full-reach pool", det["eF"], Bf),
                      ("Voluntary + payment", det["eV"], Bf)):
        own = r[iP]; inbound = (B @ r)[iP] - own
        rows.append(dict(regime=lab, own_kt=1000 * own, inbound_kt=1000 * inbound,
                         total_kt=1000 * (own + inbound), total_stock_kt=1000 * r.sum(),
                         shortfall_kt=1000 * max(eco.m[iP] - own - inbound, 0)))
    pd.DataFrame(rows).to_csv(OUT / "stress_test_PHL.csv", index=False)

    # ---------------- sensitivity (each row changes one thing from BASE)
    variants = [("Baseline", {}), ("No carrying cost (h=0)", dict(h0=0.0)), ("High carrying cost (h=0.10)", dict(h0=0.10)),
                ("Weak targeting (gamma=0.25)", dict(gamma=0.25)), ("Strong targeting (gamma=1)", dict(gamma=1.0)),
                ("Leverage: share of imports (n=m)", dict(lev="m")), ("Leverage: volume (n=max m)", dict(lev="vol")),
                ("Storage cost scaled by imports", dict(cost="m")), ("Uniform storage cost", dict(cost="uniform")),
                ("Commercial release theta=0.05", dict(theta=0.05)), ("Commercial release theta=0.20", dict(theta=0.2)),
                ("Pool release eta=0.25", dict(eta=0.25)), ("Pool release eta=0.75", dict(eta=0.75)),
                ("Common shocks alpha=0.25", dict(alpha=0.25)), ("Common shocks alpha=0.50", dict(alpha=0.5)),
                ("Distance decay 1000 km", dict(d0=1000.0)), ("Distance decay 4000 km", dict(d0=4000.0)),
                ("Imports: FAO 2006-07 average", dict(mcol="fao_avg_kt")), ("Imports: USDA 2008", dict(mcol="imports_2008_kt")),
                ("Adds China and Vietnam", dict(members="all8"))]
    srows = []
    for lab, ch in variants:
        spec = dict(BASE, **ch)
        o, detail = analyze(spec, full_output=True)
        _, fixed_info, fixed = payment_trial(detail["eco"], detail["Bf"], R["sigma_u"], detail["eF"])
        if fixed is None:
            raise RuntimeError(f"Fixed payment fails the payoff test for {lab}")
        o["conv_fixed_sigma"] = fixed_info["converged"]
        o["fixed_stop"] = fixed_info["termination"]
        o["br_fixed_sigma"] = fixed_info["br_residual"]
        o["max_gain_fixed_usd"] = fixed_info["max_gain_usd"]
        o["v_fixed_sigma"] = fixed
        o["v_fixed_high"] = fixed_info["high_value"]
        o["regret_fixed_pct"] = 100 * (1 - fixed / o["vVolSig"])
        o["regret_min_pct"] = 100 * (1 - o["v_fixed_high"] / o["vVolSig"])
        o["regret_max_pct"] = 100 * (1 - fixed / o["vVolSig_high"])
        srows.append(dict(variant=lab, **o)); log("variant:", lab, round(o["vNE"], 3), round(o["vFull"], 3))
    sens = pd.DataFrame(srows); sens.to_csv(OUT / "sensitivity.csv", index=False)
    R["sens_L_max"] = sens.L.max(); R["sens_L_nm"] = sens.loc[sens.variant.str.contains("n=m"), "L"].iloc[0]
    R["sens_reach_share_min"] = ((sens.vFull - sens.vChan) / (sens.vFull - sens.vNE)).min()
    R["sens_regret_max"] = sens.regret_fixed_pct.max()

    # gamma x theta map of the direction of the national distortion
    grid = []
    for g in (0.25, 0.5, 0.75, 1.0):
        for th in (0.0, 0.05, 0.1, 0.2, 0.3):
            for lev in ("U", "m"):
                spec = dict(BASE, gamma=g, theta=th, lev=lev); eco_g, W_g = make(spec); Bg = rm.B_national(W_g, th)
                rN, _ = rm.nash(eco_g, Bg); rS = plan(eco_g, Bg, warm=rN)
                grid.append(dict(gamma=g, theta=th, lev=lev, totNE=1000 * rN.sum(), totSO=1000 * rS.sum(),
                                 L=(val(eco_g, rS, Bg) - val(eco_g, rN, Bg)) / max(val(eco_g, rS, Bg), 1e-12)))
    pd.DataFrame(grid).to_csv(OUT / "gamma_theta_map.csv", index=False)
    log("gamma x theta map done")

    # ---------------- coalitions and the core
    coal = {}
    for reach in ("full", "channels"):
        df, gap, exitc, CNE_, eco_c = coalition_section(BASE, reach)
        df.to_csv(OUT / f"coalitions_{reach}.csv", index=False); coal[reach] = df
        R[f"core_gap_{reach}"] = gap
        R[f"best_coalition_{reach}"] = df.iloc[0].coalition; R[f"best_coalition_value_{reach}"] = df.iloc[0].system_value
        R[f"grand_value_{reach}"] = df[df["size"] == N].system_value.iloc[0]
        R[f"grand_rank_{reach}"] = int(np.where(df["size"].values == N)[0][0]) + 1
        ex = pd.DataFrame({"exit_cost": pd.Series(exitc) * PRICE, "NE_cost": CNE_ * PRICE}, index=names)
        ex["exit_minus_NE"] = ex.exit_cost - ex.NE_cost; ex.to_csv(OUT / f"unilateral_exit_{reach}.csv")
        R[f"exit_worse_than_NE_{reach}"] = int((ex.exit_minus_NE > 0).sum())
        log(f"coalitions ({reach}) done: core gap {gap:.4f}, best {df.iloc[0].coalition}")

    # core and best coalition across specifications
    crow = []
    for lab, ch in (("Baseline", {}), ("No carrying cost (h=0)", dict(h0=0.0)), ("Strong targeting (gamma=1)", dict(gamma=1.0)),
                    ("Leverage: share of imports (n=m)", dict(lev="m")), ("n=m and gamma=1", dict(lev="m", gamma=1.0)),
                    ("Leverage: volume (n=max m)", dict(lev="vol")), ("Common shocks alpha=0.25", dict(alpha=0.25))):
        for reach in ("full", "channels"):
            df, gap, exitc, _, _ = coalition_section(dict(BASE, **ch), reach)
            crow.append(dict(variant=lab, reach=reach, core_gap=gap, core_empty=gap > 1e-9,
                             grand_value=df[df["size"] == N].system_value.iloc[0],
                             best_coalition=df.iloc[0].coalition, best_value=df.iloc[0].system_value))
    pd.DataFrame(crow).to_csv(OUT / "core_variants.csv", index=False)
    log("core across variants done")

    # ---------------- logit targeting
    lg = logit_check(BASE); R.update({f"logit_{k}": v for k, v in lg.items()})
    log("logit check done", lg)

    # ---------------- write
    R["runtime_s"] = time.time() - T0
    json.dump({k: (v if not isinstance(v, (np.floating, np.integer, np.bool_)) else v.item()) for k, v in R.items()},
              open(OUT / "results.json", "w"), indent=1, default=str)
    write_macros()
    if make_figures:
        save(fig1(curves), "fig1_symmetric_distortion"); save(fig2(poolsym, sigsym), "fig2_pool_design")
        save(fig3(det, names), "fig3_calibration"); save(fig4(coal["full"], coal["channels"]), "fig4_coalitions")
    import runpy
    runpy.run_path(str(HERE / "make_tables.py"), run_name="__main__")
    log("all done")
    return curves, poolsym, sigsym, det, coal


def write_macros():
    words = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))

    def name(k):
        return "R" + "".join(words.get(ch, ch) for ch in k.replace(".", "_").title() if ch.isalnum())
    lines = ["% generated by run_all.py -- do not edit"]
    for k, v in R.items():
        if isinstance(v, (bool, np.bool_)):
            continue
        if isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(v):
            dig = 3 if abs(v) < 10 else 2
            lines.append(rf"\newcommand{{\{name(k)}}}{{{v:.{dig}f}}}  % {k}")
        elif isinstance(v, str):
            lines.append(rf"\newcommand{{\{name(k)}}}{{{v.replace('+', '--')}}}  % {k}")
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
