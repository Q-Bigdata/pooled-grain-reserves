"""make_tables.py -- writes the LaTeX tables of the manuscript and e-companion from output/*.csv.
Usage: python make_tables.py [target_folder]   (default: ./tables); run_all.py calls it at the end"""
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
TGT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "tables"
TGT.mkdir(parents=True, exist_ok=True)


def f(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    t = f"{x:.{d}f}"
    return "$-$" + t[1:] if t.startswith("-") and float(t) != 0 else t.lstrip("-")


s = pd.read_csv(OUT / "sensitivity.csv")
rows = []


def pretty(t):
    t = re.sub(r"\b(gamma|theta|eta|alpha)=([0-9.]+)", lambda m: f"$\\{m.group(1)}={m.group(2)}$", t)
    t = re.sub(r"\bh=([0-9.]+)", r"$h=\1$", t)
    return t.replace("(n=max m)", "($n=\\max m$)").replace("(n=m)", "($n=m$)").replace("n=m and", "$n=m$ and").replace("2006-07", "2006--07")


def format_sens_row(r):
    gain = r.vFull - r.vNE
    reach = (r.vFull - r.vChan) / gain if gain > 1e-9 else np.nan
    direc = "--" if r.totSO < 1e-9 else ("+" if r.totNE > r.totSO + 1e-9 else "$-$")
    L = r.L if r.vSO > 1e-9 else np.nan
    mark = "" if r.convV and r.conv_fixed_sigma else r"$^{\dagger}$"
    return (f"{pretty(r.variant)}{mark} & {f(r.vNE)} & {f(r.vSO)} & {f(100*L,1)} & {direc} & {f(r.vChan)} & {f(r.vFull)} & "
            f"{f(100*reach,0)} & {f(r.sigma_u)} & {f(100*r.vVolSig/r.vFull,1)} & {f(r.regret_fixed_pct,1)} \\\\")


for _, r in s.iterrows():
    rows.append(format_sens_row(r))
hdr = (r"\begin{tabular}{@{}lrrrcrrrrrr@{}}" "\n\\toprule\n"
       r"Specification & \multicolumn{2}{c}{National} & $L$ (\%) & Dir. & \multicolumn{2}{c}{Pool} & Reach & $\sigma^*$ & Capt. & Regret \\"
       "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){6-7}" "\n"
       r" & Nash & Coord. & & & Channel & Full & (\%) & & (\%) & (\%) \\" "\n\\midrule\n")
(TGT / "sensitivity.tex").write_text(hdr + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# Main text: selected sensitivity specifications + non-quadratic logit targeting
MAIN_VARIANTS = [
    "Baseline",
    "Leverage: share of imports (n=m)",
    "Strong targeting (gamma=1)",
    "Commercial release theta=0.20",
    "Pool release eta=0.25",
    "Common shocks alpha=0.50",
    "Adds China and Vietnam",
]
by_variant = {r.variant: r for _, r in s.iterrows()}
main_rows = [format_sens_row(by_variant[v]) for v in MAIN_VARIANTS if v in by_variant]
res_path = OUT / "results.json"
if res_path.exists():
    res = json.loads(res_path.read_text())
    if "logit_vNE" in res:
        l_L = 100 * (res["logit_vSO"] - res["logit_vNE"]) / res["logit_vSO"]
        if "logit_totNE" in res and "logit_totSO" in res:
            l_dir = "+" if res["logit_totNE"] > res["logit_totSO"] + 1e-9 else "$-$"
        else:
            l_dir = "$-$"
        main_rows.append(
            f"Logit targeting & {f(res['logit_vNE'])} & {f(res['logit_vSO'])} & {f(l_L,1)} & {l_dir} & "
            f"{f(res['logit_vChan'])} & {f(res['logit_vFull'])} & {f(100*res['logit_reach_share'],0)} & -- & -- & -- \\\\"
        )
(TGT / "sensitivity_main.tex").write_text(hdr + "\n".join(main_rows) + "\n\\bottomrule\n\\end{tabular}\n")

# EC: core across specifications
c = pd.read_csv(OUT / "core_variants.csv")
rows = [f"{pretty(r.variant)} & {r.reach.replace('channels','Channel').replace('full','Full')} & {f(r.core_gap)} & "
        f"{'Empty' if r.core_empty else 'Nonempty'} & {f(r.grand_value)} & {r.best_coalition.replace('+','--')} & {f(r.best_value)} \\\\"
        for _, r in c.iterrows()]
(TGT / "core.tex").write_text(r"\begin{tabular}{@{}llrlrlr@{}}" "\n\\toprule\n"
    r"Specification & Reach & Core gap & Core & Grand pool & Best pool & Value \\" "\n\\midrule\n" + "\n".join(rows) +
    "\n\\bottomrule\n\\end{tabular}\n")

# EC: diagnostics and member detail
m = pd.read_csv(OUT / "member_table.csv", index_col=0)
lines = []
for lab, col, d in (("Own deflection, national $(KB)_{ii}$", "own_defl_nat", 4), ("Own deflection, pool $(KB^P)_{ii}$", "own_defl_pool", 4),
                    ("Own curvature in the pool $A_{ii}$", "A_ii_pool", 3), ("Payment $\\sigma_i$", "sigma_i", 4),
                    ("Side-stock bound of Prop.~\\ref*{main-prop:ir}(c)", "side_stock_bound", 4),
                    ("Fixed dues component $\\tau_i$ (US\\$m)", "tau_USDm", 3),
                    ("Private gain, uniform $\\sigma^*$, after payment (US\\$m)", "gain_voluntary_USDm", 3)):
    lines.append(lab + " & " + " & ".join(f(v, d) for v in m[col].values) + r" \\")
(TGT / "diagnostics.tex").write_text(r"\begin{tabular}{@{}l" + "r" * len(m) + "@{}}\n\\toprule\n & " + " & ".join(m.index) +
                                     r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# EC: gamma x theta map
g = pd.read_csv(OUT / "gamma_theta_map.csv")
rows = []
for lev in ("U", "m"):
    for gam in sorted(g.gamma.unique()):
        d = g[(g.lev == lev) & (g.gamma == gam)].sort_values("theta")
        cells = [("+" if a > b + 1e-9 else "$-$") + f" {100*l:.1f}" for a, b, l in zip(d.totNE, d.totSO, d.L)]
        rows.append(f"{'$n=U$' if lev=='U' else '$n=m$'} & {gam:g} & " + " & ".join(cells) + r" \\")
th = sorted(g.theta.unique())
(TGT / "gamma_theta.tex").write_text(r"\begin{tabular}{@{}ll" + "r" * len(th) + "@{}}\n\\toprule\nLeverage & $\\gamma$ & " +
    " & ".join(f"$\\theta={t:g}$" for t in th) + r" \\" + "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# EC: best coalitions
for reach in ("full", "channels"):
    cf = pd.read_csv(OUT / f"coalitions_{reach}.csv").head(8)
    names = [col[5:] for col in cf.columns if col.startswith("gain_")]
    rows = [f"{r.coalition.replace('+','--')} & {f(r.system_value)} & {f(r.outsiders_gain)} & " +
            " & ".join(f(r[f'gain_{n}']) for n in names) + r" \\" for _, r in cf.iterrows()]
    (TGT / f"coalitions_{reach}.tex").write_text(r"\begin{tabular}{@{}lrr" + "r" * len(names) + "@{}}\n\\toprule\n"
        r"Pool & Value & Outsiders & " + " & ".join(names) + r" \\" + "\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular}\n")
print("tables written to", TGT)
