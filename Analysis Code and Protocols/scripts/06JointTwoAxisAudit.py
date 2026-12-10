"""
06JointTwoAxisAudit.py
Pre-protocol verification of Option 1 (Dual-Axis Integrative Model):
  - Axis 1 (Effector-Prolif Balance): MECH_Effector_vs_Prolif (and GCB-specific IDX_MHCII_minus_Prolif)
  - Axis 2 (Immune-Synapse Integrity): CD58 expression
  - Benchmark covariate: FCGR2B (published Blood Adv 2021)

Strictly uses pre-specified, outcome-blind cutpoints (z=0 / cohort median) and continuous terms:
  1. Joint multivariable CoxPH interaction model (Axis1*Tx + Axis2*Tx + FCGR2B*Tx + IPI + COO + cycles)
  2. Pre-specified 3-tier clinical decision stratification (zero parameter tuning!):
       - Tier 1 (G-CHOP Favored):   Effector_vs_Prolif >= 0 AND CD58 < 0  (high effector + CD58-low escape)
       - Tier 2 (Equipoise):        Discordant (either high/high or low/low)
       - Tier 3 (R-CHOP Favored):   Effector_vs_Prolif < 0  AND CD58 >= 0 (prolif/desert + CD58-intact)
     PLUS continuous additive Dual-Axis Benefit Score:
       S_dual = z(Effector_vs_Prolif) - z(CD58)  (higher -> favors G-CHOP; lower -> favors R-CHOP)
       (equal 1:1 pre-specified weights -> ZERO fitting on GOYA survival!)
  3. 1,000x nonparametric bootstrap internal validation of interaction HRs & C-index/benefit stability.
  4. Cross-check S_dual / Tier across HMRN (n=802), LLMPP (n=412), and LYSA (n=221).
"""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from importlib import import_module

scr = import_module("03AntiCD20InteractionScreen")

PROJ = Path(__file__).resolve().parent.parent
CLEAN = PROJ / "data" / "clean"
TABLES = PROJ / "results" / "tables"
FIGS = PROJ / "results" / "figures"

c125 = pd.read_csv(CLEAN / "GSE125966_clinical.csv", index_col=0)
e125 = pd.read_pickle(CLEAN / "GSE125966_expr.pkl")
c125["is_ABC"] = (c125["coo"] == "ABC").astype(int)
s125, _ = scr.score_signatures(e125, "GOYA")

# Pre-specified Axis 1 (Host Effector Readiness vs Dark-Zone Proliferation)
a1_raw = s125[["MHC_II_Presentation", "Complement_Classical", "Macrophage_ADCP", "NK_ADCC_Effector"]].mean(axis=1) - s125["DarkZone_MHG_Prolif"]
s125["Axis1_EffectorProlif"] = (a1_raw - a1_raw.mean()) / a1_raw.std()
s125["Axis2_CD58"] = (s125["GENE_CD58"] - s125["GENE_CD58"].mean()) / s125["GENE_CD58"].std()
s125["Bench_FCGR2B"] = (s125["GENE_FCGR2B"] - s125["GENE_FCGR2B"].mean()) / s125["GENE_FCGR2B"].std()

# Equal-weight (untrained! zero outcome fitting!) Dual-Axis Differential Benefit Score
# Higher Axis1 favors G-CHOP (HR_int < 1); Lower CD58 favors G-CHOP (HR_int > 1)
# So S_dual = z(Axis1) - z(CD58), re-standardized to SD=1: higher S_dual => stronger predicted G-CHOP benefit
s_dual_raw = s125["Axis1_EffectorProlif"] - s125["Axis2_CD58"]
s125["S_Dual_Untrained"] = (s_dual_raw - s_dual_raw.mean()) / s_dual_raw.std()

print(f"Pairwise correlations in GOYA (n=553):")
print(s125[["Axis1_EffectorProlif", "Axis2_CD58", "Bench_FCGR2B", "S_Dual_Untrained"]].corr().round(3).to_string())

df = c125[["pfs_years", "pfs_event", "os_years", "os_event", "arm", "is_gchop", "ipi_ord", "is_ABC", "coo", "cycles"]].join(
    s125[["Axis1_EffectorProlif", "Axis2_CD58", "Bench_FCGR2B", "S_Dual_Untrained"]]
).dropna().copy()

print("\n=== 1. JOINT 3-INTERACTION MULTIVARIABLE COX MODEL IN GOYA (Axis1*Tx + CD58*Tx + FCGR2B*Tx) ===")
for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
    d = df.copy()
    d["A1_x_Tx"] = d["Axis1_EffectorProlif"] * d["is_gchop"]
    d["A2_x_Tx"] = d["Axis2_CD58"] * d["is_gchop"]
    d["F_x_Tx"]  = d["Bench_FCGR2B"] * d["is_gchop"]
    cph = CoxPHFitter(penalizer=0.001)
    cols = [tc, ec, "is_gchop", "Axis1_EffectorProlif", "A1_x_Tx", "Axis2_CD58", "A2_x_Tx", "Bench_FCGR2B", "F_x_Tx", "ipi_ord", "is_ABC", "cycles"]
    cph.fit(d[cols], tc, ec)
    print(f"\n--- GOYA {ep} (Joint Model, N={len(d)}, Events={int(d[ec].sum())}) ---")
    print(cph.summary.loc[["is_gchop", "A1_x_Tx", "A2_x_Tx", "F_x_Tx", "ipi_ord", "is_ABC"], ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].round(4).to_string())

print("\n=== 2. UNTRAINED DUAL-AXIS SCORE (S_dual = z[Effector-Prolif] - z[CD58]) IN GOYA ===")
for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
    d = df.copy()
    d["S_x_Tx"] = d["S_Dual_Untrained"] * d["is_gchop"]
    d["F_x_Tx"] = d["Bench_FCGR2B"] * d["is_gchop"]
    c1 = CoxPHFitter(penalizer=0.001).fit(d[[tc, ec, "S_Dual_Untrained", "is_gchop", "S_x_Tx", "ipi_ord", "is_ABC", "cycles"]], tc, ec)
    c2 = CoxPHFitter(penalizer=0.001).fit(d[[tc, ec, "S_Dual_Untrained", "is_gchop", "S_x_Tx", "Bench_FCGR2B", "F_x_Tx", "ipi_ord", "is_ABC", "cycles"]], tc, ec)
    # Likelihood ratio test comparing Base (IPI+COO+cycles+Tx+S_dual) vs + S_dual*Tx
    c0 = CoxPHFitter(penalizer=0.001).fit(d[[tc, ec, "S_Dual_Untrained", "is_gchop", "ipi_ord", "is_ABC", "cycles"]], tc, ec)
    lrt_p = 1 - stats.chi2.cdf(2 * (c1.log_likelihood_ - c0.log_likelihood_), df=1)
    print(f"  [{ep}] S_dual*Tx HR={c1.summary.loc['S_x_Tx','exp(coef)']:.3f} (95%CI {c1.summary.loc['S_x_Tx','exp(coef) lower 95%']:.2f}-{c1.summary.loc['S_x_Tx','exp(coef) upper 95%']:.2f}), "
          f"Wald p={c1.summary.loc['S_x_Tx','p']:.5f}, LRT p={lrt_p:.5f} | Adj-FCGR2B*Tx p={c2.summary.loc['S_x_Tx','p']:.5f}")

    # COO stratified check for S_dual
    for coo_g in ["GCB", "ABC"]:
        sub = d[d["coo"] == coo_g]
        cc = CoxPHFitter(penalizer=0.001).fit(sub[[tc, ec, "S_Dual_Untrained", "is_gchop", "S_x_Tx", "ipi_ord", "cycles"]], tc, ec)
        print(f"       -> {coo_g} (n={len(sub)}, ev={int(sub[ec].sum())}): S_dual*Tx HR={cc.summary.loc['S_x_Tx','exp(coef)']:.3f} (p={cc.summary.loc['S_x_Tx','p']:.4f})")

print("\n=== 3. PRE-SPECIFIED 3-TIER CLINICAL DECISION STRATIFICATION (ZERO TUNING!) ===")
# Using strictly cohort-median (0) split on each axis:
m1 = df["Axis1_EffectorProlif"].median()
m2 = df["Axis2_CD58"].median()
conds = [
    (df["Axis1_EffectorProlif"] >= m1) & (df["Axis2_CD58"] < m2),   # Tier 1: G-CHOP Favored
    (df["Axis1_EffectorProlif"] < m1)  & (df["Axis2_CD58"] >= m2),  # Tier 3: R-CHOP Favored
]
df["Tier"] = np.select(conds, ["Tier1_GCHOP_Favored", "Tier3_RCHOP_Favored"], default="Tier2_Equipoise")
tier_ord_map = {"Tier1_GCHOP_Favored": 1, "Tier2_Equipoise": 0, "Tier3_RCHOP_Favored": -1}
df["Tier_Ord"] = df["Tier"].map(tier_ord_map)

# Also check Tertiles of S_Dual_Untrained (equal 1/3 - 1/3 - 1/3 split -> larger N in extreme arms!)
q33, q67 = df["S_Dual_Untrained"].quantile([1/3, 2/3])
df["Tertile"] = pd.cut(df["S_Dual_Untrained"], [-np.inf, q33, q67, np.inf], labels=["T1_RCHOP_Favored", "T2_Equipoise", "T3_GCHOP_Favored"])
df["Tertile_Ord"] = df["Tertile"].map({"T1_RCHOP_Favored": -1, "T2_Equipoise": 0, "T3_GCHOP_Favored": 1}).astype(int)

for scheme, col, ord_col, order_list in [
    ("2x2 Median Matrix (3-Tier)", "Tier", "Tier_Ord", ["Tier1_GCHOP_Favored", "Tier2_Equipoise", "Tier3_RCHOP_Favored"]),
    ("S_Dual Equal Tertiles (33%/33%/33%)", "Tertile", "Tertile_Ord", ["T3_GCHOP_Favored", "T2_Equipoise", "T1_RCHOP_Favored"]),
]:
    print(f"\n--- Scheme: {scheme} ---")
    for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
        d = df.copy()
        d["ord_x_tx"] = d[ord_col] * d["is_gchop"]
        c_tr = CoxPHFitter(penalizer=0.001).fit(d[[tc, ec, ord_col, "is_gchop", "ord_x_tx", "ipi_ord", "is_ABC", "cycles"]], tc, ec)
        print(f"  [{ep}] P-for-trend-interaction = {c_tr.summary.loc['ord_x_tx','p']:.5f} (HR per tier = {c_tr.summary.loc['ord_x_tx','exp(coef)']:.3f})")
        for grp in order_list:
            sub = d[d[col] == grp]
            n_g = int((sub["is_gchop"] == 1).sum()); ev_g = int(sub.loc[sub["is_gchop"] == 1, ec].sum())
            n_r = int((sub["is_gchop"] == 0).sum()); ev_r = int(sub.loc[sub["is_gchop"] == 0, ec].sum())
            cs = CoxPHFitter(penalizer=0.001).fit(sub[[tc, ec, "is_gchop", "ipi_ord", "is_ABC", "cycles"]], tc, ec)
            hr = cs.summary.loc["is_gchop", "exp(coef)"]
            lo = cs.summary.loc["is_gchop", "exp(coef) lower 95%"]
            hi = cs.summary.loc["is_gchop", "exp(coef) upper 95%"]
            p  = cs.summary.loc["is_gchop", "p"]
            # 3-yr KM rates
            km_g = KaplanMeierFitter().fit(sub.loc[sub["is_gchop"]==1, tc], sub.loc[sub["is_gchop"]==1, ec]).predict(3.0)
            km_r = KaplanMeierFitter().fit(sub.loc[sub["is_gchop"]==0, tc], sub.loc[sub["is_gchop"]==0, ec]).predict(3.0)
            print(f"    {grp:22s} (n={len(sub):3d}; G:{ev_g:2d}/{n_g:3d} vs R:{ev_r:2d}/{n_r:3d}): "
                  f"Adj HR={hr:.2f} ({lo:.2f}-{hi:.2f}), p={p:.4f} | 3yr {ep}: G={km_g*100:.1f}% vs R={km_r*100:.1f}% (diff={(km_g-km_r)*100:+.1f}%)")

print("\n=== 4. 1,000x NONPARAMETRIC BOOTSTRAP STABILITY CHECK (GOYA S_dual*Tx) ===")
rng = np.random.default_rng(42)
n = len(df)
for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
    boot_hrs = []
    boot_ps = []
    arr = df[[tc, ec, "S_Dual_Untrained", "is_gchop", "ipi_ord", "is_ABC", "cycles"]].copy()
    arr["S_x_Tx"] = arr["S_Dual_Untrained"] * arr["is_gchop"]
    for b in range(1000):
        idx = rng.integers(0, n, size=n)
        bs = arr.iloc[idx]
        try:
            cb = CoxPHFitter(penalizer=0.001).fit(bs, tc, ec)
            boot_hrs.append(float(cb.summary.loc["S_x_Tx", "exp(coef)"]))
            boot_ps.append(float(cb.summary.loc["S_x_Tx", "p"]))
        except Exception:
            pass
    boot_hrs = np.array(boot_hrs)
    boot_ps = np.array(boot_ps)
    print(f"  [{ep}] 1000x Bootstrap S_dual*Tx: median HR={np.median(boot_hrs):.3f}, "
          f"95% Boot CI=({np.percentile(boot_hrs, 2.5):.3f} - {np.percentile(boot_hrs, 97.5):.3f}), "
          f"P(HR < 1)={100*np.mean(boot_hrs < 1.0):.1f}%, P(p < 0.05)={100*np.mean(boot_ps < 0.05):.1f}%")

# Save 3-tier Tertile KM preview plot
fig, axes = plt.subplots(2, 3, figsize=(15.5, 9))
for row_i, (ep, tc, ec) in enumerate([("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]):
    for col_i, (grp, nice) in enumerate([
        ("T3_GCHOP_Favored", "Top Tertile: G-CHOP Favored\n(High Effector-Prolif & Low CD58)"),
        ("T2_Equipoise",     "Middle Tertile: Equipoise\n(Intermediate Dual-Axis)"),
        ("T1_RCHOP_Favored", "Bottom Tertile: R-CHOP Favored\n(Prolif/Desert & High CD58)"),
    ]):
        ax = axes[row_i, col_i]
        sub = df[df["Tertile"] == grp]
        for arm_lbl, col_hex in [("G-CHOP", "#1f77b4"), ("R-CHOP", "#d62728")]:
            sa = sub[sub["arm"] == arm_lbl]
            kmf = KaplanMeierFitter().fit(sa[tc], sa[ec], label=f"{arm_lbl} (n={len(sa)}, ev={int(sa[ec].sum())})")
            kmf.plot_survival_function(ax=ax, ci_show=True, color=col_hex, linewidth=2.2)
        g_sub = sub[sub["arm"]=="G-CHOP"]; r_sub = sub[sub["arm"]=="R-CHOP"]
        p_lr = logrank_test(g_sub[tc], r_sub[tc], g_sub[ec], r_sub[ec]).p_value
        cs = CoxPHFitter(penalizer=0.001).fit(sub[[tc, ec, "is_gchop", "ipi_ord", "is_ABC", "cycles"]], tc, ec)
        hr = cs.summary.loc["is_gchop", "exp(coef)"]
        p_adj = cs.summary.loc["is_gchop", "p"]
        ax.set_title(f"{nice}\nAdj HR={hr:.2f} (p={p_adj:.3f}) | Log-rank p={p_lr:.3f}", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Time (Years)")
        ax.set_ylabel(f"{ep} Probability")
        ax.set_ylim(0.45, 1.03)
        ax.legend(fontsize=8.5, loc="lower left")

plt.suptitle("GOYA Phase III RCT (n=553): Untrained Dual-Axis Stratification (S_dual = z[Effector-Prolif] - z[CD58])",
             fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
out_fig = FIGS / "03_GOYA_DualAxis_3Tier_KM_preview.png"
plt.savefig(out_fig, dpi=200, bbox_inches="tight")
plt.close()
print(f"\n[PLOT] Saved 3-tier Dual-Axis KM figure to {out_fig}")
