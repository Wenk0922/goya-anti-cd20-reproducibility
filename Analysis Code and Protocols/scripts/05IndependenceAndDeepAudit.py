"""
05IndependenceAndDeepAudit.py
Interaction and independence analyses in the GOYA phase III trial (GSE125966, n=553):
1. Check correlation between top interaction hits and published benchmark FCGR2B.
2. Test whether top signals retain Treatment x Biomarker interaction significance
   AFTER adjusting for FCGR2B + FCGR2B:Treatment (and IPI, COO, cycles) in both PFS and OS.
3. Evaluate orthogonal biological axis combinations & subgroup KM event counts in GOYA.
4. Check full-N HMRN incremental C-index (adjusting for IPI + Age + MHG + ABC without lab-missingness drop).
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

from GeneSets import GENE_SETS, COMPOSITE_INDICES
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

TOP_FEATS = [
    "GENE_FCGR2B", "GENE_CD58", "GENE_EZH2", "GENE_CSF1R", "GENE_B2M", "GENE_LAMP1",
    "IDX_MHCII_minus_Prolif", "IDX_NK_minus_Prolif", "DarkZone_MHG_Prolif",
    "MHC_II_Presentation", "Complement_Classical", "Macrophage_ADCP",
    "Treg_Suppressive", "FRC_Lymphoid_Stroma", "Lysosomal_LMP_Program",
    "NK_ADCC_Effector", "Stromal_1_ECM"
]

print("=== 1. CORRELATION WITH FCGR2B & DARKZONE_PROLIF IN GOYA (n=553) ===")
corr = s125[TOP_FEATS].corr()
print(pd.DataFrame({
    "r_with_FCGR2B": corr["GENE_FCGR2B"].round(3),
    "r_with_CD58": corr["GENE_CD58"].round(3),
    "r_with_DarkZone": corr["DarkZone_MHG_Prolif"].round(3),
    "r_with_MHCII_Prolif": corr["IDX_MHCII_minus_Prolif"].round(3),
    "r_with_Macrophage": corr["Macrophage_ADCP"].round(3),
}).to_string())

print("\n=== 2. INDEPENDENCE FROM FCGR2B x TREATMENT IN GOYA (PFS & OS) ===")
print("Model: Surv ~ feat + is_gchop + feat:is_gchop + FCGR2B + FCGR2B:is_gchop + ipi_ord + is_ABC + cycles")
rows = []
for feat in TOP_FEATS:
    if feat == "GENE_FCGR2B":
        continue
    for ep, tcol, ecol in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
        df = c125[[tcol, ecol, "is_gchop", "ipi_ord", "is_ABC", "cycles"]].join(s125[[feat, "GENE_FCGR2B"]]).dropna().copy()
        df["f"] = (df[feat] - df[feat].mean()) / df[feat].std()
        df["fcg"] = (df["GENE_FCGR2B"] - df["GENE_FCGR2B"].mean()) / df["GENE_FCGR2B"].std()
        df["f_x_tx"] = df["f"] * df["is_gchop"]
        df["fcg_x_tx"] = df["fcg"] * df["is_gchop"]
        cph = CoxPHFitter(penalizer=0.001)
        cph.fit(df[[tcol, ecol, "f", "is_gchop", "f_x_tx", "fcg", "fcg_x_tx", "ipi_ord", "is_ABC", "cycles"]],
                duration_col=tcol, event_col=ecol)
        rows.append({
            "Feature": feat,
            "Endpoint": ep,
            "HR_Inter_AdjFCGR2B": round(float(cph.summary.loc["f_x_tx", "exp(coef)"]), 3),
            "P_Inter_AdjFCGR2B": round(float(cph.summary.loc["f_x_tx", "p"]), 4),
            "FCGR2B_Inter_P": round(float(cph.summary.loc["fcg_x_tx", "p"]), 4),
        })
ind_df = pd.DataFrame(rows)
piv = ind_df.pivot(index="Feature", columns="Endpoint", values=["HR_Inter_AdjFCGR2B", "P_Inter_AdjFCGR2B"])
piv.columns = [f"{a}_{b}" for a, b in piv.columns]
piv = piv.sort_values("P_Inter_AdjFCGR2B_PFS")
piv.to_csv(TABLES / "13_GOYA_independence_from_FCGR2B.csv")
print(piv.to_string())

print("\n=== 3. COO-STRATIFIED CHECK FOR TOP INTERACTIONS (GCB vs ABC in GOYA) ===")
for feat in ["IDX_MHCII_minus_Prolif", "IDX_NK_minus_Prolif", "GENE_CD58", "Complement_Classical", "DarkZone_MHG_Prolif", "GENE_FCGR2B"]:
    for coo_grp in ["GCB", "ABC"]:
        sub = c125[c125["coo"] == coo_grp][["pfs_years", "pfs_event", "os_years", "os_event", "is_gchop", "ipi_ord", "cycles"]].join(s125[[feat]]).dropna().copy()
        sub["f"] = (sub[feat] - sub[feat].mean()) / sub[feat].std()
        sub["fx"] = sub["f"] * sub["is_gchop"]
        c_pfs = CoxPHFitter(penalizer=0.001).fit(sub[["pfs_years", "pfs_event", "f", "is_gchop", "fx", "ipi_ord", "cycles"]], "pfs_years", "pfs_event")
        c_os  = CoxPHFitter(penalizer=0.001).fit(sub[["os_years", "os_event", "f", "is_gchop", "fx", "ipi_ord", "cycles"]], "os_years", "os_event")
        print(f"  {feat:24s} | {coo_grp:3s} (n={len(sub):3d}): "
              f"PFS HR_int={c_pfs.summary.loc['fx','exp(coef)']:.2f} (p={c_pfs.summary.loc['fx','p']:.3f}) | "
              f"OS HR_int={c_os.summary.loc['fx','exp(coef)']:.2f} (p={c_os.summary.loc['fx','p']:.3f})")

print("\n=== 4. PCA / LATENT AXIS OF TOP HOST-EFFECTOR vs TUMOR-PROLIF IN GOYA ===")
# Check if all the TME-vs-Prolif signals collapse into 1 clean biological axis (Host Immune-Microenvironment vs Dark-Zone/CD58)
# Test a clean, pre-specified 2-component mechanistic index:
#   "Anti-CD20 Effector Readiness Index" = mean(MHC_II, Complement_Classical, Macrophage_ADCP, NK_ADCC) - DarkZone_MHG_Prolif
#   AND test separately with CD58!
s125["MECH_Effector_vs_Prolif"] = (
    s125[["MHC_II_Presentation", "Complement_Classical", "Macrophage_ADCP", "NK_ADCC_Effector"]].mean(axis=1)
    - s125["DarkZone_MHG_Prolif"]
)
s125["MECH_Effector_vs_Prolif"] = (s125["MECH_Effector_vs_Prolif"] - s125["MECH_Effector_vs_Prolif"].mean()) / s125["MECH_Effector_vs_Prolif"].std()

for feat in ["MECH_Effector_vs_Prolif", "IDX_MHCII_minus_Prolif", "IDX_NK_minus_Prolif", "GENE_CD58"]:
    df = c125[["pfs_years", "pfs_event", "os_years", "os_event", "is_gchop", "ipi_ord", "is_ABC", "cycles"]].join(s125[[feat, "GENE_FCGR2B"]]).dropna().copy()
    df["f"] = (df[feat] - df[feat].mean()) / df[feat].std()
    df["fx"] = df["f"] * df["is_gchop"]
    df["fcg"] = (df["GENE_FCGR2B"] - df["GENE_FCGR2B"].mean()) / df["GENE_FCGR2B"].std()
    df["fcgx"] = df["fcg"] * df["is_gchop"]
    for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
        c1 = CoxPHFitter(penalizer=0.001).fit(df[[tc, ec, "f", "is_gchop", "fx", "ipi_ord", "is_ABC", "cycles"]], tc, ec)
        c2 = CoxPHFitter(penalizer=0.001).fit(df[[tc, ec, "f", "is_gchop", "fx", "fcg", "fcgx", "ipi_ord", "is_ABC", "cycles"]], tc, ec)
        med = df["f"].median()
        g_hi = CoxPHFitter(penalizer=0.001).fit(df[df["f"] >= med][[tc, ec, "is_gchop", "ipi_ord", "is_ABC", "cycles"]], tc, ec)
        g_lo = CoxPHFitter(penalizer=0.001).fit(df[df["f"] < med][[tc, ec, "is_gchop", "ipi_ord", "is_ABC", "cycles"]], tc, ec)
        print(f"  [{feat:24s} | {ep}] "
              f"P_int={c1.summary.loc['fx','p']:.4f} (HR={c1.summary.loc['fx','exp(coef)']:.2f}) | "
              f"Adj-FCGR2B P_int={c2.summary.loc['fx','p']:.4f} | "
              f"High G/R HR={g_hi.summary.loc['is_gchop','exp(coef)']:.2f}(p={g_hi.summary.loc['is_gchop','p']:.3f}) vs "
              f"Low G/R HR={g_lo.summary.loc['is_gchop','exp(coef)']:.2f}(p={g_lo.summary.loc['is_gchop','p']:.3f})")

# Plot KM curves for MECH_Effector_vs_Prolif (High vs Low) & GENE_CD58 (Low vs High) in GOYA PFS & OS
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
km_specs = [
    ("MECH_Effector_vs_Prolif", "pfs_years", "pfs_event", "PFS", "Effector-Rich vs Prolif-High (Median Split)"),
    ("MECH_Effector_vs_Prolif", "os_years",  "os_event",  "OS",  "Effector-Rich vs Prolif-High (Median Split)"),
    ("GENE_CD58",               "pfs_years", "pfs_event", "PFS", "CD58 Expression (Median Split)"),
    ("GENE_CD58",               "os_years",  "os_event",  "OS",  "CD58 Expression (Median Split)"),
]
for ax, (feat, tc, ec, ep, title) in zip(axes.flat, km_specs):
    df = c125[[tc, ec, "arm"]].join(s125[[feat]]).dropna().copy()
    med = df[feat].median()
    df["grp"] = np.where(df[feat] >= med, "High", "Low")
    palette = {
        ("High", "G-CHOP"): ("#1f77b4", "-"),
        ("High", "R-CHOP"): ("#1f77b4", "--"),
        ("Low",  "G-CHOP"): ("#d62728", "-"),
        ("Low",  "R-CHOP"): ("#d62728", "--"),
    }
    for (g, arm), (col, ls) in palette.items():
        sub = df[(df["grp"] == g) & (df["arm"] == arm)]
        kmf = KaplanMeierFitter()
        kmf.fit(sub[tc], sub[ec], label=f"{g} | {arm} (n={len(sub)}, ev={int(sub[ec].sum())})")
        kmf.plot_survival_function(ax=ax, ci_show=False, color=col, linestyle=ls, linewidth=2.2)
    # Log-rank within High and Low
    hi_g = df[(df["grp"]=="High")&(df["arm"]=="G-CHOP")]; hi_r = df[(df["grp"]=="High")&(df["arm"]=="R-CHOP")]
    lo_g = df[(df["grp"]=="Low")&(df["arm"]=="G-CHOP")];  lo_r = df[(df["grp"]=="Low")&(df["arm"]=="R-CHOP")]
    p_hi = logrank_test(hi_g[tc], hi_r[tc], hi_g[ec], hi_r[ec]).p_value
    p_lo = logrank_test(lo_g[tc], lo_r[tc], lo_g[ec], lo_r[ec]).p_value
    ax.set_title(f"GOYA {ep}: {title}\nLog-rank G vs R: High p={p_hi:.3f} | Low p={p_lo:.3f}", fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (Years)")
    ax.set_ylabel(f"{ep} Probability")
    ax.set_ylim(0.45, 1.02)
    ax.legend(fontsize=8, loc="lower left")

plt.tight_layout()
out_km = FIGS / "02_GOYA_crossover_KM_preview.png"
plt.savefig(out_km, dpi=200, bbox_inches="tight")
plt.close()
print(f"\n[PLOT] Saved crossover KM preview to {out_km}")

print("\n=== 5. FULL-N HMRN INCREMENTAL VALUE (N without dropping albumin/LMR) ===")
c181 = pd.read_csv(CLEAN / "GSE181063_clinical.csv", index_col=0)
e181 = pd.read_pickle(CLEAN / "GSE181063_expr.pkl")
s181, _ = scr.score_signatures(e181, "HMRN")
s181["MECH_Effector_vs_Prolif"] = (
    s181[["MHC_II_Presentation", "Complement_Classical", "Macrophage_ADCP", "NK_ADCC_Effector"]].mean(axis=1)
    - s181["DarkZone_MHG_Prolif"]
)
c181["is_MHG"] = (c181["coo_mhg"] == "MHG").astype(int)
c181["is_ABC"] = (c181["coo_mhg"] == "ABC").astype(int)
hmrn_base = c181[["os_years", "os_event", "ipi_score", "age", "is_MHG", "is_ABC"]].dropna()
c0 = CoxPHFitter(penalizer=0.001).fit(hmrn_base, "os_years", "os_event")
print(f"HMRN Complete-case (IPI+Age+MHG+ABC): N={len(hmrn_base)}, Events={int(hmrn_base['os_event'].sum())}, Base C-index={c0.concordance_index_:.4f}")
for feat in ["GCB_LightZone_Diff", "IDX_CD20_minus_FCGR2B", "Lysosomal_LMP_Program", "GENE_CD58", "GENE_MS4A1", "NK_ADCC_Effector", "T_Cell_Effector", "MECH_Effector_vs_Prolif", "IDX_NK_minus_Prolif"]:
    df_f = hmrn_base.join(s181[[feat]]).dropna()
    df_f[feat] = (df_f[feat] - df_f[feat].mean()) / df_f[feat].std()
    cf = CoxPHFitter(penalizer=0.001).fit(df_f, "os_years", "os_event")
    lrt = 2 * (cf.log_likelihood_ - c0.log_likelihood_)
    p_lrt = 1 - stats.chi2.cdf(max(lrt, 0), df=1)
    print(f"  + {feat:25s}: Adj HR={cf.summary.loc[feat,'exp(coef)']:.3f} (p={cf.summary.loc[feat,'p']:.4f}) | C-index={cf.concordance_index_:.4f} (dC={cf.concordance_index_-c0.concordance_index_:+.4f}, LRT p={p_lrt:.4f})")
