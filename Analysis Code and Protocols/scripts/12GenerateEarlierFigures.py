"""
12GenerateEarlierFigures.py
Generate 300-DPI PNG + vector PDF figures for:
  - Figure 1: Anti-CD20 Effector Landscape, Orthogonality Matrix & 4-Cohort R-CHOP Meta-Analysis
  - Figure 2: GOYA Continuous RCS Dose-Response, Stress-Test Battery (ST1-ST4) & Global Subgroup Forest (ST5)
  - Figure 3: Pre-Specified 3-Tier Clinical Decision Rule (KM PFS/OS, 2x2 Heatmap, 36m RMST, 10-Fold OOF ITR)
  - Figure 5: Chapuy 1:1 Paired DNA+RNA Oncoplot, TCGA-DLBC CD58 Genotype->mRNA Proof, WES Purity & C1-C5/CCC
  - Figure 6: Cross-Cohort Clinical Translation (LLMPP R-CHOP vs CHOP, HMRN Real-World DCA, LYSA & Triage Model)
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
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns

PROJ = Path(__file__).resolve().parent.parent
CLEAN = PROJ / "data" / "clean"
TABLES = PROJ / "results" / "tables"
FIGS = PROJ / "results" / "figures"
PUB = FIGS / "publication"
PUB.mkdir(parents=True, exist_ok=True)

# Consistent publication palette
NAVY = "#1B4F72"
BLUE = "#2E86C1"
CRIMSON = "#B03A2E"
RED = "#CB4335"
TEAL = "#148F77"
AMBER = "#D68910"
SLATE = "#566573"
LIGHT_BG = "#F8F9F9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "axes.labelcolor": "#111111",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_fig(fig, stem: str):
    fig.savefig(PUB / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(PUB / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {PUB / stem}.png & .pdf")


# =============================================================================
# FIGURE 1: Anti-CD20 Effector Landscape, Orthogonality & 4-Cohort R-CHOP Meta
# =============================================================================
def build_figure1():
    pfs = pd.read_csv(TABLES / "03_GOYA_PFS_interaction.csv").set_index("Feature")
    os_ = pd.read_csv(TABLES / "04_GOYA_OS_interaction.csv").set_index("Feature")
    goya = pd.read_csv(CLEAN / "GSE125966_goya_scored.csv", index_col=0)
    meta = pd.read_csv(TABLES / "08_RCHOP_4cohort_meta_OS.csv").set_index("Feature")

    fig = plt.figure(figsize=(20.0, 6.8))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 0.95, 1.25], wspace=0.56)

    # Panel A: GOYA PFS & OS Interaction Forest for Curated Anti-CD20 Axes
    axA = fig.add_subplot(gs[0])
    feats_a = [
        ("GENE_CD58", "CD58 (Immune Synapse)"),
        ("DarkZone_MHG_Prolif", "Dark-Zone / MHG Prolif"),
        ("GENE_EZH2", "EZH2 (Epigenetic Silencer)"),
        ("IDX_CD20_minus_FCGR2B", "CD20 − FCGR2B Index"),
        ("Macrophage_ADCP", "Macrophage ADCP"),
        ("Complement_Classical", "Classical Complement (C1q/C3)"),
        ("MHC_II_Presentation", "MHC-II Antigen Pres."),
        ("GENE_CSF1R", "CSF1R (Myeloid Axis)"),
        ("IDX_NK_minus_Prolif", "NK-ADCC − Dark-Zone"),
        ("IDX_MHCII_minus_Prolif", "MHC-II − Dark-Zone"),
        ("FCGR2B_Single", "FCGR2B (2021 Benchmark)"),
    ][::-1]

    y = np.arange(len(feats_a))
    axA.axvline(1.0, color="#333333", linestyle="--", lw=1.0, zorder=1)
    for i, (k, lbl) in enumerate(feats_a):
        rp = pfs.loc[k]; ro = os_.loc[k]
        # PFS slightly above, OS slightly below
        axA.errorbar(rp["HR_Interaction"], i + 0.16,
                     xerr=[[rp["HR_Interaction"] - rp["CI95_Low"]], [rp["CI95_High"] - rp["HR_Interaction"]]],
                     fmt="o", color=BLUE, markersize=5.8, elinewidth=1.4, capsize=2.5,
                     label="GOYA PFS (152 events)" if i == 0 else None)
        axA.errorbar(ro["HR_Interaction"], i - 0.16,
                     xerr=[[ro["HR_Interaction"] - ro["CI95_Low"]], [ro["CI95_High"] - ro["HR_Interaction"]]],
                     fmt="s", color=CRIMSON, markersize=5.4, elinewidth=1.4, capsize=2.5,
                     label="GOYA OS (100 events)" if i == 0 else None)
        # Significance stars
        sp = "**" if rp["P_Interaction"] < 0.01 else ("*" if rp["P_Interaction"] < 0.05 else "")
        so = "**" if ro["P_Interaction"] < 0.01 else ("*" if ro["P_Interaction"] < 0.05 else "")
        if sp or so:
            axA.text(max(rp["CI95_High"], ro["CI95_High"]) + 0.06, i, f"{sp}/{so}".strip("/"),
                     va="center", fontsize=8.5, fontweight="bold", color="#222222")

    axA.set_yticks(y)
    axA.set_yticklabels([lbl for _, lbl in feats_a], fontsize=9)
    axA.set_xlabel("Treatment Interaction HR (G-CHOP vs R-CHOP, per 1-SD)\n← Favors G-CHOP at High Score | Favors R-CHOP at High Score →", fontsize=8.8)
    axA.set_xlim(0.25, 2.75)
    axA.set_title("A. Anti-CD20 Effector Interaction Screen\nin GOYA Phase III RCT (n=553)", fontsize=10.5, fontweight="bold", pad=10)
    axA.legend(loc="lower right", frameon=True, fontsize=8.2)
    axA.grid(axis="x", alpha=0.25)

    # Panel B: Orthogonality Heatmap among Axis1, CD58, S_dual, FCGR2B, Macrophage, Purity
    axB = fig.add_subplot(gs[1])
    corr_cols = ["Axis1", "Axis2_CD58", "S_dual", "FCGR2B", "Macro_Score", "TumorPurity_Proxy", "S_dual_External"]
    nice_c = ["Axis 1\n(Eff−Prolif)", "Axis 2\n(CD58)", "S_dual\n(Untrained)", "FCGR2B\n(2021)", "Macrophage\nADCP", "ESTIMATE\nPurity", "External\nS_dual"]
    cm = goya[corr_cols].corr()
    cm.index = nice_c; cm.columns = nice_c
    sns.heatmap(cm, ax=axB, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size": 7.8}, linewidths=0.6, linecolor="white", square=True,
                cbar_kws={"shrink": 0.65, "pad": 0.04, "label": "Pearson r"})
    axB.set_title("B. Orthogonality vs Benchmarks\n& ESTIMATE Tumor Purity", fontsize=10.2, fontweight="bold", pad=10)
    axB.tick_params(axis="x", rotation=45, labelsize=7.8)
    axB.tick_params(axis="y", rotation=0, labelsize=7.8)

    # Panel C: 4-Cohort R-CHOP Random-Effects Meta-Analysis Forest Plot (N=1,428)
    axC = fig.add_subplot(gs[2])
    feats_c = [
        ("GCB_LightZone_Diff", "GCB Light-Zone Diff."),
        ("IDX_CD20_minus_FCGR2B", "CD20 − FCGR2B"),
        ("Lysosomal_LMP_Program", "Lysosomal LMP"),
        ("GENE_CD58", "CD58 (Immune Synapse)"),
        ("Macrophage_M1_Pro", "M1 Pro-Phagocytic Macro."),
        ("CD20_Single", "CD20 (MS4A1)"),
        ("T_Cell_Effector", "T-Cell Effector"),
        ("NK_ADCC_Effector", "NK-ADCC Effector"),
        ("Stromal_1_ECM", "Stromal-1 ECM"),
        ("Actin_Homotypic_Adhesion", "Actin / Homotypic Adh."),
        ("GENE_FCGR2B", "FCGR2B (Risk)"),
        ("GENE_BCL2", "BCL2 (Risk)"),
        ("GENE_MYC", "MYC (Risk)"),
    ][::-1]

    yc = np.arange(len(feats_c))
    axC.axvline(1.0, color="#333333", linestyle="--", lw=1.0)
    for i, (k, lbl) in enumerate(feats_c):
        r = meta.loc[k]
        hr = r["Meta_RE_HR"]
        p = r["Meta_RE_P"]
        col = CRIMSON if hr > 1.0 else TEAL
        # Plot individual cohort HRs as translucent diamonds + pooled RE HR as bold circle
        for c_col, mk in [("HR_HMRN", "d"), ("HR_GOYA_R", "^"), ("HR_LLMPP_R", "v"), ("HR_LYSA_R", "<")]:
            if pd.notna(r.get(c_col)):
                axC.scatter(r[c_col], i, color=SLATE, alpha=0.35, s=22, marker=mk, zorder=2)
        axC.scatter(hr, i, color=col, s=75, edgecolor="black", linewidth=0.7, zorder=4)
        axC.plot([1.0, hr], [i, i], color=col, lw=2.2, alpha=0.85, zorder=3)
        p_str = f"p={p:.1e}" if p < 0.001 else f"p={p:.3f}"
        axC.text(1.56, i, f"HR={hr:.2f} ({r['Same_Dir']}, {p_str})", va="center", fontsize=8.0, color="#222222")

    axC.set_yticks(yc)
    axC.set_yticklabels([lbl for _, lbl in feats_c], fontsize=8.8)
    axC.set_xlim(0.55, 2.28)
    axC.set_xlabel("Pooled Random-Effects OS HR (per 1-SD)\n4 Independent R-CHOP Cohorts (N=1,428; grey = individual cohorts)", fontsize=8.6)
    axC.set_title("C. Cross-Cohort R-CHOP OS Meta-Analysis\n(HMRN + GOYA-R + LLMPP-R + LYSA-R)", fontsize=10.5, fontweight="bold", pad=10)
    axC.grid(axis="x", alpha=0.25)

    save_fig(fig, "Figure1_Effector_Landscape_and_Meta")


# =============================================================================
# FIGURE 2: Continuous RCS Crossover, Stress-Test Battery (ST1-ST4) & Subgroups (ST5)
# =============================================================================
def build_figure2():
    rcs = pd.read_csv(TABLES / "ST6_GOYA_RCS_continuous_curve.csv")
    goya = pd.read_csv(CLEAN / "GSE125966_goya_scored.csv", index_col=0)
    st = pd.read_csv(TABLES / "ST1_ST4_GOYA_multivariable_stress_tests.csv")
    sub = pd.read_csv(TABLES / "ST5_GOYA_subgroup_forest.csv")

    fig = plt.figure(figsize=(17.5, 12.2))
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.95, 1.25], hspace=0.36, wspace=0.32)

    # Panel A & B: Continuous RCS log-HR curves for PFS and OS
    for idx, (ep, title_lbl, lrt_txt) in enumerate([
        ("PFS", "A. GOYA Phase III RCT — Continuous PFS Dose-Response", "LRT P_interaction = 7.2 × 10⁻⁶\n1,000× Perm P = 0.001"),
        ("OS",  "B. GOYA Phase III RCT — Continuous OS Dose-Response",  "LRT P_interaction = 5.4 × 10⁻⁷\n1,000× Perm P = 0.001"),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        d = rcs[rcs["Endpoint"] == ep].copy()
        ax.axhline(1.0, color="#222222", linestyle="--", lw=1.1)
        ax.axvline(0.0, color="#888888", linestyle=":", lw=0.9)
        ax.fill_between(d["S_dual"], d["HR_Low95"], d["HR_High95"], color=NAVY if ep == "PFS" else CRIMSON, alpha=0.18)
        ax.plot(d["S_dual"], d["HR"], color=NAVY if ep == "PFS" else CRIMSON, lw=2.5)
        ax.set_yscale("log")
        ax.set_yticks([0.2, 0.35, 0.5, 1.0, 2.0, 3.5, 6.0])
        ax.set_yticklabels(["0.20", "0.35", "0.50", "1.00", "2.00", "3.50", "6.00"])
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_ylim(0.14, 7.5)
        ax.set_xlim(d["S_dual"].min(), d["S_dual"].max())

        # Shade benefit zones subtly
        ax.axvspan(0.6, d["S_dual"].max(), color=TEAL, alpha=0.06)
        ax.axvspan(d["S_dual"].min(), -0.6, color=RED, alpha=0.06)
        ax.text(d["S_dual"].max() - 0.08, 0.19, "Favors G-CHOP\n(Effector-Rich & CD58-Low)", ha="right", fontsize=8.5, color=TEAL, fontweight="bold")
        ax.text(d["S_dual"].min() + 0.08, 5.2, "Favors R-CHOP\n(Prolif/Desert & CD58-High)", ha="left", fontsize=8.5, color=CRIMSON, fontweight="bold")
        ax.text(0.97, 0.94, lrt_txt + f"\nP_nonlin = {d['P_Nonlinearity'].iloc[0]:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92))

        # Distribution rug of S_dual along bottom
        ax_rug = ax.twinx()
        ax_rug.hist(goya["S_dual"], bins=28, color="#7f8c8d", alpha=0.22, edgecolor="none")
        ax_rug.set_ylim(0, 180)
        ax_rug.set_yticks([])
        ax_rug.spines["right"].set_visible(False)
        ax_rug.spines["top"].set_visible(False)

        ax.set_xlabel("Untrained Dual-Axis Score:  S_dual = z(Effector−Prolif) − z(CD58)", fontsize=9.5)
        ax.set_ylabel("Adjusted HR (G-CHOP vs R-CHOP, log scale)", fontsize=9.5)
        ax.set_title(title_lbl, fontsize=10.8, fontweight="bold", pad=10)
        ax.grid(alpha=0.22)

    # Panel C: Stress-Test Battery (ST1 - ST4) Forest Plot (PFS & OS)
    axC = fig.add_subplot(gs[1, 0])
    keep_models = [
        ("M0_Unadjusted_N553", "Unadjusted (All N=553)"),
        ("M1_Clinical_CC_N538 (IPI+COO+Cyc)", "Clinical Adjusted (IPI + COO + Cycles)"),
        ("ST1a_Adj_FCGR2B_x_Tx", "ST1a: + FCGR2B × Tx (Blood Adv 2021)"),
        ("ST1b_Adj_MacroLow_x_Tx (2026 Bench)", "ST1b: + Macrophage-Low × Tx (2026 Bench)"),
        ("ST1c_Adj_ALL_Benchmarks (FCGR2B+Macro+PDL1+CD20)", "ST1c: + ALL 4 Benchmarks (FCGR2B/Macro/PDL1/CD20)"),
        ("ST2_Adj_ESTIMATE_Purity_x_Tx", "ST2a: + ESTIMATE Tumor Purity × Tx"),
        ("ST2b_Adj_Purity_AND_FCGR2B_x_Tx", "ST2b: + Tumor Purity × Tx + FCGR2B × Tx"),
        ("ST3_External_Published_Sigs (Ennishi+Lenz+CD58)", "ST3a: 100% External Sigs (Ennishi+Lenz+CD58)"),
        ("ST3b_External_Sigs_Adj_FCGR2B_Purity", "ST3b: External Sigs + Purity × Tx + FCGR2B × Tx"),
    ][::-1]
    y_st = np.arange(len(keep_models))
    axC.axvline(1.0, color="#222222", linestyle="--", lw=1.0)
    for i, (mkey, mlbl) in enumerate(keep_models):
        rp = st[(st["Model"] == mkey) & (st["Endpoint"] == "PFS")].iloc[0]
        ro = st[(st["Model"] == mkey) & (st["Endpoint"] == "OS")].iloc[0]
        axC.errorbar(rp["HR_Interaction"], i + 0.16,
                     xerr=[[rp["HR_Interaction"] - rp["CI95_Low"]], [rp["CI95_High"] - rp["HR_Interaction"]]],
                     fmt="o", color=BLUE, markersize=5.6, elinewidth=1.5, capsize=2.5,
                     label="PFS Interaction HR" if i == 0 else None)
        axC.errorbar(ro["HR_Interaction"], i - 0.16,
                     xerr=[[ro["HR_Interaction"] - ro["CI95_Low"]], [ro["CI95_High"] - ro["HR_Interaction"]]],
                     fmt="s", color=CRIMSON, markersize=5.4, elinewidth=1.5, capsize=2.5,
                     label="OS Interaction HR" if i == 0 else None)
        axC.text(0.86, i + 0.16, f"PFS: {rp['HR_Interaction']:.2f} (p={rp['P_Interaction']:.1e})" if rp["P_Interaction"] < 0.001 else f"PFS: {rp['HR_Interaction']:.2f} (p={rp['P_Interaction']:.4f})",
                 va="center", fontsize=7.6, color=NAVY)
        axC.text(0.86, i - 0.16, f"OS:  {ro['HR_Interaction']:.2f} (p={ro['P_Interaction']:.1e})" if ro["P_Interaction"] < 0.001 else f"OS:  {ro['HR_Interaction']:.2f} (p={ro['P_Interaction']:.4f})",
                 va="center", fontsize=7.6, color=CRIMSON)

    axC.set_yticks(y_st)
    axC.set_yticklabels([lbl for _, lbl in keep_models], fontsize=8.4)
    axC.set_xlim(0.22, 1.48)
    axC.set_xlabel("S_dual × Treatment Interaction HR (95% CI)", fontsize=9.2)
    axC.set_title("C. Sensitivity Analyses (ST1–ST4)\nAll 18 Multivariable Models Remain Significant (p ≤ 0.0022)", fontsize=10.4, fontweight="bold", pad=10)
    axC.legend(loc="lower right", fontsize=8.2, frameon=True)
    axC.grid(axis="x", alpha=0.22)

    # Panel D: Clinical & Global Continental Subgroup Forest (ST5, OS + PFS overlay)
    axD = fig.add_subplot(gs[1, 1])
    sub_os = sub[sub["Endpoint"] == "OS"].copy().iloc[::-1].reset_index(drop=True)
    sub_pfs = sub[sub["Endpoint"] == "PFS"].set_index(["Subgroup_Cat", "Subgroup"])
    yd = np.arange(len(sub_os))
    axD.axvline(1.0, color="#222222", linestyle="--", lw=1.0)
    for i, r in sub_os.iterrows():
        key = (r["Subgroup_Cat"], r["Subgroup"])
        axD.errorbar(r["HR_Interaction"], i - 0.14,
                     xerr=[[r["HR_Interaction"] - r["CI95_Low"]], [min(r["CI95_High"], 1.75) - r["HR_Interaction"]]],
                     fmt="s", color=CRIMSON, markersize=5.4, elinewidth=1.4, capsize=2.5,
                     label="OS Interaction" if i == 0 else None)
        if key in sub_pfs.index:
            rp = sub_pfs.loc[key]
            axD.errorbar(rp["HR_Interaction"], i + 0.14,
                         xerr=[[rp["HR_Interaction"] - rp["CI95_Low"]], [min(rp["CI95_High"], 1.75) - rp["HR_Interaction"]]],
                         fmt="o", color=BLUE, markersize=5.0, elinewidth=1.2, capsize=2.2, alpha=0.85,
                         label="PFS Interaction" if i == 0 else None)
        p_txt = f"p<0.0001" if r["P_Interaction"] < 0.0001 else (f"p={r['P_Interaction']:.4f}" if r["P_Interaction"] < 0.001 else f"p={r['P_Interaction']:.3f}")
        axD.text(1.78, i, f"n={int(r['N']):3d} | OS {r['HR_Interaction']:.2f} ({p_txt})", va="center", fontsize=7.9, color="#222222")

    labels_d = [f"{r['Subgroup_Cat']}: {r['Subgroup']}" if r["Subgroup_Cat"] != "Overall" else "OVERALL (All Patients)" for _, r in sub_os.iterrows()]
    axD.set_yticks(yd)
    axD.set_yticklabels(labels_d, fontsize=8.4)
    axD.set_xlim(0.08, 2.82)
    axD.set_ylim(-0.8, len(sub_os) + 0.5)
    axD.set_xlabel("S_dual × Treatment Interaction HR (95% CI)\n13/13 Subgroups & 4/4 Continents Consistent (< 1.0)", fontsize=9.0)
    axD.set_title("D. Clinical & Multi-Continental Subgroup Consistency (ST5)\nReplicated Independently Across Europe, Asia & North America", fontsize=10.4, fontweight="bold", pad=10)
    axD.legend(loc="upper center", bbox_to_anchor=(0.45, 1.01), ncol=2, fontsize=8.1, frameon=True)
    axD.grid(axis="x", alpha=0.22)

    save_fig(fig, "Figure2_GOYA_Continuous_RCS_and_Subgroups")


# =============================================================================
# FIGURE 3: Pre-Specified 3-Tier Clinical Decision Rule, 2x2 Heatmap, RMST & OOF ITR
# =============================================================================
def build_figure3():
    goya = pd.read_csv(CLEAN / "GSE125966_goya_scored.csv", index_col=0)
    quad = pd.read_csv(TABLES / "ST5_GOYA_2x2_quadrant_matrix.csv")
    rmst = pd.read_csv(TABLES / "ST4_GOYA_RMST_36m_48m.csv")
    oof_pfs = pd.read_csv(TABLES / "ST6_OOF_ITR_predictions_PFS.csv", index_col=0)
    oof_os  = pd.read_csv(TABLES / "ST6_OOF_ITR_predictions_OS.csv", index_col=0)
    oof_sum = pd.read_csv(TABLES / "ST6_GOYA_10fold_OOF_ITR_utility.csv").set_index("Endpoint")

    fig = plt.figure(figsize=(18.8, 14.8))
    gs = gridspec.GridSpec(3, 3, height_ratios=[1.0, 1.0, 1.08], hspace=0.40, wspace=0.40)

    tiers = [
        ("Tier1_GCHOP_Favored", "Tier 1: G-CHOP Favored\n(Effector-Rich & CD58-Low, n=112)"),
        ("Tier2_Equipoise",     "Tier 2: Equipoise\n(Discordant Axes, n=329)"),
        ("Tier3_RCHOP_Favored", "Tier 3: R-CHOP Favored\n(Prolif/Desert & CD58-High, n=112)"),
    ]
    goya["ipi_imp"] = goya["ipi_ord"].fillna(goya["ipi_ord"].median())

    # Rows 0 & 1: PFS & OS KM Curves across Tier 1, Tier 2, Tier 3 (all N=553)
    for row_i, (ep, tc, ec) in enumerate([("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]):
        for col_i, (tkey, ttitle) in enumerate(tiers):
            ax = fig.add_subplot(gs[row_i, col_i])
            sub = goya[goya["Tier"] == tkey]
            for arm_lbl, col_hex in [("G-CHOP", NAVY), ("R-CHOP", CRIMSON)]:
                sa = sub[sub["arm"] == arm_lbl]
                kmf = KaplanMeierFitter().fit(sa[tc], sa[ec], label=f"{arm_lbl} (n={len(sa)}, ev={int(sa[ec].sum())})")
                kmf.plot_survival_function(ax=ax, ci_show=True, color=col_hex, lw=2.3, ci_alpha=0.16)

            g_s = sub[sub["arm"] == "G-CHOP"]; r_s = sub[sub["arm"] == "R-CHOP"]
            p_lr = logrank_test(g_s[tc], r_s[tc], g_s[ec], r_s[ec]).p_value
            cph = CoxPHFitter(penalizer=0.005).fit(sub[[tc, ec, "is_gchop", "ipi_imp", "is_ABC", "cycles"]].dropna(), tc, ec)
            hr = cph.summary.loc["is_gchop", "exp(coef)"]
            lo = cph.summary.loc["is_gchop", "exp(coef) lower 95%"]
            hi = cph.summary.loc["is_gchop", "exp(coef) upper 95%"]
            p_adj = cph.summary.loc["is_gchop", "p"]

            panel_ltr = ["A", "B", "C", "D", "E", "F"][row_i * 3 + col_i]
            ax.set_title(f"{panel_ltr}. {ttitle}\nAdj HR={hr:.2f} ({lo:.2f}–{hi:.2f}), p={p_adj:.4f} | LR p={p_lr:.3f}",
                         fontsize=9.3, fontweight="bold")
            ax.set_xlabel("Time (Years)", fontsize=9)
            ax.set_ylabel(f"{ep} Probability", fontsize=9.2)
            ax.set_ylim(0.45, 1.03)
            ax.set_xlim(0, 4.6)
            ax.legend(loc="lower left", fontsize=8.2, frameon=True)
            ax.grid(alpha=0.22)

    # Row 2, Col 0: 2x2 Quadrant Heatmap of 3-Year OS Absolute Benefit (G - R)
    axG = fig.add_subplot(gs[2, 0])
    q_os = quad[quad["Endpoint"] == "OS"].set_index("Quadrant")
    q_pfs = quad[quad["Endpoint"] == "PFS"].set_index("Quadrant")
    mat = np.array([
        [q_os.loc["EffHigh_CD58Low", "AbsDiff_G_minus_R_%"], q_os.loc["EffHigh_CD58High", "AbsDiff_G_minus_R_%"]],
        [q_os.loc["EffLow_CD58Low",  "AbsDiff_G_minus_R_%"], q_os.loc["EffLow_CD58High",  "AbsDiff_G_minus_R_%"]],
    ])
    ann_txt = np.array([
        [f"Tier 1 (G-CHOP)\nOS: +14.9% (HR=0.33*)\nPFS: +18.6% (HR=0.42*)\nn={int(q_os.loc['EffHigh_CD58Low','N_G']+q_os.loc['EffHigh_CD58Low','N_R'])}",
         f"Tier 2a (Equipoise)\nOS: +1.0% (p=0.65)\nPFS: +3.5% (p=0.36)\nn={int(q_os.loc['EffHigh_CD58High','N_G']+q_os.loc['EffHigh_CD58High','N_R'])}"],
        [f"Tier 2b (Equipoise)\nOS: −0.1% (p=0.94)\nPFS: +4.2% (p=0.49)\nn={int(q_os.loc['EffLow_CD58Low','N_G']+q_os.loc['EffLow_CD58Low','N_R'])}",
         f"Tier 3 (R-CHOP)\nOS: −24.2% (HR=5.01**)\nPFS: −19.6% (HR=3.39**)\nn={int(q_os.loc['EffLow_CD58High','N_G']+q_os.loc['EffLow_CD58High','N_R'])}"],
    ])
    sns.heatmap(mat, ax=axG, cmap="RdBu", center=0, vmin=-26, vmax=26, annot=ann_txt, fmt="",
                annot_kws={"size": 7.5, "weight": "bold"}, linewidths=1.5, linecolor="white",
                cbar_kws={"label": "3-yr OS Δ (G-CHOP − R-CHOP, %)", "shrink": 0.85})
    axG.set_xticklabels(["CD58-Low (< med)", "CD58-High (≥ med)"], fontsize=9)
    axG.set_yticklabels(["Effector-Rich\n(Axis1 ≥ med)", "Prolif / Desert\n(Axis1 < med)"], rotation=0, fontsize=9)
    axG.set_title("G. 2×2 Median Matrix: 3-Yr Benefit\n(Additive Synergy of Two Orthogonal Axes)", fontsize=9.8, fontweight="bold")

    # Row 2, Col 1: 36-Month RMST Difference Bar Plot (PH-Assumption Free)
    axH = fig.add_subplot(gs[2, 1])
    r36 = rmst[(rmst["Horizon_Mo"] == 36) & (rmst["Stratification"].isin(["All", "Tier"]))].copy()
    order_r = ["All", "Tier1_GCHOP_Favored", "Tier2_Equipoise", "Tier3_RCHOP_Favored"]
    nice_r = ["Overall\n(N=553)", "Tier 1\n(G-CHOP)", "Tier 2\n(Equipoise)", "Tier 3\n(R-CHOP)"]
    xr = np.arange(len(order_r))
    w = 0.34
    pfs_d = [r36[(r36["Endpoint"]=="PFS")&(r36["Subgroup"]==k)].iloc[0] for k in order_r]
    os_d  = [r36[(r36["Endpoint"]=="OS")&(r36["Subgroup"]==k)].iloc[0] for k in order_r]
    axH.axhline(0, color="#222222", lw=1.0)
    axH.bar(xr - w/2, [r["Diff_G_minus_R_mo"] for r in pfs_d], width=w, yerr=[1.96*r["SE_mo"] for r in pfs_d],
            color=BLUE, alpha=0.88, capsize=3, label="36-mo PFS RMST Δ")
    axH.bar(xr + w/2, [r["Diff_G_minus_R_mo"] for r in os_d],  width=w, yerr=[1.96*r["SE_mo"] for r in os_d],
            color=CRIMSON, alpha=0.88, capsize=3, label="36-mo OS RMST Δ")
    for i, (rp, ro) in enumerate(zip(pfs_d, os_d)):
        for off, rec, dx in [(-w/2, rp, -0.05), (w/2, ro, 0.08)]:
            if rec["P_RMST"] < 0.05:
                st_s = "***" if rec["P_RMST"] < 0.001 else ("**" if rec["P_RMST"] < 0.01 else "*")
                y_pos = rec["Diff_G_minus_R_mo"] + (1.96*rec["SE_mo"] + 0.55 if rec["Diff_G_minus_R_mo"] >= 0 else -1.96*rec["SE_mo"] - 1.25)
                axH.text(i + off + dx, y_pos, f"{rec['Diff_G_minus_R_mo']:+.1f}m{st_s}", ha="center", fontsize=7.5, fontweight="bold")
    axH.set_xticks(xr)
    axH.set_xticklabels(nice_r, fontsize=8.8)
    axH.set_ylabel("36-Month RMST Difference (Months)\nG-CHOP minus R-CHOP (±95% CI)", fontsize=8.8)
    axH.set_ylim(-12.2, 12.2)
    axH.set_title("H. PH-Free 36-Month RMST Gain\n(Zero Overall Diff Masked +5.6m / −5.7m Split)", fontsize=9.8, fontweight="bold")
    axH.legend(loc="upper right", fontsize=8.0, frameon=True)
    axH.grid(axis="y", alpha=0.22)

    # Row 2, Col 2: 10-Fold Out-of-Fold Cross-Validated ITR KM Curve (PFS & OS)
    axI = fig.add_subplot(gs[2, 2])
    for df_o, tc, ec, ep_lbl, c_conc, c_disc, ls in [
        (oof_os,  "os_years",  "os_event",  "OS",  NAVY,    CRIMSON, "-"),
        (oof_pfs, "pfs_years", "pfs_event", "PFS", TEAL,    AMBER,   "--"),
    ]:
        co = df_o[df_o["oof_concordant"] == 1]
        di = df_o[df_o["oof_concordant"] == 0]
        KaplanMeierFitter().fit(co[tc], co[ec], label=f"{ep_lbl}: OOF Guided (3yr {oof_sum.loc[ep_lbl,'Rate3yr_Conc_%']}%)").plot_survival_function(
            ax=axI, ci_show=False, color=c_conc, linestyle=ls, lw=2.3)
        KaplanMeierFitter().fit(di[tc], di[ec], label=f"{ep_lbl}: Opposite Arm (3yr {oof_sum.loc[ep_lbl,'Rate3yr_Disc_%']}%)").plot_survival_function(
            ax=axI, ci_show=False, color=c_disc, linestyle=ls, lw=2.0)

    axI.text(0.97, 0.96,
             f"10-Fold Out-of-Fold ITR Utility:\n"
             f"OS:  Adj HR={oof_sum.loc['OS','Adj_HR_Conc_vs_Disc']:.2f} (p={oof_sum.loc['OS','P_Adj_Conc_vs_Disc']:.4f})\n"
             f"PFS: Adj HR={oof_sum.loc['PFS','Adj_HR_Conc_vs_Disc']:.2f} (p={oof_sum.loc['PFS','P_Adj_Conc_vs_Disc']:.4f})",
             transform=axI.transAxes, ha="right", va="top", fontsize=7.9,
             bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    axI.set_title("I. 10-Fold Out-of-Fold Individualized Rule\n(Biomarker-Guided vs Opposite Allocation)", fontsize=9.8, fontweight="bold")
    axI.set_xlabel("Time (Years)", fontsize=9)
    axI.set_ylabel("Survival Probability", fontsize=9)
    axI.set_ylim(0.52, 1.03)
    axI.set_xlim(0, 4.6)
    axI.legend(loc="lower left", fontsize=7.5, frameon=True)
    axI.grid(alpha=0.22)

    save_fig(fig, "Figure3_GOYA_3Tier_Decision_Rule_and_OOF_ITR")


# =============================================================================
# FIGURE 5: Chapuy 1:1 Paired DNA+RNA Oncoplot, TCGA CD58 Proof, Purity & C1-C5
# =============================================================================
def build_figure5():
    ch = pd.read_csv(CLEAN / "Chapuy_paired_DNA_RNA_scored.csv", index_col=0)
    tcga = pd.read_csv(CLEAN / "TCGA_DLBC_CD58_genotype_mRNA.csv", index_col=0)
    cbio_muts = pd.read_csv(PROJ / "data" / "raw" / "chapuy_cbioportal" / "mutations.csv")
    cs_long = pd.read_csv(PROJ / "data" / "raw" / "chapuy_cbioportal" / "clinical_sample_long.csv")
    cs = cs_long.pivot_table(index="sampleId", columns="clinicalAttributeId", values="value", aggfunc="first")

    fig = plt.figure(figsize=(18.5, 11.2))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.32)

    # Panel A (spans top row: 3 cols): Chapuy N=137 Paired DNA+RNA Oncoplot ordered by Axis 1
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, :], height_ratios=[0.38, 1.0], hspace=0.06)
    axA_top = fig.add_subplot(gs_top[0])
    axA_bot = fig.add_subplot(gs_top[1], sharex=axA_top)

    ch_ord = ch.sort_values("Axis1", ascending=False).copy()
    x_idx = np.arange(len(ch_ord))
    bar_cols = [TEAL if v >= ch_ord["Axis1"].median() else CRIMSON for v in ch_ord["Axis1"]]
    axA_top.bar(x_idx, ch_ord["Axis1"].values, color=bar_cols, width=0.85, edgecolor="none")
    axA_top.axhline(0, color="#333333", lw=0.7)
    axA_top.set_ylabel("RNA Axis 1\n(Eff−Prolif)", fontsize=8.8)
    axA_top.set_title("A. Chapuy 2018 1:1 Paired DNA + RNA Cohort (N=137): Somatic Driver Landscape Ordered by Host Effector−Proliferation Axis",
                      fontsize=11.0, fontweight="bold", pad=8)
    axA_top.tick_params(labelbottom=False)

    onco_genes = [
        ("ALT_CD58", "CD58 Mut (5.8%)"),
        ("ALT_1p13.1:DEL", "1p13.1 Del [CD58]"),
        ("ALT_KMT2D", "KMT2D Mut (26.3%)*"),
        ("ALT_BCL2", "BCL2 Mut (22.6%)"),
        ("ALT_SV:BCL2", "SV:BCL2 (24.1%)"),
        ("ALT_TP53", "TP53 Mut (23.4%)"),
        ("ALT_CREBBP", "CREBBP Mut (15.3%)"),
        ("ALT_MYD88", "MYD88 Mut (13.9%)*"),
        ("ALT_CD79B", "CD79B Mut (11.7%)"),
        ("ALT_EZH2", "EZH2 Mut (8.8%†)"),
        ("ALT_BCL6", "BCL6 Mut (5.1%)*"),
        ("ALT_B2M", "B2M Mut"),
    ]
    onco_genes = [(c, lbl) for c, lbl in onco_genes if c in ch_ord.columns]
    mat_onco = ch_ord[[c for c, _ in onco_genes]].T.values
    # Color CD58/1p13 in amber/navy, Prolif-enriched drivers in crimson
    rgb = np.ones((mat_onco.shape[0], mat_onco.shape[1], 3)) * 0.94
    for r_i, (c, _) in enumerate(onco_genes):
        for c_i in range(mat_onco.shape[1]):
            if mat_onco[r_i, c_i] > 0:
                if "CD58" in c or "1p13" in c:
                    rgb[r_i, c_i] = [0.11, 0.31, 0.45]  # Navy for CD58 loss
                else:
                    rgb[r_i, c_i] = [0.69, 0.23, 0.18]  # Crimson for drivers
    axA_bot.imshow(rgb, aspect="auto", interpolation="nearest")
    axA_bot.axvline(len(ch_ord) / 2 - 0.5, color="#111111", linestyle="--", lw=1.3)
    axA_bot.set_yticks(np.arange(len(onco_genes)))
    axA_bot.set_yticklabels([lbl for _, lbl in onco_genes], fontsize=8.4)
    axA_bot.set_xlabel("← Effector-Rich Half (n=69)        |        Dark-Zone Proliferative / Immune-Desert Half (n=68) →\n(*Mann-Whitney p<0.05 on Axis 1; †EZH2 p=0.045 on Dark-Zone Proliferation)", fontsize=8.8)
    axA_bot.set_xticks([])

    # Panel B: TCGA-DLBC (n=48) Direct Genotype -> CD58 mRNA Proof
    axB = fig.add_subplot(gs[1, 0])
    tcga["Genotype_Grp"] = np.where(
        tcga["CNA_CD58"] <= -2, "Deep Del\n(−2)",
        np.where((tcga["CNA_CD58"] == -1) | (tcga["MUT_CD58"] == 1), "Shallow Del /\nMut (−1/Mut)", "Diploid / Gain\n(Intact)")
    )
    order_t = ["Deep Del\n(−2)", "Shallow Del /\nMut (−1/Mut)", "Diploid / Gain\n(Intact)"]
    pal_t = [CRIMSON, AMBER, NAVY]
    sns.boxplot(data=tcga, x="Genotype_Grp", y="CD58", order=order_t, palette=pal_t, ax=axB, width=0.52, fliersize=0, boxprops={"alpha": 0.72})
    sns.stripplot(data=tcga, x="Genotype_Grp", y="CD58", order=order_t, color="#222222", size=4.8, alpha=0.75, jitter=0.14, ax=axB)
    loss_v = tcga[tcga["CD58_DNA_Loss"] == 1]["CD58"]; wt_v = tcga[tcga["CD58_DNA_Loss"] == 0]["CD58"]
    _, p_mw = stats.mannwhitneyu(loss_v, wt_v, alternative="less")
    axB.set_title(f"B. Direct CD58 DNA Loss → mRNA Proof\nTCGA-DLBC (n=48; Loss vs Intact p={p_mw:.4f})", fontsize=10.2, fontweight="bold")
    axB.set_xlabel("CD58 Somatic Genotype (WES + GISTIC CNA)", fontsize=9)
    axB.set_ylabel("CD58 Expression (log2 RSEM + 1)", fontsize=9)
    axB.grid(axis="y", alpha=0.22)

    # Panel C: WES ABSOLUTE DNA Purity Validation & Purity-Independence of CD58 Loss (Chapuy n=55)
    axC = fig.add_subplot(gs[1, 1])
    vp = ch[["DNA_Purity", "ESTIMATE_Purity_Proxy", "DNA_CD58_Loss"]].dropna()
    r_p, p_p = stats.pearsonr(vp["DNA_Purity"], vp["ESTIMATE_Purity_Proxy"])
    axC.scatter(vp.loc[vp["DNA_CD58_Loss"]==0, "DNA_Purity"], vp.loc[vp["DNA_CD58_Loss"]==0, "ESTIMATE_Purity_Proxy"],
                color=NAVY, s=45, alpha=0.8, label=f"CD58 Intact (n={(vp['DNA_CD58_Loss']==0).sum()})")
    axC.scatter(vp.loc[vp["DNA_CD58_Loss"]==1, "DNA_Purity"], vp.loc[vp["DNA_CD58_Loss"]==1, "ESTIMATE_Purity_Proxy"],
                color=CRIMSON, s=55, marker="^", edgecolor="black", lw=0.6, label=f"CD58 Mut/1p13 Del (n={(vp['DNA_CD58_Loss']==1).sum()})")
    # Regression line
    m_sl, b_in = np.polyfit(vp["DNA_Purity"], vp["ESTIMATE_Purity_Proxy"], 1)
    xs = np.linspace(vp["DNA_Purity"].min(), vp["DNA_Purity"].max(), 50)
    axC.plot(xs, m_sl * xs + b_in, color="#333333", linestyle="--", lw=1.5)
    axC.text(0.04, 0.94, f"Pearson r = {r_p:.3f} (p = {p_p:.1e})\nDNA Purity (CD58 Loss vs WT): p = 0.66",
             transform=axC.transAxes, va="top", fontsize=8.3,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"))
    axC.set_xlabel("WES ABSOLUTE DNA Tumor Purity (Chapuy)", fontsize=9)
    axC.set_ylabel("ESTIMATE RNA Purity Proxy (z-score)", fontsize=9)
    axC.set_title("C. Validation of RNA Purity vs WES DNA Purity\n& Purity-Independence of CD58 Genetic Loss", fontsize=10.2, fontweight="bold")
    axC.legend(loc="lower right", fontsize=8.2, frameon=True)
    axC.grid(alpha=0.22)

    # Panel D: Chapuy C1-C5 Mutual Exclusivity (CD58 vs EZH2, n=135) + Monti CCC inset/split
    axD = fig.add_subplot(gs[1, 2])
    cd58_s = set(cbio_muts[(cbio_muts["hugoGeneSymbol"]=="CD58")&(~cbio_muts["mutationType"].astype(str).str.contains("Silent", na=False))]["sampleId"])
    ezh2_s = set(cbio_muts[(cbio_muts["hugoGeneSymbol"]=="EZH2")&(~cbio_muts["mutationType"].astype(str).str.contains("Silent", na=False))]["sampleId"])
    cs["MUT_CD58"] = cs.index.isin(cd58_s).astype(int)
    cs["MUT_EZH2"] = cs.index.isin(ezh2_s).astype(int)
    cl_order = ["1", "2", "3", "4", "5"]
    cs["CL"] = cs["CLUSTER"].astype(str).str.replace(".0", "", regex=False)
    rates_cd58 = [100 * cs.loc[cs["CL"]==c, "MUT_CD58"].mean() for c in cl_order]
    rates_ezh2 = [100 * cs.loc[cs["CL"]==c, "MUT_EZH2"].mean() for c in cl_order]
    ns_cl = [int((cs["CL"]==c).sum()) for c in cl_order]
    xc = np.arange(len(cl_order))
    w = 0.36
    axD.bar(xc - w/2, rates_cd58, width=w, color=NAVY, label="CD58 Somatic Mut (Enriched in C1/C4)")
    axD.bar(xc + w/2, rates_ezh2, width=w, color=CRIMSON, label="EZH2 Somatic Mut (Enriched in C3)")
    for i, (r1, r2) in enumerate(zip(rates_cd58, rates_ezh2)):
        if r1 > 0: axD.text(i - w/2, r1 + 0.6, f"{r1:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color=NAVY)
        if r2 > 0: axD.text(i + w/2, r2 + 0.6, f"{r2:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color=CRIMSON)
    axD.set_xticks(xc)
    axD.set_xticklabels([f"C{c}\n(n={n})" for c, n in zip(cl_order, ns_cl)], fontsize=8.8)
    axD.set_ylabel("Mutation Frequency (%)", fontsize=9)
    axD.set_ylim(0, 31)
    axD.set_title("D. Chapuy C1–C5 Genetic Clusters (n=131)\nSegregation of CD58 (C1/C4) vs EZH2 (C3)", fontsize=10.2, fontweight="bold")
    axD.legend(loc="upper right", fontsize=8.0, frameon=True)
    axD.grid(axis="y", alpha=0.22)

    save_fig(fig, "Figure5_Chapuy_Paired_Genomics_and_TCGA_CD58")


# =============================================================================
# FIGURE 6: Cross-Cohort Clinical Translation (LLMPP, HMRN DCA, LYSA & Triage)
# =============================================================================
def build_figure6():
    llmpp = pd.read_csv(CLEAN / "GSE10846_llmpp_scored.csv", index_col=0)
    hmrn = pd.read_csv(CLEAN / "GSE181063_hmrn_scored.csv", index_col=0)
    trans = pd.read_csv(TABLES / "15_CrossCohort_LLMPP_LYSA_by_Tier.csv")
    dca = pd.read_csv(TABLES / "14_HMRN_3yr_DCA.csv")

    fig = plt.figure(figsize=(18.0, 10.6))
    gs = gridspec.GridSpec(2, 3, hspace=0.38, wspace=0.30)

    # Panel A: LLMPP (R-CHOP vs CHOP) 3-Yr OS Gain Across Pre-Specified Tiers (Mirror of GOYA!)
    axA = fig.add_subplot(gs[0, 0])
    tl = trans[trans["Cohort"].str.startswith("LLMPP")].set_index("Tier")
    t_ord = ["Tier1_GCHOP_Favored", "Tier2_Equipoise", "Tier3_RCHOP_Favored"]
    t_lbl = ["Tier 1\n(G-CHOP Fav.)", "Tier 2\n(Equipoise)", "Tier 3\n(R-CHOP Fav.)"]
    xl = np.arange(3); w = 0.34
    axA.bar(xl - w/2, [tl.loc[t, "Rate3yr_Ctrl_%"] for t in t_ord], width=w, color=SLATE, alpha=0.75, label="CHOP (No Rituximab)")
    axA.bar(xl + w/2, [tl.loc[t, "Rate3yr_Exp_%"]  for t in t_ord], width=w, color=CRIMSON, alpha=0.88, label="R-CHOP (+ Rituximab)")
    for i, t in enumerate(t_ord):
        r = tl.loc[t]
        p_s = f"p={r['P_Adj']:.3f}"
        axA.text(i, max(r["Rate3yr_Exp_%"], r["Rate3yr_Ctrl_%"]) + 3.0,
                 f"HR={r['Adj_HR_Exp_vs_Ctrl']:.2f}\n({p_s})", ha="center", fontsize=8.2, fontweight="bold",
                 color=CRIMSON if r["P_Adj"] < 0.05 else "#444444")
    axA.set_xticks(xl); axA.set_xticklabels(t_lbl, fontsize=8.8)
    axA.set_ylim(0, 96)
    axA.set_ylabel("3-Year Overall Survival (%)", fontsize=9)
    axA.set_title("A. LLMPP (n=412): Rituximab Benefit Over CHOP\nPeaks in Tier 3 (HR=0.31) & Weakest in Tier 1", fontsize=9.8, fontweight="bold")
    axA.legend(loc="lower right", fontsize=8.0, frameon=True)
    axA.grid(axis="y", alpha=0.22)

    # Panel B: LLMPP CD59 (CDC Inhibitor) Interaction KM — Confirming Type I CDC Dependence
    axB = fig.add_subplot(gs[0, 1])
    med59 = llmpp["GENE_CD59"].median()
    llmpp["CD59_Grp"] = np.where(llmpp["GENE_CD59"] >= med59, "CD59-High", "CD59-Low")
    for (g, arm), (col, ls) in [
        (("CD59-Low",  "R-CHOP"), (TEAL, "-")),
        (("CD59-Low",  "CHOP"),   (TEAL, "--")),
        (("CD59-High", "R-CHOP"), (CRIMSON, "-")),
        (("CD59-High", "CHOP"),   (CRIMSON, "--")),
    ]:
        s = llmpp[(llmpp["CD59_Grp"]==g)&(llmpp["arm"]==arm)]
        KaplanMeierFitter().fit(s["os_years"], s["os_event"], label=f"{g} | {arm} (n={len(s)})").plot_survival_function(
            ax=axB, ci_show=False, color=col, linestyle=ls, lw=2.1)
    axB.text(0.97, 0.95, "CD59 × Rituximab P_int = 0.047\nCD59-Low: R vs CHOP HR=0.43 (p=0.0008)\nCD59-High: R vs CHOP HR=0.66 (p=0.082)",
             transform=axB.transAxes, ha="right", va="top", fontsize=7.8,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"))
    axB.set_xlim(0, 8.5); axB.set_ylim(0.25, 1.03)
    axB.set_xlabel("Time (Years)", fontsize=9); axB.set_ylabel("Overall Survival Probability", fontsize=9)
    axB.set_title("B. LLMPP Mechanistic Anchor: Complement Inhibitor\nCD59 Attenuates Type I Rituximab Benefit", fontsize=9.8, fontweight="bold")
    axB.legend(loc="lower left", fontsize=7.6, frameon=True)
    axB.grid(alpha=0.22)

    # Panel C: HMRN Real-World R-CHOP (N=802) 3-Tier OS (Predictive Specificity Proof)
    axC = fig.add_subplot(gs[0, 2])
    for tkey, nice_t, col in [
        ("Tier1_GCHOP_Favored", "Tier 1 (n=190, 5yr OS 68.2%)", NAVY),
        ("Tier2_Equipoise",     "Tier 2 (n=422, 5yr OS 66.9%)", SLATE),
        ("Tier3_RCHOP_Favored", "Tier 3 (n=190, 5yr OS 68.3%)", CRIMSON),
    ]:
        s = hmrn[hmrn["Tier"] == tkey]
        KaplanMeierFitter().fit(s["os_years"], s["os_event"], label=nice_t).plot_survival_function(
            ax=axC, ci_show=False, color=col, lw=2.2)
    axC.text(0.97, 0.95, "Uniform Real-World R-CHOP:\nNo generic prognostic separation\n→ Confirms Pure Predictive Specificity",
             transform=axC.transAxes, ha="right", va="top", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"))
    axC.set_xlim(0, 8.5); axC.set_ylim(0.45, 1.03)
    axC.set_xlabel("Time (Years)", fontsize=9); axC.set_ylabel("Overall Survival Probability", fontsize=9)
    axC.set_title("C. UK HMRN Real-World R-CHOP (n=802)\nPredictive (Not Generic Prognostic) Specificity", fontsize=9.8, fontweight="bold")
    axC.legend(loc="lower left", fontsize=8.0, frameon=True)
    axC.grid(alpha=0.22)

    # Panel D: HMRN 3-Year Decision Curve Analysis (DCA) + C-Index Gain
    axD = fig.add_subplot(gs[1, 0])
    axD.plot(dca["Threshold"], dca["NB_TreatAll"], color="#999999", linestyle="--", lw=1.4, label="Treat All")
    axD.plot(dca["Threshold"], dca["NB_TreatNone"], color="#222222", linestyle=":", lw=1.2, label="Treat None")
    axD.plot(dca["Threshold"], dca["NB_ClinicalBase"], color=BLUE, lw=2.0, label="Clinical Base (IPI+Age+MHG+COO, C=0.718)")
    axD.plot(dca["Threshold"], dca["NB_PlusAntiCD20"], color=CRIMSON, lw=2.4, label="+ Anti-CD20 Panel (C=0.739, LRT p=1e−5)")
    axD.set_xlim(0.05, 0.60); axD.set_ylim(-0.02, 0.25)
    axD.set_xlabel("3-Year Mortality Risk Threshold Probability", fontsize=9)
    axD.set_ylabel("Net Clinical Benefit", fontsize=9)
    axD.set_title("D. UK HMRN (n=606): 3-Yr Decision Curve Analysis\nIncremental Utility of Anti-CD20 Effector Panel", fontsize=9.8, fontweight="bold")
    axD.legend(loc="upper right", fontsize=7.6, frameon=True)
    axD.grid(alpha=0.22)

    # Panel E: LYSA Prospective Trials (R-ACVBP vs R-CHOP, n=204) Exploratory Comparison
    axE = fig.add_subplot(gs[1, 1])
    tly = trans[(trans["Cohort"].str.startswith("LYSA")) & (trans["Endpoint"] == "OS")].set_index("Tier")
    axE.bar(xl - w/2, [tly.loc[t, "Rate3yr_Ctrl_%"] for t in t_ord], width=w, color=SLATE, alpha=0.75, label="Standard R-CHOP (n=122)")
    axE.bar(xl + w/2, [tly.loc[t, "Rate3yr_Exp_%"]  for t in t_ord], width=w, color=TEAL, alpha=0.88, label="Intensified R-ACVBP (n=82)")
    for i, t in enumerate(t_ord):
        r = tly.loc[t]
        axE.text(i, max(r["Rate3yr_Exp_%"], r["Rate3yr_Ctrl_%"]) + 2.5,
                 f"Adj HR={r['Adj_HR_Exp_vs_Ctrl']:.2f}\n(p={r['P_Adj']:.2f})", ha="center", fontsize=8.0, color="#333333")
    axE.set_xticks(xl); axE.set_xticklabels(t_lbl, fontsize=8.8)
    axE.set_ylim(0, 112)
    axE.set_ylabel("3-Year Overall Survival (%)", fontsize=9)
    axE.set_title("E. LYSA Trials (n=204): Exploratory R-ACVBP vs R-CHOP\n(Non-Significant Interaction, p=0.12; Hypothesis-Generating)", fontsize=9.6, fontweight="bold")
    axE.legend(loc="lower right", fontsize=8.0, frameon=True)
    axE.grid(axis="y", alpha=0.22)

    # Panel F: Proposed Mechanistic & Precision Anti-CD20 Clinical Triage Schematic
    axF = fig.add_subplot(gs[1, 2])
    axF.axis("off")
    axF.set_title("F. Proposed Precision Anti-CD20 Triage Framework\n(Mechanistic Synthesis Across 6 Cohorts)", fontsize=9.8, fontweight="bold")

    boxes = [
        (0.01, 0.71, 0.98, 0.25, "#EBF5FB", NAVY,
         "TIER 1 (~20%): Effector-Rich & CD58-Low  [C1/C4-Enriched]\n"
         "• Biology: CD58–CD2 synapse lost; rich NK/C1q/Myeloid effectors\n"
         "• GOYA: G-CHOP rescues PFS (+18.6%, HR=0.42) & OS (+14.9%, HR=0.33)\n"
         "→ Strategy: Prioritize Type II Glycoengineered Anti-CD20 (G-CHOP)"),
        (0.01, 0.38, 0.98, 0.25, "#F4F6F7", SLATE,
         "TIER 2 (~60%): Discordant Dual-Axis  [Clinical Equipoise]\n"
         "• Biology: Either Effector-Rich/CD58-Hi OR Prolif-Desert/CD58-Lo\n"
         "• GOYA: Comparable 3-yr OS (83.3% vs 83.1%, HR=0.88, p=0.64)\n"
         "→ Strategy: Standard R-CHOP (or Pola-R-CHP per clinical IPI)"),
        (0.01, 0.05, 0.98, 0.25, "#FDEDEC", CRIMSON,
         "TIER 3 (~20%): Prolif/Desert & CD58-Intact  [C3/EZH2/KMT2D]\n"
         "• Biology: Immune-cold Dark-Zone; intact CD58 sustains R-CHOP\n"
         "• GOYA: R-CHOP superior (OS HR=5.01**; LLMPP vs CHOP HR=0.31*)\n"
         "→ Strategy: Retain R-CHOP (avoid G-CHOP; test EZH2i/ADC)"),
    ]
    for x0, y0, bw, bh, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x0, y0), bw, bh, boxstyle="round,pad=0.015,rounding_size=0.03",
                                       facecolor=fc, edgecolor=ec, linewidth=1.7, transform=axF.transAxes)
        axF.add_patch(rect)
        axF.text(x0 + 0.025, y0 + bh/2, txt, transform=axF.transAxes, va="center", ha="left",
                 fontsize=7.3, color="#111111", linespacing=1.35)

    save_fig(fig, "Figure6_CrossCohort_Translation_HMRN_LLMPP_LYSA")


if __name__ == "__main__":
    build_figure1()
    build_figure2()
    build_figure3()
    build_figure5()
    build_figure6()
    print("\nALL FIGURES 1, 2, 3, 5, 6 GENERATED.")
