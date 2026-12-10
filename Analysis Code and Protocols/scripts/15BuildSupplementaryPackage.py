"""
15BuildSupplementaryPackage.py
Generate six analysis-stage supplementary figures S1-S6 (300 dpi PNG and vector PDF)
in supplementary/figures/ and package COMPLETE 26-sheet Supplementary Tables S1-S10
plus machine-readable GOYA patient-level audit manifest in supplementary/tables/.
"""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from GeneSets import GENE_SETS, COMPOSITE_INDICES

PROJ = Path(__file__).resolve().parent.parent
CLEAN = PROJ / "data" / "clean"
TABLES = PROJ / "results" / "tables"
SUPP_FIG = PROJ / "supplementary" / "figures"
SUPP_TBL = PROJ / "supplementary" / "tables"
SUPP_FIG.mkdir(parents=True, exist_ok=True)
SUPP_TBL.mkdir(parents=True, exist_ok=True)

NAVY = "#1B4F72"
BLUE = "#2E86C1"
CRIMSON = "#B03A2E"
TEAL = "#148F77"
AMBER = "#D68910"
PLUM = "#7D3C98"
SLATE = "#566573"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "mathtext.default": "regular",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 10.2,
    "axes.titlesize": 10.8,
    "axes.labelsize": 10.4,
    "xtick.labelsize": 9.4,
    "ytick.labelsize": 9.4,
    "legend.fontsize": 8.8,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "NA"
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        man = p / (10 ** exp)
        return f"{man:.2f}×10$^{{{exp}}}$"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def save_supp(fig, name: str):
    fig.savefig(SUPP_FIG / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(SUPP_FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SUPP FIG] Saved {SUPP_FIG / name}.png & .pdf")


def build_figS1_tertiles(goya_qc):
    """Figure S1: GOYA QC-Clean (N=552) Equal Tertiles PFS & OS Sensitivity (CSV-driven)."""
    rmst = pd.read_csv(TABLES / "ST4_GOYA_RMST_36m_48m.csv")
    r36 = rmst[(rmst["Cohort_Set"] == "QC552_Primary") & (rmst["Horizon_Mo"] == 36) & (rmst["Stratification"] == "Tertile")]

    fig, axes = plt.subplots(2, 3, figsize=(16.8, 10.2))
    for ri, (ep, tc, ec) in enumerate([("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]):
        for ci, (tkey, ttl) in enumerate([
            ("T3_GCHOP_Favored", "Top Tertile (Highest S_dual)"),
            ("T2_Intermediate",  "Middle Tertile (Intermediate)"),
            ("T1_RCHOP_Favored", "Bottom Tertile (Lowest S_dual)"),
        ]):
            ax = axes[ri, ci]
            sub = goya_qc[goya_qc["Tertile"] == tkey]
            row = r36[(r36["Endpoint"] == ep) & (r36["Subgroup"] == tkey)].iloc[0]
            for arm_lbl, col in [("G-CHOP", NAVY), ("R-CHOP", CRIMSON)]:
                sa = sub[sub["arm"] == arm_lbl]
                KaplanMeierFitter().fit(sa[tc], sa[ec], label=f"{arm_lbl} (n={len(sa)}, ev={int(sa[ec].sum())})").plot_survival_function(
                    ax=ax, ci_show=True, color=col, lw=2.1, ci_alpha=0.14
                )
            tag = ["A", "B", "C", "D", "E", "F"][ri * 3 + ci]
            ax.set_title(
                f"{tag}. {ttl} (n={len(sub)})\nAdj HR={row['Adj_HR_G_vs_R']:.2f} ({row['Adj_HR_CI95_Lo']:.2f}–{row['Adj_HR_CI95_Hi']:.2f}), "
                f"p={fmt_p(row['P_Adj_Cox'])} | ΔRMST36={row['Diff_G_minus_R_mo']:+.2f}m",
                fontsize=9.8, fontweight="bold"
            )
            ax.set_xlabel("Time from Randomization (Years)")
            ax.set_ylabel(f"{ep} Probability")
            ax.set_ylim(0.45, 1.03)
            ax.set_xlim(0, 4.6)
            ax.legend(loc="lower left", fontsize=8.6, frameon=True)
            ax.grid(alpha=0.2)
    plt.suptitle("Supplementary Figure S1: GOYA Primary QC-Clean Set (N=552) Equal Tertile Sensitivity Stratification",
                 fontsize=12.0, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_supp(fig, "FigureS1_GOYA_Equal_Tertiles_Sensitivity")


def build_figS2_axes_ph_balance(goya_qc):
    """Figure S2: Individual Axis 1 & CD58 KM Curves + Lifelines Rank-Time PH Audit + GOYA Arm Balance (QC552)."""
    ph = pd.read_csv(TABLES / "ST4_proportional_hazards_audit.csv")
    ph_qc = ph[ph["Cohort_Set"] == "QC552_Primary"]
    t1b = pd.read_csv(TABLES / "Table1B_GOYA_randomization_balance_by_tier.csv")
    t1b_qc = t1b[t1b["Stratum"].str.contains("QC552")]

    fig = plt.figure(figsize=(18.4, 10.6))
    gs = gridspec.GridSpec(2, 3, hspace=0.40, wspace=0.38)

    specs = [
        ("Axis1", "pfs_years", "pfs_event", "PFS", "A. Axis 1 Alone (Effector−Prolif): PFS (N=552)"),
        ("Axis1", "os_years",  "os_event",  "OS",  "B. Axis 1 Alone (Effector−Prolif): OS (N=552)"),
        ("Axis2_CD58", "pfs_years", "pfs_event", "PFS", "D. Axis 2 Alone (CD58): PFS (N=552)"),
        ("Axis2_CD58", "os_years",  "os_event",  "OS",  "E. Axis 2 Alone (CD58): OS (N=552)"),
    ]
    for (r, c), (feat, tc, ec, ep, ttl) in zip([(0, 0), (0, 1), (1, 0), (1, 1)], specs):
        ax = fig.add_subplot(gs[r, c])
        med = goya_qc[feat].median()
        tmp = np.where(goya_qc[feat] >= med, "High", "Low")
        for (g, arm), (col, ls) in [(("High", "G-CHOP"), (NAVY, "-")), (("High", "R-CHOP"), (NAVY, "--")),
                                    (("Low", "G-CHOP"), (CRIMSON, "-")), (("Low", "R-CHOP"), (CRIMSON, "--"))]:
            s = goya_qc[(tmp == g) & (goya_qc["arm"] == arm)]
            KaplanMeierFitter().fit(s[tc], s[ec], label=f"{g} | {arm} (n={len(s)}, ev={int(s[ec].sum())})").plot_survival_function(
                ax=ax, ci_show=False, color=col, linestyle=ls, lw=2.0
            )
        ax.set_title(ttl, fontsize=10.6, fontweight="bold")
        ax.set_xlabel("Time (Years)")
        ax.set_ylabel(f"{ep} Probability")
        ax.set_ylim(0.45, 1.03)
        ax.set_xlim(0, 4.6)
        ax.legend(loc="lower left", fontsize=8.4, frameon=True)
        ax.grid(alpha=0.2)

    # Panel C: Lifelines Rank-Time Proportional Hazards Diagnostic
    axC = fig.add_subplot(gs[0, 2])
    ph_p = ph_qc[ph_qc["Endpoint"] == "PFS"].set_index("Variable")
    ph_o = ph_qc[ph_qc["Endpoint"] == "OS"].set_index("Variable")
    vars_p = list(ph_p.index)
    nice_ph = {"S_dual": "S_dual (Main)", "S_x_Tx": "S_dual × Tx", "cycles": "Planned Cycles",
               "ipi_ord": "IPI Score", "is_ABC": "COO (ABC)", "is_Unclass": "COO (Unclass)",
               "is_COO_miss": "COO (Missing)", "is_gchop": "Treatment Arm"}
    yp = np.arange(len(vars_p)); w = 0.36
    axC.axvline(0.05, color=CRIMSON, linestyle="--", lw=1.2, label="Threshold (p=0.05)")
    axC.barh(yp + w / 2, ph_p["P_PH_Violation"].values, height=w, color=BLUE, alpha=0.85, label="PFS Model")
    axC.barh(yp - w / 2, ph_o.loc[vars_p, "P_PH_Violation"].values, height=w, color=TEAL, alpha=0.85, label="OS Model")
    axC.set_yticks(yp)
    axC.set_yticklabels([nice_ph.get(v, v) for v in vars_p], fontsize=9.0)
    axC.set_xlim(0, 1.08)
    axC.set_xlabel("Lifelines Rank-Time PH Test P-Value")
    axC.set_title("C. Proportional Hazards Diagnostic\n(Lifelines Rank-Time Test, Primary N=552)", fontsize=10.4, fontweight="bold")
    axC.legend(loc="lower right", fontsize=8.4, frameon=True)
    axC.grid(axis="x", alpha=0.2)

    # Panel F: GOYA Randomization Balance (QC552)
    axF = fig.add_subplot(gs[1, 2])
    hm = t1b_qc.set_index("Stratum")[["P_IPI", "P_GCB", "P_ABC", "P_Sex", "P_Cycles"]]
    hm.index = ["Overall\n(N=552)", "Tier 1\n(G-Fav)", "Tier 2\n(Interm.)", "Tier 3\n(R-Fav)"]
    hm.columns = ["IPI\n(High)", "COO\n(GCB)", "COO\n(ABC)", "Sex\n(Male)", "Cycles\n(6 vs 8)"]
    sns.heatmap(hm, ax=axF, cmap="YlGn", vmin=0, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 9.4},
                linewidths=0.8, linecolor="white", cbar_kws={"label": "Fisher Exact P (G vs R)", "shrink": 0.85})
    axF.set_title("F. GOYA Arm Balance by Tier (QC-Clean N=552)\n(IPI, COO & Sex Balanced; Cycles Adjusted & Stratified)", fontsize=10.2, fontweight="bold")
    axF.set_ylabel("")
    axF.tick_params(axis="y", rotation=0, labelsize=9.2)
    save_supp(fig, "FigureS2_Individual_Axes_PH_and_Balance")


def build_figS3_official_ext_and_llmpp_lysa(goya_qc):
    """Figure S3: Official Ennishi 104-Gene DHITsig+CD58 Sensitivity + LLMPP Historical Confounding Audit + LYSA Regimen Sensitivity."""
    llmpp = pd.read_csv(CLEAN / "GSE10846_llmpp_scored.csv", index_col=0)
    ll_aud = pd.read_csv(TABLES / "ST10_LLMPP_confounding_audit.csv").iloc[0]
    lysa_s = pd.read_csv(TABLES / "ST10_LYSA_regimen_sensitivity.csv")

    fig = plt.figure(figsize=(19.2, 10.6))
    gs = gridspec.GridSpec(2, 3, hspace=0.42, wspace=0.46)

    # Top row (A-C): Official Ennishi 104-Gene DHITsig (-DHITsig - CD58) tertiles in GOYA QC552 PFS
    g = goya_qc.copy()
    q33, q67 = g["S_dual_Ennishi104_CD58"].quantile([1 / 3, 2 / 3])
    g["En_Tert"] = pd.cut(g["S_dual_Ennishi104_CD58"], [-np.inf, q33, q67, np.inf], labels=["Bottom", "Middle", "Top"])
    covs = ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"]
    for ci, (ek, ttl) in enumerate([
        ("Top",    "A. Ennishi 104-Gene Weighted Score + CD58\nTop Tertile (PFS, N=552)"),
        ("Middle", "B. Ennishi 104-Gene Weighted Score + CD58\nMiddle Tertile (PFS, N=552)"),
        ("Bottom", "C. Ennishi 104-Gene Weighted Score + CD58\nBottom Tertile (PFS, N=552)"),
    ]):
        ax = fig.add_subplot(gs[0, ci])
        sub = g[g["En_Tert"] == ek]
        for arm_lbl, col in [("G-CHOP", NAVY), ("R-CHOP", CRIMSON)]:
            sa = sub[sub["arm"] == arm_lbl]
            KaplanMeierFitter().fit(sa["pfs_years"], sa["pfs_event"], label=f"{arm_lbl} (n={len(sa)}, ev={int(sa['pfs_event'].sum())})").plot_survival_function(
                ax=ax, ci_show=True, color=col, lw=2.0, ci_alpha=0.14
            )
        vc = [c for c in covs if sub[c].nunique() > 1]
        cph = CoxPHFitter(penalizer=0.001).fit(sub[["pfs_years", "pfs_event", "is_gchop"] + vc].dropna(), "pfs_years", "pfs_event")
        hr = cph.summary.loc["is_gchop", "exp(coef)"]; pa = cph.summary.loc["is_gchop", "p"]
        ax.set_title(f"{ttl}\nAdj HR={hr:.2f} (p={fmt_p(pa)})", fontsize=10.0, fontweight="bold")
        ax.set_xlabel("Time (Years)"); ax.set_ylabel("PFS Probability")
        ax.set_ylim(0.45, 1.03); ax.set_xlim(0, 4.6)
        ax.legend(loc="lower left", fontsize=8.4, frameon=True); ax.grid(alpha=0.2)

    # Bottom Left (D): LLMPP Historical Era/Batch Confounding Distribution (AUC=0.810!)
    axD = fig.add_subplot(gs[1, 0])
    for arm_lbl, col in [("R-CHOP", NAVY), ("CHOP", CRIMSON)]:
        vals = llmpp.loc[llmpp["arm"] == arm_lbl, "S_dual"].dropna()
        sns.kdeplot(vals, ax=axD, color=col, fill=True, alpha=0.28, lw=2.0, label=f"{arm_lbl} (n={len(vals)})")
    axD.axvline(0, color="#444444", ls="--", lw=1.0)
    axD.set_xlabel("Locked S_dual Score in LLMPP (GSE10846)")
    axD.set_ylabel("Density")
    axD.set_title(
        f"D. LLMPP Historical Batch/Era Confounding\n"
        f"AUC(-S_dual: R vs CHOP)={ll_aud['AUC_negSdual_Separating_RCHOP_vs_CHOP']:.3f} | 2-df LRT p={ll_aud['Tier_2df_LRT_P']:.3f}",
        fontsize=9.8, fontweight="bold"
    )
    axD.legend(loc="upper left", fontsize=8.6, frameon=True); axD.grid(alpha=0.2)

    # Bottom Middle (E): LLMPP Severe Arm Imbalance Across Tiers
    axE = fig.add_subplot(gs[1, 1])
    ct = pd.crosstab(llmpp["Tier"], llmpp["arm"]).reindex(["Tier1_GCHOP_Favored", "Tier2_Intermediate", "Tier3_RCHOP_Favored"])
    x = np.arange(3); w = 0.36
    b1 = axE.bar(x - w / 2, ct["CHOP"].values, width=w, color=CRIMSON, alpha=0.85, label="Historical CHOP (n=180)")
    b2 = axE.bar(x + w / 2, ct["R-CHOP"].values, width=w, color=NAVY, alpha=0.85, label="R-CHOP-like (n=232)")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            axE.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{int(h)}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    axE.set_xticks(x); axE.set_xticklabels(["Tier 1", "Tier 2", "Tier 3"])
    axE.set_ylim(0, 175); axE.set_ylabel("Patient Count")
    axE.set_title(f"E. LLMPP Non-Overlapping Support Across Tiers\nCont. Interaction HR={ll_aud['Cont_Interaction_HR']:.2f} (p={ll_aud['Cont_Interaction_P']:.3f}) -> Excluded",
                  fontsize=9.8, fontweight="bold")
    axE.legend(loc="upper right", fontsize=8.4, frameon=True); axE.grid(axis="y", alpha=0.2)

    # Bottom Right (F): LYSA Regimen-Specific & No-R-Mini-CHOP Sensitivity Forest
    axF = fig.add_subplot(gs[1, 2])
    y = np.arange(len(lysa_s))
    cols = [BLUE if e == "PFS" else TEAL for e in lysa_s["Endpoint"]]
    axF.axvline(1.0, color="#333333", ls="--", lw=1.1)
    short_names = [
        "All Regimens", "All Regimens",
        "Excl. Mini-CHOP", "Excl. Mini-CHOP",
        "Conso Only", "Conso Only",
    ]
    for i, r in lysa_s.iterrows():
        hi_plot = min(r["CI95_Hi"], 5.2)
        axF.errorbar(r["Cont_Sdual_x_Regimen_HR"], i,
                     xerr=[[r["Cont_Sdual_x_Regimen_HR"] - r["CI95_Lo"]], [hi_plot - r["Cont_Sdual_x_Regimen_HR"]]],
                     fmt="o", color=cols[i], ecolor="#444444", elinewidth=1.4, capsize=3.2, markersize=6.2)
        axF.text(5.35, i, f"HR={r['Cont_Sdual_x_Regimen_HR']:.2f} ({r['CI95_Lo']:.2f}–{r['CI95_Hi']:.2f}), p={r['P_Interaction']:.2f}",
                 va="center", fontsize=8.0)
    lbls = [f"{short_names[i]}\n({r['Endpoint']}, n={r['N']})" for i, r in lysa_s.iterrows()]
    axF.set_yticks(y); axF.set_yticklabels(lbls, fontsize=8.2)
    axF.invert_yaxis()
    axF.set_xlim(0.40, 8.85)
    axF.set_xticks([0.5, 1.0, 2.0, 3.0, 4.0, 5.0])
    axF.set_xlabel("Continuous S_dual × R-ACVBP Interaction HR (95% CI)")
    axF.set_title("F. LYSA (GSE87371) Regimen Sensitivity\n(Incl. & Excl. R-Mini-CHOP21: No Interaction)", fontsize=9.8, fontweight="bold")
    axF.grid(axis="x", alpha=0.2)

    save_supp(fig, "FigureS3_External_DHITsig_LLMPP_Confounding_and_LYSA")


def build_figS4_scrna_calibration():
    """Figure S4: GSE182434 Detection Rates, LODO Deconvolution Calibration & GOYA 12-State Deconv BH FDR."""
    intr = pd.read_csv(TABLES / "ST7_scRNA_malignant_B_intrinsic_expression.csv")
    cal = pd.read_csv(TABLES / "ST7_scRNA_deconv_pseudobulk_calibration.csv")
    dec = pd.read_csv(TABLES / "ST7_GOYA_scRNA_deconv_interactions.csv")

    fig = plt.figure(figsize=(20.4, 6.6))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.2, 0.95, 1.15], wspace=0.66)

    # Panel A: Malignant B vs Intra-DLBCL Normal B vs Single-Donor Tonsil Reference
    axA = fig.add_subplot(gs[0])
    x = np.arange(len(intr)); w = 0.27
    axA.bar(x - w, intr["MaligB_PctPos"], width=w, color=CRIMSON, alpha=0.88, label="Malignant B (4 DLBCL donors)")
    axA.bar(x, intr["NormB_inDLBCL_PctPos"], width=w, color=BLUE, alpha=0.85, label="Normal B in DLBCL")
    axA.bar(x + w, intr["SingleTonsilRef_PctPos"], width=w, color=TEAL, alpha=0.85, label="Single-Donor Tonsil Ref")
    axA.set_xticks(x); axA.set_xticklabels(intr["Gene"], rotation=42, ha="right", fontsize=8.8)
    axA.set_ylabel("Cells with Non-Zero Counts (%)"); axA.set_ylim(0, 118)
    axA.set_title("A. GSE182434 Detection Rates (Malignant vs Normal B)", fontsize=10.6, fontweight="bold")
    axA.legend(loc="upper right", fontsize=8.2, frameon=True); axA.grid(axis="y", alpha=0.2)

    # Panel B: Leave-One-Donor-Out Synthetic Pseudobulk Deconvolution Calibration
    axB = fig.add_subplot(gs[1])
    cal_s = cal.sort_values("LODO_Pearson_r")
    yb = np.arange(len(cal_s))
    axB.barh(yb, cal_s["LODO_Pearson_r"], color=NAVY, alpha=0.85)
    for i, r in enumerate(cal_s["LODO_Pearson_r"]):
        axB.text(r + 0.02, i, f"r={r:.2f}", va="center", fontsize=8.6)
    axB.set_yticks(yb); axB.set_yticklabels(cal_s["State"].str.replace("_", " "), fontsize=8.6)
    axB.set_xlim(0, 1.15)
    axB.set_xlabel("Leave-One-Donor-Out Pearson r (100 Synthetic Mixtures)")
    axB.set_title("B. Nu-SVR Deconvolution Calibration", fontsize=10.6, fontweight="bold")
    axB.grid(axis="x", alpha=0.2)

    # Panel C: GOYA QC552 Nu-SVR 12-State Interaction Forest (Showing Nominal P & True 12-State BH q!)
    axC = fig.add_subplot(gs[2])
    dp = dec[dec["Endpoint"] == "PFS"].sort_values("P_Interaction").reset_index(drop=True)
    do = dec[dec["Endpoint"] == "OS"].set_index("Deconv_State")
    yc = np.arange(len(dp))
    axC.axvline(1.0, color="#333333", ls="--", lw=1.0)
    for i, r in dp.iterrows():
        st = r["Deconv_State"]
        hi_p = min(r["CI95_High"], 3.1)
        axC.errorbar(r["HR_Interaction"], i - 0.16,
                     xerr=[[r["HR_Interaction"] - r["CI95_Low"]], [hi_p - r["HR_Interaction"]]],
                     fmt="o", color=BLUE, capsize=2.5, markersize=4.8, label="PFS" if i == 0 else "")
        ro = do.loc[st]
        hi_o = min(ro["CI95_High"], 3.1)
        axC.errorbar(ro["HR_Interaction"], i + 0.16,
                     xerr=[[ro["HR_Interaction"] - ro["CI95_Low"]], [hi_o - ro["HR_Interaction"]]],
                     fmt="s", color=CRIMSON, capsize=2.5, markersize=4.8, label="OS" if i == 0 else "")
        if ro["CI95_High"] > 3.1:
            axC.text(3.15, i + 0.16, f"→{ro['CI95_High']:.1f}", va="center", ha="left", fontsize=7.6, color=CRIMSON, fontweight="bold")
    yl = [f"{r['Deconv_State'].replace('SC_','')} ({r['Mean_Frac_%']:.1f}%, q={r['BH_FDR_12']:.2f})" for _, r in dp.iterrows()]
    axC.set_yticks(yc); axC.set_yticklabels(yl, fontsize=8.0)
    axC.invert_yaxis()
    axC.set_xlim(0.0, 3.65)
    axC.set_xlabel("Interaction HR in GOYA QC552 (95% CI; All q>0.15)")
    axC.set_title("C. GOYA Deconvolved Cell States (with BH q)", fontsize=10.6, fontweight="bold")
    axC.legend(loc="lower right", fontsize=8.4, frameon=True); axC.grid(axis="x", alpha=0.2)

    save_supp(fig, "FigureS4_scRNA_Calibration_and_Deconv_BH")


def build_figS5_exact4000_and_cohort_matrix():
    """Figure S5: 4,000-Gene CoxPH Scan (PFS & OS, QC552) + Per-Cohort R-CHOP OS Consistency Matrix."""
    u_pfs = pd.read_csv(TABLES / "10_GOYA_unbiased_PFS_top120_genes.csv")
    u_os  = pd.read_csv(TABLES / "11_GOYA_unbiased_OS_top120_genes.csv")
    meta  = pd.read_csv(TABLES / "08_RCHOP_4cohort_meta_OS.csv").set_index("Feature")

    fig, axes = plt.subplots(1, 3, figsize=(19.8, 6.6))
    min_q_pfs = u_pfs["BH_FDR_4000"].min()
    min_q_os  = u_os["BH_FDR_4000"].min()

    for idx, (df_u, ttl) in enumerate([
        (u_pfs, f"A. Audited Exact 4,000-Gene Scan: GOYA PFS\n(QC-Clean N=552; Min 4000-Gene BH q={min_q_pfs:.2f})"),
        (u_os,  f"B. Audited Exact 4,000-Gene Scan: GOYA OS\n(QC-Clean N=552; Min 4000-Gene BH q={min_q_os:.2f})"),
    ]):
        ax = axes[idx]
        d = df_u.head(20).iloc[::-1]
        y = np.arange(len(d))
        cols = [TEAL if h < 1 else CRIMSON for h in d["HR_Inter"]]
        ax.barh(y, np.log2(d["HR_Inter"]), color=cols, alpha=0.84)
        yt = [f"{r['Gene']} (p={r['P_Inter']:.1e})" if r["P_Inter"] < 0.001 else f"{r['Gene']} (p={r['P_Inter']:.3f})" for _, r in d.iterrows()]
        ax.set_yticks(y); ax.set_yticklabels(yt, fontsize=8.6)
        ax.axvline(0, color="#222222", lw=1.0)
        ax.set_xlabel("log2(Exact Cox Interaction HR, G-CHOP vs R-CHOP)")
        ax.set_title(ttl, fontsize=10.2, fontweight="bold")
        ax.grid(axis="x", alpha=0.2)

    # Panel C: Per-cohort R-CHOP OS HR heatmap (Exact Modeled Ns + Leave-GOYA External RE + All 4 RE)
    axC = axes[2]
    top_f = [
        ("GCB_LightZone_Diff", "GCB Light-Zone Diff."),
        ("IDX_CD20_minus_FCGR2B", "CD20 − FCGR2B"),
        ("Lysosomal_LMP_Program", "Lysosomal LMP"),
        ("GENE_CD58", "CD58 (Immune Synapse)"),
        ("Macrophage_M1_Pro", "M1 Pro-Phagocytic"),
        ("CD20_Single", "CD20 (MS4A1)"),
        ("NK_ADCC_Effector", "NK-ADCC Effector"),
        ("T_Cell_Effector", "T-Cell Effector"),
        ("Stromal_1_ECM", "Stromal-1 ECM"),
        ("GENE_MYC", "MYC (Risk)"),
    ]
    hm = meta.loc[[k for k, _ in top_f], ["HR_HMRN", "HR_LLMPP_R", "HR_LYSA_R", "LeaveGOYA_RE_HR", "HR_GOYA_R", "Meta_RE_HR"]].copy()
    hm.index = [lbl for _, lbl in top_f]
    hm.columns = ["HMRN\n(n=606)", "LLMPP-R\n(n=232)", "LYSA-R\n(n=122)", "Leave-GOYA\n(N=960)", "GOYA-R\n(n=271)", "All 4\n(N=1,231)"]
    sns.heatmap(hm, ax=axC, cmap="RdBu_r", center=1.0, vmin=0.65, vmax=1.35, annot=True, fmt=".2f",
                annot_kws={"size": 8.6}, linewidths=0.6, linecolor="white", cbar_kws={"label": "OS HR (R-CHOP)"})
    axC.set_title("C. Per-Cohort R-CHOP OS Consistency Matrix\n(Exact Modeled Complete-Case Ns)", fontsize=10.4, fontweight="bold")
    axC.set_ylabel("")
    axC.tick_params(axis="y", labelsize=8.8)
    axC.tick_params(axis="x", rotation=0, labelsize=7.9)

    plt.tight_layout()
    save_supp(fig, "FigureS5_Unbiased_Scan_and_Cohort_Matrix")


def build_figS6_exploratory_oof_itr():
    """Figure S6: Exploratory 10-Fold Out-of-Fold Fitted Binary ITR KM Curves (Moved from Main Fig 3I)."""
    oof_pfs = pd.read_csv(TABLES / "ST6_OOF_ITR_predictions_PFS.csv", index_col=0)
    oof_os  = pd.read_csv(TABLES / "ST6_OOF_ITR_predictions_OS.csv", index_col=0)
    oof_sum = pd.read_csv(TABLES / "ST6_GOYA_10fold_OOF_ITR_utility.csv").set_index("Endpoint")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    for idx, (df_o, tc, ec, ep, tag, c1, c2) in enumerate([
        (oof_pfs, "pfs_years", "pfs_event", "PFS", "A", TEAL, CRIMSON),
        (oof_os,  "os_years",  "os_event",  "OS",  "B", NAVY, CRIMSON),
    ]):
        ax = axes[idx]
        r = oof_sum.loc[ep]
        co = df_o[df_o["oof_concordant"] == 1]
        di = df_o[df_o["oof_concordant"] == 0]
        KaplanMeierFitter().fit(co[tc], co[ec], label=f"OOF Guided (n={len(co)}, ev={int(co[ec].sum())}; 3yr {r['Rate3yr_Conc_%']:.1f}%)").plot_survival_function(
            ax=ax, ci_show=True, color=c1, lw=2.3, ci_alpha=0.14
        )
        KaplanMeierFitter().fit(di[tc], di[ec], label=f"Opposite Arm (n={len(di)}, ev={int(di[ec].sum())}; 3yr {r['Rate3yr_Opposite_%']:.1f}%)").plot_survival_function(
            ax=ax, ci_show=True, color=c2, lw=2.2, ci_alpha=0.14
        )
        ax.set_title(
            f"{tag}. Exploratory 10-Fold OOF Binary ITR: {ep} (N=552)\n"
            f"Adj HR={r['Adj_HR_Conc_vs_Opposite']:.2f} ({r['CI95_Lo']:.2f}–{r['CI95_Hi']:.2f}), "
            f"p={fmt_p(r['P_Adj_Conc_vs_Opposite'])} | Discordant vs Fixed Rule: {int(r['N_Discordant_vs_FixedRule'])}",
            fontsize=10.2, fontweight="bold"
        )
        ax.set_xlabel("Time from Randomization (Years)")
        ax.set_ylabel(f"{ep} Probability")
        ax.set_ylim(0.50, 1.03); ax.set_xlim(0, 4.6)
        ax.legend(loc="lower left", fontsize=8.8, frameon=True)
        ax.grid(alpha=0.2)
    plt.suptitle("Supplementary Figure S6: Exploratory 10-Fold Out-of-Fold Fitted Binary Rule (Distinct from Fixed 3-Tier Policy in Main Fig 3I)",
                 fontsize=11.4, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_supp(fig, "FigureS6_Exploratory_10Fold_OOF_ITR")


def package_supplementary_tables():
    """Package COMPLETE 26-sheet Supplementary Tables S1-S10 + GOYA patient-level audit manifest."""
    cov = pd.read_csv(TABLES / "02_geneset_coverage.csv", index_col=0)
    e125 = pd.read_pickle(CLEAN / "GSE125966_expr.pkl")

    a1_modules = ["MHC_II_Presentation", "Complement_Classical", "Macrophage_ADCP", "NK_ADCC_Effector", "DarkZone_MHG_Prolif"]
    a1_unique = sorted(set(g for m in a1_modules for g in GENE_SETS[m]))
    sdual_unique = sorted(set(a1_unique + ["CD58"]))
    a1_in_goya = [g for g in a1_unique if g in e125.index]
    sdual_in_goya = [g for g in sdual_unique if g in e125.index]
    sdual_miss_goya = sorted(set(sdual_unique) - set(sdual_in_goya))

    gs_rows = []
    for k, genes in GENE_SETS.items():
        gs_rows.append({
            "Signature": k, "Type": "Gene_Set", "N_Unique_Genes": len(set(genes)),
            "Constituent_Genes_or_Formula": ", ".join(genes),
            "GOYA_Cov": cov.loc[k, "GOYA_RNAseq"] if k in cov.index else "",
            "HMRN_Cov": cov.loc[k, "HMRN_DASL"] if k in cov.index else "",
            "LLMPP_Cov": cov.loc[k, "LLMPP_GPL570"] if k in cov.index else "",
            "LYSA_Cov": cov.loc[k, "LYSA_GPL570"] if k in cov.index else "",
            "Notes": "Missing in GOYA: HLA-DRA, HLA-DPA1, HLA-DPB1" if k == "MHC_II_Presentation" else "",
        })
    for k, (gp, gn) in COMPOSITE_INDICES.items():
        gs_rows.append({
            "Signature": k, "Type": "Composite_Index", "N_Unique_Genes": 2,
            "Constituent_Genes_or_Formula": f"z({gp}) - z({gn})",
            "GOYA_Cov": "Derived", "HMRN_Cov": "Derived", "LLMPP_Cov": "Derived", "LYSA_Cov": "Derived", "Notes": "",
        })
    gs_rows.append({
        "Signature": "Axis1_EffectorProlif (LOCKED)", "Type": "Primary_Axis", "N_Unique_Genes": len(a1_unique),
        "Constituent_Genes_or_Formula": "z(mean[MHC_II, Complement_Classical, Macrophage_ADCP, NK_ADCC] - DarkZone_MHG_Prolif)",
        "GOYA_Cov": f"{len(a1_in_goya)}/{len(a1_unique)}", "HMRN_Cov": "Verified", "LLMPP_Cov": "Verified", "LYSA_Cov": "Verified",
        "Notes": f"Missing in GOYA: {', '.join(sdual_miss_goya)}",
    })
    gs_rows.append({
        "Signature": "S_dual (LOCKED EQUAL-WEIGHT 1:1)", "Type": "Primary_Score", "N_Unique_Genes": len(sdual_unique),
        "Constituent_Genes_or_Formula": "z(z[Axis1_EffectorProlif] - z[CD58])",
        "GOYA_Cov": f"{len(sdual_in_goya)}/{len(sdual_unique)}", "HMRN_Cov": "Verified", "LLMPP_Cov": "Verified", "LYSA_Cov": "Verified",
        "Notes": "Exact deduplicated count across 5 modules + CD58 = 58 unique genes (55 present in GOYA)",
    })
    gs_rows.append({
        "Signature": "ESTIMATE_ssGSEA (Yoshihara 2013)", "Type": "External_Official_Benchmark", "N_Unique_Genes": 282,
        "Constituent_Genes_or_Formula": "Exact tidyestimate::estimate_score ssGSEA (alpha=0.25) on 141 Stromal + 141 Immune genes",
        "GOYA_Cov": "277/282 (141S+136I)", "HMRN_Cov": "NA", "LLMPP_Cov": "NA", "LYSA_Cov": "NA",
        "Notes": "5 missing immune genes in GOYA are polymorphic HLA loci (HLA-DRA/DPA1/DPB1/B/E)",
    })
    gs_rows.append({
        "Signature": "Ennishi104_WeightedScore (Ennishi JCO 2019 weights)", "Type": "External_Weighted_Continuous_Score", "N_Unique_Genes": 104,
        "Constituent_Genes_or_Formula": "Within-cohort Z-standardized weighted linear predictor sum(w_j * z_j) using published ajiangsfu/PRPS 104-gene weights",
        "GOYA_Cov": "100/104", "HMRN_Cov": "NA", "LLMPP_Cov": "NA", "LYSA_Cov": "NA",
        "Notes": "Continuous score using published weights (original classifier targets GCB-DLBCL with class probabilities); HGNC aliases ACPP->ACP3, LRRC75A-AS1->SNHG29",
    })
    df_s1 = pd.DataFrame(gs_rows)

    sheets = [
        ("TableS1_GeneSets_Coverage", df_s1),
        ("TableS2_GOYA_PFS_80Screen", pd.read_csv(TABLES / "03_GOYA_PFS_interaction.csv")),
        ("TableS3_GOYA_OS_80Screen", pd.read_csv(TABLES / "04_GOYA_OS_interaction.csv")),
        ("TableS4a_GOYA_QC_and_Rep", pd.read_csv(TABLES / "ST0_GOYA_trial_vs_rnaseq_representativeness.csv")),
        ("TableS4b_GOYA_StressTests", pd.read_csv(TABLES / "ST1_ST4_GOYA_multivariable_stress_tests.csv")),
        ("TableS4c_GOYA_Diagnostics", pd.read_csv(TABLES / "ST4_GOYA_interaction_diagnostics.csv")),
        ("TableS5a_GOYA_RMST_36m48m", pd.read_csv(TABLES / "ST4_GOYA_RMST_36m_48m.csv")),
        ("TableS5b_GOYA_PH_Audit", pd.read_csv(TABLES / "ST4_proportional_hazards_audit.csv")),
        ("TableS6a_GOYA_Subgroups", pd.read_csv(TABLES / "ST5_GOYA_subgroup_forest.csv")),
        ("TableS6b_GOYA_FixedRule3000", pd.read_csv(TABLES / "ST6_GOYA_fixed_rule_utility_boot3000.csv")),
        ("TableS6c_GOYA_Boot1000_Perm", pd.read_csv(TABLES / "ST6_GOYA_bootstrap_summary.csv")),
        ("TableS6d_GOYA_Permutations", pd.read_csv(TABLES / "ST6_GOYA_permutation_test.csv")),
        ("TableS6e_GOYA_OOF_Explor", pd.read_csv(TABLES / "ST6_GOYA_10fold_OOF_ITR_utility.csv")),
        ("TableS7a_scRNA_DonorPB", pd.read_csv(TABLES / "ST7_scRNA_donor_pseudobulk.csv")),
        ("TableS7b_scRNA_CoExpr", pd.read_csv(TABLES / "ST7_scRNA_donor_target_effector_coexpr.csv")),
        ("TableS7c_scRNA_DeconvCalib", pd.read_csv(TABLES / "ST7_scRNA_deconv_pseudobulk_calibration.csv")),
        ("TableS7d_GOYA_Deconv_BH", pd.read_csv(TABLES / "ST7_GOYA_scRNA_deconv_interactions.csv")),
        ("TableS8a_Chapuy_147Events", pd.read_csv(TABLES / "ST8_Chapuy_all158_genomic_events_vs_Axis1.csv")),
        ("TableS8b_Chapuy_WES_Purity", pd.read_csv(TABLES / "ST8_Chapuy_WES_purity_validation.csv")),
        ("TableS8c_TCGA_CD58_Groups", pd.read_csv(TABLES / "ST8_TCGA_CD58_groups.csv")),
        ("TableS8d_TCGA_CD58_Tests", pd.read_csv(TABLES / "ST8_TCGA_CD58_tests.csv")),
        ("TableS9a_CD58_Meta_Detail", pd.read_csv(TABLES / "ST9_CD58_RCHOP_Meta_Detailed.csv")),
        ("TableS9b_AllFeat_Meta_OS", pd.read_csv(TABLES / "08_RCHOP_4cohort_meta_OS.csv")),
        ("TableS10a_HMRN_Inc_Models", pd.read_csv(TABLES / "ST10_HMRN_incremental_models.csv")),
        ("TableS10b_LLMPP_Confound", pd.read_csv(TABLES / "ST10_LLMPP_confounding_audit.csv")),
        ("TableS10c_LYSA_RegimenSens", pd.read_csv(TABLES / "ST10_LYSA_regimen_sensitivity.csv")),
    ]

    for old_f in SUPP_TBL.glob("*.csv"):
        old_f.unlink()

    xlsx_path = SUPP_TBL / "Supplementary_Tables_S1_to_S10.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for name, df in sheets:
            df.to_csv(SUPP_TBL / f"{name}.csv", index=False)
            df.to_excel(writer, sheet_name=name[:31], index=False)

    g553 = pd.read_csv(CLEAN / "GSE125966_goya_scored.csv", index_col=0)
    g552 = pd.read_csv(CLEAN / "GSE125966_goya_scored_qc552.csv", index_col=0)
    qc = pd.read_csv(TABLES / "ST0_GOYA_sample_QC_audit.csv", index_col=0)
    manifest = qc[["pct_at_min", "iqr", "corr_to_cohort_median", "n_genes_gt0", "qc_primary_pass_552", "qc_strict_pass_548"]].join(
        g553[["arm", "ipi_group", "ipi_ord", "coo", "cycles", "sex", "region",
              "pfs_days", "pfs_years", "pfs_event", "os_days", "os_years", "os_event",
              "ESTIMATE_Stromal_ssGSEA", "ESTIMATE_Immune_ssGSEA", "ESTIMATE_Score_ssGSEA", "Ennishi104_DHITsig"]]
    )
    manifest["QC_Exclusion_Reason"] = np.where(manifest["qc_primary_pass_552"], "Included_Primary_QC552",
                                               "Excluded_Degenerate_Profile_IQR0_75.7pctAtFloor")
    manifest = manifest.join(g552[["Axis1", "Axis2_CD58", "S_dual", "Tier", "Tertile"]].add_prefix("Primary552_"))
    manifest.to_csv(SUPP_TBL / "GOYA_PatientLevel_Audit_Manifest.csv")
    print(f"[SUPP TBL] Packaged {len(sheets)} complete sheets + GOYA patient manifest -> {xlsx_path}")


if __name__ == "__main__":
    # Remove earlier analysis-stage plot files before regenerating figures S1-S6
    for old_p in SUPP_FIG.glob("FigureS*.*"):
        old_p.unlink()
    goya_qc = pd.read_csv(CLEAN / "GSE125966_goya_scored_qc552.csv", index_col=0)
    build_figS1_tertiles(goya_qc)
    build_figS2_axes_ph_balance(goya_qc)
    build_figS3_official_ext_and_llmpp_lysa(goya_qc)
    build_figS4_scrna_calibration()
    build_figS5_exact4000_and_cohort_matrix()
    build_figS6_exploratory_oof_itr()
    package_supplementary_tables()
    print("\nAnalysis-stage supplementary figures S1-S6 and tables S1-S10 generated.")
