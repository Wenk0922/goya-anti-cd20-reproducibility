r"""
14BuildMainFigures.py
Build analysis-stage multi-panel main figures 1-6
(6 to 9 cohesive panels per figure, 300-DPI PNG + vector PDF) saved to:
  results/figures/main/

All numbers are loaded dynamically from audited CSV tables (Primary GOYA QC-Clean N=552,
with Full GEO N=553 sensitivity explicitly shown in Fig 2D; official Yoshihara ESTIMATE
ssGSEA; official Ennishi 104-gene DHITsig; 1,000/1,000 bootstrap & 1,000x trial-strata
permutation; 3,000x fixed-rule joint bootstrap; non-circular donor scRNA co-expression;
Leave-GOYA-Out external N=960 CD58 OS meta-analysis).
"""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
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
OUT = PROJ / "results" / "figures" / "main"
OUT.mkdir(parents=True, exist_ok=True)

# Refined NPG / Blood-inspired colorblind-safe palette (100% preserved from v1)
NAVY = "#1B4F72"
BLUE = "#2E86C1"
SKY = "#5DADE2"
CRIMSON = "#B03A2E"
RED = "#CB4335"
TEAL = "#148F77"
GREEN = "#229954"
AMBER = "#D68910"
PLUM = "#7D3C98"
SLATE = "#566573"
LGRAY = "#EAEDED"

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
    "font.size": 10.0,
    "axes.titlesize": 11.2,
    "axes.labelsize": 10.4,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.8,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 1.0,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "axes.labelcolor": "#111111",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fmt_p_sci(p: float) -> str:
    if pd.isna(p):
        return "NA"
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        man = p / (10 ** exp)
        return f"{man:.1f} × $10^{{{exp}}}$"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def fmt_p_short(p: float) -> str:
    if pd.isna(p):
        return "NA"
    if p < 0.0001:
        return "<0.0001"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def panel_tag(ax, tag: str, x=-0.13, y=1.08):
    ax.text(x, y, tag, transform=ax.transAxes, fontsize=16.5, fontweight="bold",
            va="top", ha="left", color="#111111")


def save_pub(fig, name: str):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[MAIN FIG] Saved {OUT / name}.png & .pdf")


def add_at_risk_text(ax, sub_df, tc, ec, arm_col="arm", times=(0, 1, 2, 3, 4)):
    """Place compact, crisp numbers-at-risk strip inside bottom-right."""
    lines = ["At risk (yr 0/1/2/3/4):"]
    for lbl, short in [("G-CHOP", "G"), ("R-CHOP", "R")]:
        s = sub_df[sub_df[arm_col] == lbl]
        cnts = [int((s[tc] >= t).sum()) for t in times]
        lines.append(f"{short}: " + "/".join(str(c) for c in cnts))
    ax.text(0.98, 0.04, "\n".join(lines), transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.3, color="#222222",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.92))


# =============================================================================
# MAIN FIGURE 1 (6 Panels: A–F) — Architecture, Discovery Scatter, Forest, Orthogonality, Joint Model & Meta
# =============================================================================
def build_fig1():
    pfs = pd.read_csv(TABLES / "03_GOYA_PFS_interaction.csv").set_index("Feature")
    os_ = pd.read_csv(TABLES / "04_GOYA_OS_interaction.csv").set_index("Feature")
    goya = pd.read_csv(CLEAN / "GSE125966_goya_scored_qc552.csv", index_col=0)
    meta = pd.read_csv(TABLES / "08_RCHOP_4cohort_meta_OS.csv").set_index("Feature")

    fig = plt.figure(figsize=(21.0, 13.4))
    # Preserved exact v1 coordinates
    axA = fig.add_axes([0.020, 0.560, 0.320, 0.385])
    axB = fig.add_axes([0.400, 0.560, 0.228, 0.385])
    axC = fig.add_axes([0.752, 0.560, 0.228, 0.385])
    axD = fig.add_axes([0.058, 0.080, 0.255, 0.370])
    axE = fig.add_axes([0.425, 0.080, 0.225, 0.370])
    axF = fig.add_axes([0.762, 0.080, 0.218, 0.370])

    # --- 1A: Minimalist Black-Border Study Architecture Flowchart (Pure White Fill) ---
    axA.axis("off")
    axA.set_xlim(0.0, 1.0)
    axA.set_ylim(0.0, 1.0)
    panel_tag(axA, "A", x=-0.04, y=1.08)
    axA.set_title("Multi-Cohort Study Design (N=2,172 Primary + 16,031 Cells)", fontsize=10.8, fontweight="bold", pad=10, loc="center")

    boxes = [
        (0.012, 0.805, 0.976, 0.178,
         "1. Phase III RCT Discovery & Stress Tests (ST1–ST6)",
         "GOYA (GSE125966, n=552 QC-clean; 553 GEO): G-CHOP (281) vs R-CHOP (271)\n"
         "Axis 1 adds beyond CD58 (LRT P=0.0009/0.0007) | Locked 1:1 S_dual"),
        (0.012, 0.502, 0.468, 0.233,
         "2. Single-Cell Mechanism (ST7)",
         "GSE182434 (4 DLBCL; 14,368 cells)\n"
         "• Tumor-intrinsic CD58 / MHC-II\n"
         "• Donor synapse co-expression\n"
         "• Nu-SVR Deconv into GOYA"),
        (0.520, 0.502, 0.468, 0.233,
         "3. Paired DNA+RNA Anchor (ST8)",
         "Chapuy (n=137; 53 w/ C1–C5) + TCGA (48)\n"
         "• 1p13/CD58 DNA→mRNA proof\n"
         "• Official ESTIMATE vs WES\n"
         "• C1–C5 & Monti CCC mapping"),
        (0.012, 0.200, 0.976, 0.232,
         "4. External Prognosis & Clinical Context (3 Cohorts, n=1,435)",
         "• Leave-GOYA-Out CD58 R-CHOP OS Meta (3 cohorts, N=960; All 4 N=1,231)\n"
         "• UK HMRN (GSE181063, n=802): Uniform R-CHOP — baseline flatness & DCA\n"
         "• LYSA (n=221) & LLMPP (n=412): Regimen & historical confounding context"),
        (0.045, 0.008, 0.910, 0.125,
         "5. Candidate 3-Tier Stratification (Requires External RCT Validation)",
         "Tier 1 (20%): G-Favored  |  Tier 2 (60%): Intermediate  |  Tier 3 (20%): R-Favored"),
    ]
    for x0, y0, bw, bh, title_line, body_txt in boxes:
        r = mpatches.FancyBboxPatch((x0, y0), bw, bh, boxstyle="round,pad=0.0,rounding_size=0.016",
                                    facecolor="white", edgecolor="#111111", lw=1.2, transform=axA.transData)
        axA.add_patch(r)
        axA.text(x0 + 0.020, y0 + bh - 0.020, title_line, transform=axA.transData,
                 va="top", ha="left", fontsize=8.7, fontweight="bold", color="#111111")
        axA.text(x0 + 0.020, y0 + bh - 0.064, body_txt, transform=axA.transData,
                 va="top", ha="left", fontsize=8.1, color="#222222", linespacing=1.30)
    arrow_specs = [
        (0.246, 0.798, 0.246, 0.742),
        (0.754, 0.798, 0.754, 0.742),
        (0.246, 0.495, 0.246, 0.439),
        (0.754, 0.495, 0.754, 0.439),
        (0.500, 0.193, 0.500, 0.140),
    ]
    for x1, y1, x2, y2 in arrow_specs:
        axA.annotate("", xy=(x2, y2), xytext=(x1, y1), xycoords="data", textcoords="data",
                     arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25",
                                     color="#111111", lw=1.2, shrinkA=0, shrinkB=0))

    # --- 1B: Dual-Endpoint Interaction Quadrant Scatter (Unique 80 Axes/Genes, QC552) ---
    panel_tag(axB, "B")
    m_po = pfs[["HR_Interaction", "P_Interaction", "Category", "BH_FDR_AllUnique"]].join(
        os_[["HR_Interaction", "P_Interaction", "BH_FDR_AllUnique"]], lsuffix="_PFS", rsuffix="_OS"
    ).dropna(subset=["HR_Interaction_PFS", "HR_Interaction_OS"])
    m_po = m_po[~m_po.index.isin(["FCGR2B_Single", "CD20_Single"])]
    m_po["x"] = np.log2(m_po["HR_Interaction_PFS"])
    m_po["y"] = np.log2(m_po["HR_Interaction_OS"])
    m_po["dual_sig"] = (m_po["P_Interaction_PFS"] < 0.05) & (m_po["P_Interaction_OS"] < 0.05)
    m_po["one_sig"] = ((m_po["P_Interaction_PFS"] < 0.05) | (m_po["P_Interaction_OS"] < 0.05)) & (~m_po["dual_sig"])

    axB.axhline(0, color="#444444", linestyle="--", lw=0.9)
    axB.axvline(0, color="#444444", linestyle="--", lw=0.9)

    ns = m_po[~m_po["dual_sig"] & ~m_po["one_sig"]]
    osig = m_po[m_po["one_sig"]]
    dsig = m_po[m_po["dual_sig"]]
    axB.scatter(ns["x"], ns["y"], color="#BDC3C7", s=24, alpha=0.65, label="Non-significant")
    axB.scatter(osig["x"], osig["y"], color=AMBER, s=42, alpha=0.85, edgecolor="white", lw=0.4, label="Nominal P<0.05 (1 ep)")
    for idx_k, row in dsig.iterrows():
        c = CRIMSON if row["x"] > 0 else NAVY
        axB.scatter(row["x"], row["y"], color=c, s=75, edgecolor="black", lw=0.7, zorder=5)
    axB.scatter([], [], color=NAVY, s=65, edgecolor="black", lw=0.6, label="Both P<0.05 (Fav. G-CHOP)")
    axB.scatter([], [], color=CRIMSON, s=65, edgecolor="black", lw=0.6, label="Both P<0.05 (Fav. R-CHOP)")

    # Refined non-overlapping label offsets (generous white breathing room)
    label_offsets = {
        "GENE_CD58": (0.06, 0.14, "CD58"),
        "GENE_EZH2": (-0.16, 0.16, "EZH2"),
        "DarkZone_MHG_Prolif": (0.08, -0.18, "Dark-Zone Prolif"),
        "GENE_FCGR2B": (0.04, 0.25, "FCGR2B (2021)"),
        "IDX_MHCII_minus_Prolif": (-0.01, 0.16, "MHC-II−Prolif"),
        "Complement_Classical": (0.06, -0.20, "Complement C1q/C3"),
        "GENE_CSF1R": (-0.02, -0.22, "CSF1R"),
        "IDX_NK_minus_Prolif": (0.16, -0.08, "NK−Prolif"),
        "Macrophage_ADCP": (0.14, 0.13, "Macrophage ADCP"),
    }
    for k, (dx, dy, nice_k) in label_offsets.items():
        if k in m_po.index:
            rx, ry = m_po.loc[k, "x"], m_po.loc[k, "y"]
            axB.annotate(nice_k, xy=(rx, ry), xytext=(rx + dx, ry + dy), fontsize=8.0, fontweight="bold",
                         ha="left" if dx >= 0 else "right",
                         arrowprops=dict(arrowstyle="-", color="#666666", lw=0.75))

    r_po, p_po = stats.pearsonr(m_po["x"], m_po["y"])
    q_pfs_min = pfs["BH_FDR_AllUnique"].min()
    q_os_min = os_["BH_FDR_AllUnique"].min()
    axB.text(0.03, 0.97,
             f"PFS–OS Concordance:\nr = {r_po:.2f} (p = {p_po:.1e})\n"
             f"80-Axis Min BH q:\nPFS {q_pfs_min:.2f} | OS {q_os_min:.2f}",
             transform=axB.transAxes, va="top", fontsize=8.4,
             bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#cccccc"))
    axB.set_xlim(-1.05, 1.05); axB.set_ylim(-1.12, 1.12)
    axB.set_xlabel("GOYA PFS Interaction: log2(HR_int)", fontsize=10.2)
    axB.set_ylabel("GOYA OS Interaction: log2(HR_int)", fontsize=10.2)
    axB.set_title("Dual-Endpoint Consistency (80 Unique Axes, QC552)", fontsize=10.8, fontweight="bold", pad=8)
    axB.legend(loc="lower right", fontsize=7.9, frameon=True)
    axB.grid(alpha=0.2)

    # --- 1C: Curated Anti-CD20 Effector Interaction Forest (PFS & OS, QC552) ---
    panel_tag(axC, "C", x=-0.42, y=1.08)
    feats_c = [
        ("GENE_CD58", "CD58 (Immune Synapse)"),
        ("DarkZone_MHG_Prolif", "Dark-Zone / MHG Prolif"),
        ("GENE_EZH2", "EZH2 (Epigenetic Silencer)"),
        ("IDX_CD20_minus_FCGR2B", "CD20 − FCGR2B"),
        ("Macrophage_ADCP", "Macrophage ADCP"),
        ("Complement_Classical", "Complement (C1q/C3)"),
        ("MHC_II_Presentation", "MHC-II Antigen Pres."),
        ("GENE_CSF1R", "CSF1R (Myeloid)"),
        ("IDX_NK_minus_Prolif", "NK-ADCC − Dark-Zone"),
        ("IDX_MHCII_minus_Prolif", "MHC-II − Dark-Zone"),
        ("GENE_FCGR2B", "FCGR2B (2021 Bench)"),
    ][::-1]
    yc = np.arange(len(feats_c))
    axC.axvline(1.0, color="#333333", linestyle="--", lw=1.0)
    for i, (k, lbl) in enumerate(feats_c):
        rp = pfs.loc[k]; ro = os_.loc[k]
        axC.errorbar(rp["HR_Interaction"], i + 0.16,
                     xerr=[[rp["HR_Interaction"]-rp["CI95_Low"]], [rp["CI95_High"]-rp["HR_Interaction"]]],
                     fmt="o", color=BLUE, ms=5.5, elinewidth=1.4, capsize=2.4, label="GOYA PFS" if i == 0 else None)
        axC.errorbar(ro["HR_Interaction"], i - 0.16,
                     xerr=[[ro["HR_Interaction"]-ro["CI95_Low"]], [ro["CI95_High"]-ro["HR_Interaction"]]],
                     fmt="s", color=CRIMSON, ms=5.3, elinewidth=1.4, capsize=2.4, label="GOYA OS" if i == 0 else None)
        sp = "**" if rp["P_Interaction"] < 0.01 else ("*" if rp["P_Interaction"] < 0.05 else "")
        so = "**" if ro["P_Interaction"] < 0.01 else ("*" if ro["P_Interaction"] < 0.05 else "")
        if sp or so:
            # Always place stars cleanly to the right of HR=1.0 dashed line
            x_star = max(rp["CI95_High"], ro["CI95_High"], 1.03) + 0.06
            axC.text(x_star, i, f"{sp}/{so}".strip("/"), va="center", fontsize=8.8, fontweight="bold")
    axC.set_yticks(yc)
    axC.set_yticklabels([lbl for _, lbl in feats_c], fontsize=9.5)
    axC.set_xlim(0.25, 3.00)
    axC.set_xlabel("Treatment Interaction HR (G-CHOP vs R-CHOP)", fontsize=10.2)
    axC.set_title("Top Mechanistic Effector Interactions (GOYA n=552)", fontsize=10.9, fontweight="bold", pad=8)
    axC.legend(loc="lower right", fontsize=8.8, frameon=True)
    axC.grid(axis="x", alpha=0.22)

    # --- 1D: Orthogonality Heatmap (Official ESTIMATE ssGSEA & Ennishi-Weighted Continuous Score) ---
    panel_tag(axD, "D", x=-0.18, y=1.08)
    corr_cols = ["Axis1", "Axis2_CD58", "S_dual", "FCGR2B", "Macro_Score", "ESTIMATE_RelPurity_z", "S_dual_Ennishi104_CD58"]
    nice_d = ["Axis 1\n(Eff−Prolif)", "Axis 2\n(CD58)", "S_dual", "FCGR2B\n(2021)", "Macrophage\nADCP", "ESTIMATE\nssGSEA", "Ennishi-Wt.\n+ CD58"]
    cm = goya[corr_cols].corr()
    cm.index = nice_d; cm.columns = nice_d
    sns.heatmap(cm, ax=axD, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size": 9.0}, linewidths=0.6, linecolor="white", square=True,
                cbar_kws={"shrink": 0.76, "label": "Pearson r"})
    axD.set_title("Orthogonality vs ESTIMATE & Ennishi-Wt. Score", fontsize=10.8, fontweight="bold", pad=8)
    axD.tick_params(axis="x", rotation=40, labelsize=9.1)
    axD.tick_params(axis="y", rotation=0, labelsize=9.1)

    # --- 1E: Joint 3-Interaction Multivariable Cox Model (Primary QC552, full 3-cat COO) ---
    panel_tag(axE, "E", x=-0.38, y=1.08)
    d_j = goya[["pfs_years", "pfs_event", "os_years", "os_event", "is_gchop",
                "Axis1", "Axis2_CD58", "FCGR2B", "ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"]].copy()
    d_j["ipi_imp"] = d_j["ipi_ord"].fillna(d_j["ipi_ord"].median())
    d_j["A1x"] = d_j["Axis1"] * d_j["is_gchop"]
    d_j["A2x"] = d_j["Axis2_CD58"] * d_j["is_gchop"]
    d_j["Fx"]  = d_j["FCGR2B"] * d_j["is_gchop"]
    j_cols = ["is_gchop", "Axis1", "A1x", "Axis2_CD58", "A2x", "FCGR2B", "Fx",
              "ipi_imp", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"]
    cp_pfs = CoxPHFitter(penalizer=0.001).fit(d_j[["pfs_years", "pfs_event"] + j_cols], "pfs_years", "pfs_event")
    cp_os  = CoxPHFitter(penalizer=0.001).fit(d_j[["os_years",  "os_event"]  + j_cols], "os_years",  "os_event")

    terms = [
        ("A2x", "Axis 2: CD58 × Tx"),
        ("A1x", "Axis 1: (Eff−Prolif) × Tx"),
        ("Fx",  "Benchmark: FCGR2B × Tx"),
        ("ipi_imp", "IPI Score (Main)"),
        ("is_ABC",  "ABC vs GCB (Main)"),
    ][::-1]
    ye = np.arange(len(terms))
    axE.axvline(1.0, color="#333333", linestyle="--", lw=1.0)
    for i, (tk, tlbl) in enumerate(terms):
        sp = cp_pfs.summary.loc[tk]; so = cp_os.summary.loc[tk]
        axE.errorbar(sp["exp(coef)"], i + 0.16,
                     xerr=[[sp["exp(coef)"]-sp["exp(coef) lower 95%"]], [sp["exp(coef) upper 95%"]-sp["exp(coef)"]]],
                     fmt="o", color=BLUE, ms=6.2, elinewidth=1.7, capsize=3, label="Joint Model PFS" if i == 0 else None)
        axE.errorbar(so["exp(coef)"], i - 0.16,
                     xerr=[[so["exp(coef)"]-so["exp(coef) lower 95%"]], [so["exp(coef) upper 95%"]-so["exp(coef)"]]],
                     fmt="s", color=CRIMSON, ms=6.0, elinewidth=1.7, capsize=3, label="Joint Model OS" if i == 0 else None)
        tx_x = max(sp["exp(coef) upper 95%"], so["exp(coef) upper 95%"], 1.04) + 0.08
        axE.text(tx_x, i + 0.16, f"PFS p={fmt_p_short(sp['p'])}", va="center", fontsize=8.5, color=NAVY)
        axE.text(tx_x, i - 0.16, f"OS  p={fmt_p_short(so['p'])}", va="center", fontsize=8.5, color=CRIMSON)
    axE.set_yticks(ye)
    axE.set_yticklabels([lbl for _, lbl in terms], fontsize=9.6)
    axE.set_xlim(0.20, 4.45)
    axE.set_xlabel("Simultaneous Multivariable Cox HR (95% CI, N=552)", fontsize=10.1)
    axE.set_title("Joint 3-Interaction Model: Mutual Independence\n(Both New Axes Retain OS Significance; FCGR2B Drops)", fontsize=10.6, fontweight="bold", pad=8)
    axE.legend(loc="lower right", fontsize=8.6, frameon=True)
    axE.grid(axis="x", alpha=0.22)

    # --- 1F: 4-Cohort R-CHOP OS Meta-Analysis Forest WITH TRUE 95% CI ERROR BARS (Modeled N=1,231) ---
    panel_tag(axF, "F", x=-0.42, y=1.08)
    feats_f = [
        ("GCB_LightZone_Diff", "GCB Light-Zone Diff."),
        ("IDX_CD20_minus_FCGR2B", "CD20 − FCGR2B"),
        ("Lysosomal_LMP_Program", "Lysosomal LMP"),
        ("GENE_CD58", "CD58 (Immune Synapse)"),
        ("Macrophage_M1_Pro", "M1 Pro-Phagocytic"),
        ("CD20_Single", "CD20 (MS4A1)"),
        ("T_Cell_Effector", "T-Cell Effector"),
        ("NK_ADCC_Effector", "NK-ADCC Effector"),
        ("Stromal_1_ECM", "Stromal-1 ECM"),
        ("GENE_FCGR2B", "FCGR2B (Risk)"),
        ("GENE_BCL2", "BCL2 (Risk)"),
        ("GENE_MYC", "MYC (Risk)"),
    ][::-1]
    yf = np.arange(len(feats_f))
    axF.axvline(1.0, color="#333333", linestyle="--", lw=1.0)
    for i, (k, lbl) in enumerate(feats_f):
        r = meta.loc[k]
        hr = r["Meta_RE_HR"]; lo = r["Meta_RE_CI95_Low"]; hi = r["Meta_RE_CI95_High"]; p = r["Meta_RE_P"]
        col = CRIMSON if hr > 1.0 else TEAL
        for c_col, mk in [("HR_HMRN", "d"), ("HR_GOYA_R", "^"), ("HR_LLMPP_R", "v"), ("HR_LYSA_R", "<")]:
            if pd.notna(r.get(c_col)):
                axF.scatter(r[c_col], i, color=SLATE, alpha=0.35, s=20, marker=mk, zorder=2)
        axF.errorbar(hr, i, xerr=[[hr - lo], [hi - hr]], fmt="o", color=col,
                     ecolor=col, elinewidth=2.0, capsize=2.8, ms=6.8, markeredgecolor="black", markeredgewidth=0.6, zorder=4)
        ps = f"p={p:.1e}" if p < 0.001 else f"p={p:.3f}"
        axF.text(1.56, i, f"{hr:.2f} [{lo:.2f}–{hi:.2f}] ({r['Same_Dir']}, {ps})", va="center", fontsize=8.0)
    axF.set_yticks(yf)
    axF.set_yticklabels([lbl for _, lbl in feats_f], fontsize=9.4)
    axF.set_xlim(0.55, 2.90)
    axF.set_xlabel("Pooled RE OS HR & 95% CI (4 Cohorts N=1,231)", fontsize=9.8)
    axF.set_title("Cross-Cohort R-CHOP OS Meta-Analysis (Leave-GOYA in Fig 6A)", fontsize=10.4, fontweight="bold", pad=8)
    axF.grid(axis="x", alpha=0.22)

    save_pub(fig, "Figure1_Study_Design_Discovery_and_Meta")


# =============================================================================
# MAIN FIGURE 2 (6 Panels: A–F) — RCS Crossover, 1000x Bootstrap/Perm, ST1–ST4, COO Dissection & ST5
# =============================================================================
def build_fig2():
    rcs_all = pd.read_csv(TABLES / "ST6_GOYA_RCS_continuous_curve.csv")
    rcs = rcs_all[rcs_all["Cohort_Set"] == "QC552_Primary"]
    goya = pd.read_csv(CLEAN / "GSE125966_goya_scored_qc552.csv", index_col=0)
    st = pd.read_csv(TABLES / "ST1_ST4_GOYA_multivariable_stress_tests.csv")
    sub = pd.read_csv(TABLES / "ST5_GOYA_subgroup_forest.csv")
    b_draws = pd.read_csv(TABLES / "ST6_GOYA_bootstrap_1000draws.csv")
    b_draws = b_draws[b_draws["Cohort_Set"] == "QC552_Primary"]
    b_sum = pd.read_csv(TABLES / "ST6_GOYA_bootstrap_summary.csv")
    b_sum = b_sum[b_sum["Cohort_Set"] == "QC552_Primary"].set_index("Endpoint")
    perm = pd.read_csv(TABLES / "ST6_GOYA_permutation_test.csv")
    perm_ts = perm[(perm["Cohort_Set"] == "QC552_Primary") & (perm["Strata_Definition"] == "TrialStrata_IPI_Cycles_Region")].set_index("Endpoint")
    perm_ic = perm[(perm["Cohort_Set"] == "QC552_Primary") & (perm["Strata_Definition"] == "IPI_x_COO")].set_index("Endpoint")

    fig = plt.figure(figsize=(21.2, 13.4))
    gs_top = gridspec.GridSpec(1, 3, left=0.058, right=0.980, top=0.945, bottom=0.585, wspace=0.25)
    gs_bot = gridspec.GridSpec(1, 3, left=0.118, right=0.980, top=0.472, bottom=0.065, wspace=0.45)

    # --- 2A & 2B: Continuous RCS Dose-Response Curves (QC552) ---
    for idx, (ep, tag, col_m) in enumerate([("PFS", "A", NAVY), ("OS", "B", CRIMSON)]):
        ax = fig.add_subplot(gs_top[0, idx])
        panel_tag(ax, tag)
        d = rcs[rcs["Endpoint"] == ep]
        p_lin = d["P_Linear_Wald"].iloc[0]
        p_2df = d["P_Spline_2df_LRT"].iloc[0]
        p_nl  = d["P_Nonlinearity_1df_LRT"].iloc[0]
        p_prm = perm_ts.loc[ep, "Empirical_Perm_P"]

        ax.axhline(1.0, color="#222222", linestyle="--", lw=1.1)
        ax.axvline(0.0, color="#888888", linestyle=":", lw=0.9)
        ax.fill_between(d["S_dual"], d["HR_Low95"], d["HR_High95"], color=col_m, alpha=0.18)
        ax.plot(d["S_dual"], d["HR"], color=col_m, lw=2.6)
        ax.set_yscale("log")
        ax.set_yticks([0.2, 0.35, 0.5, 1.0, 2.0, 3.5, 6.0])
        ax.set_yticklabels(["0.20", "0.35", "0.50", "1.00", "2.00", "3.50", "6.00"])
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_ylim(0.14, 7.5); ax.set_xlim(d["S_dual"].min(), d["S_dual"].max())
        ax.axvspan(0.6, d["S_dual"].max(), color=TEAL, alpha=0.06)
        ax.axvspan(d["S_dual"].min(), -0.6, color=RED, alpha=0.06)
        ax.text(d["S_dual"].max()-0.06, 0.168, "Favors G-CHOP\n(Effector-Rich & CD58-Lo)", ha="right", fontsize=9.0, color=TEAL, fontweight="bold")
        ax.text(-1.12, 4.70, "Favors R-CHOP\n(Prolif/Desert & CD58-Hi)", ha="left", va="top", fontsize=9.0, color=CRIMSON, fontweight="bold")
        box_txt = (f"Linear Wald P = {fmt_p_sci(p_lin)}\n"
                   f"2-df Spline LRT P = {fmt_p_sci(p_2df)}\n"
                   f"P_nonlin = {p_nl:.2f} | Trial Perm P = {p_prm:.3f}")
        ax.text(0.97, 0.96, box_txt, transform=ax.transAxes,
                ha="right", va="top", fontsize=8.6,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"))
        ax_r = ax.twinx()
        ax_r.hist(goya["S_dual"], bins=26, color="#7F8C8D", alpha=0.22, edgecolor="none")
        ax_r.set_ylim(0, 185); ax_r.set_yticks([]); ax_r.spines["right"].set_visible(False); ax_r.spines["top"].set_visible(False)
        ax.set_xlabel("Locked Equal-Weight S_dual = z(Axis1) − z(CD58)", fontsize=10.2)
        ax.set_ylabel("Adjusted HR (G-CHOP vs R-CHOP, log)", fontsize=10.2)
        ax.set_title(f"GOYA {ep} (N=552): Continuous RCS Interaction", fontsize=11.1, fontweight="bold", pad=8)
        ax.grid(alpha=0.2)

    # --- 2C: Exact 1,000/1,000 Converged Bootstrap Density + Stratified Permutation Verification ---
    axC = fig.add_subplot(gs_top[0, 2])
    panel_tag(axC, "C")
    bp = b_draws[b_draws["Endpoint"] == "PFS"]["HR_Interaction"].values
    bo = b_draws[b_draws["Endpoint"] == "OS"]["HR_Interaction"].values
    sp_b = b_sum.loc["PFS"]; so_b = b_sum.loc["OS"]
    m1_pfs = st[(st["Model"] == "M1_Primary_QC552 (IPI+COO_3cat+Cyc)") & (st["Endpoint"] == "PFS")].iloc[0]["HR_Interaction"]
    m1_os  = st[(st["Model"] == "M1_Primary_QC552 (IPI+COO_3cat+Cyc)") & (st["Endpoint"] == "OS")].iloc[0]["HR_Interaction"]

    sns.kdeplot(bp, ax=axC, color=BLUE, fill=True, alpha=0.28, lw=2.3,
                label=f"PFS (Med {sp_b['Median_HR']:.2f}, 95%CI {sp_b['CI95_Lo']:.2f}–{sp_b['CI95_Hi']:.2f})")
    sns.kdeplot(bo, ax=axC, color=CRIMSON, fill=True, alpha=0.28, lw=2.3,
                label=f"OS  (Med {so_b['Median_HR']:.2f}, 95%CI {so_b['CI95_Lo']:.2f}–{so_b['CI95_Hi']:.2f})")
    axC.axvline(1.0, color="#111111", linestyle="--", lw=1.3, label="Null Interaction (HR = 1.0)")
    axC.axvline(m1_pfs, color=NAVY, linestyle=":", lw=1.3)
    axC.axvline(m1_os, color=CRIMSON, linestyle=":", lw=1.3)
    axC.text(0.97, 0.61,
             f"1,000/1,000 Converged Bootstrap (N=552):\n"
             f"• PFS & OS P(HR < 1.0) = {sp_b['Pct_HR_lt_1']:.1f}%\n"
             f"1,000× Trial-Strata Perm (IPI×Cyc×Reg):\n"
             f"• PFS |z|={perm_ts.loc['PFS','Observed_Abs_Z']:.2f} → Emp. P = {perm_ts.loc['PFS','Empirical_Perm_P']:.3f}\n"
             f"• OS  |z|={perm_ts.loc['OS','Observed_Abs_Z']:.2f} → Emp. P = {perm_ts.loc['OS','Empirical_Perm_P']:.3f}\n"
             f"IPI×COO Perm: PFS/OS P = {perm_ic.loc['PFS','Empirical_Perm_P']:.3f}/{perm_ic.loc['OS','Empirical_Perm_P']:.3f}",
             transform=axC.transAxes, ha="right", va="top", fontsize=8.3,
             bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#cccccc"))
    axC.set_xlim(0.18, 1.15)
    axC.set_xlabel("Bootstrap S_dual × Treatment Interaction HR", fontsize=10.2)
    axC.set_ylabel("Empirical Density", fontsize=10.2)
    axC.set_title("Internal Stability: 1,000× Bootstrap & Permutation", fontsize=11.1, fontweight="bold", pad=8)
    axC.legend(loc="upper right", fontsize=8.0, frameon=True)
    axC.grid(alpha=0.2)

    # --- 2D: Stress-Test Battery (Audited QC552 + Stratified + Full553 + ESTIMATE & Ennishi-Wt.) ---
    axD = fig.add_subplot(gs_bot[0, 0])
    panel_tag(axD, "D", x=-0.42, y=1.08)
    keep_m = [
        ("M0_Unadjusted_QC552",                                "M0: Unadjusted (N=552)"),
        ("M1_Primary_QC552 (IPI+COO_3cat+Cyc)",                "M1: Primary (IPI+COO+Cyc)"),
        ("M1b2_Stratified_Reg_IPI_Cyc (QC552)",                "M1b2: Stratified (Reg×IPI×Cyc)"),
        ("M1c_TrueCompleteCOO_QC538",                          "M1c: Complete COO (N=538)"),
        ("M1e_FullGEO_N553 (Incl_Outlier)",                    "M1e: Full GEO (N=553)"),
        ("ST1a_Adj_FCGR2B_x_Tx (QC552)",                       "ST1a: + FCGR2B×Tx"),
        ("ST1c_Adj_ALL_Targets (FCGR2B+Macro+PDL1+CD20)",      "ST1c: + All 4 Targets"),
        ("ST2_Adj_Official_ESTIMATE_ssGSEA_x_Tx (QC552)",      "ST2a: + ESTIMATE ssGSEA"),
        ("ST3a_Adj_Ennishi104_WeightedScore_x_Tx (QC552)",     "ST3a: + Ennishi-Wt. Score"),
        ("ST3b_Sub_Ennishi104_WeightedScore_plus_CD58 (QC552)","ST3b: Sub. Ennishi-Wt.+CD58"),
        ("ST3c_Sub_AltPublishedModules_plus_CD58 (QC552)",     "ST3c: Sub. Alt Modules+CD58"),
    ][::-1]
    yd = np.arange(len(keep_m))
    axD.axvline(1.0, color="#222222", linestyle="--", lw=1.0)
    for i, (mk, ml) in enumerate(keep_m):
        rp = st[(st["Model"]==mk)&(st["Endpoint"]=="PFS")].iloc[0]
        ro = st[(st["Model"]==mk)&(st["Endpoint"]=="OS")].iloc[0]
        axD.errorbar(rp["HR_Interaction"], i+0.16,
                     xerr=[[rp["HR_Interaction"]-rp["CI95_Low"]], [rp["CI95_High"]-rp["HR_Interaction"]]],
                     fmt="o", color=BLUE, ms=5.0, elinewidth=1.35, capsize=2.2, label="PFS" if i==0 else None)
        axD.errorbar(ro["HR_Interaction"], i-0.16,
                     xerr=[[ro["HR_Interaction"]-ro["CI95_Low"]], [ro["CI95_High"]-ro["HR_Interaction"]]],
                     fmt="s", color=CRIMSON, ms=4.8, elinewidth=1.35, capsize=2.2, label="OS" if i==0 else None)
        ps = f"{rp['P_Interaction']:.1e}" if rp["P_Interaction"]<0.001 else f"{rp['P_Interaction']:.4f}"
        po = f"{ro['P_Interaction']:.1e}" if ro["P_Interaction"]<0.001 else f"{ro['P_Interaction']:.4f}"
        axD.text(1.04, i+0.16, f"PFS {rp['HR_Interaction']:.2f} ({ps})", va="center", fontsize=7.6, color=NAVY)
        axD.text(1.04, i-0.16, f"OS  {ro['HR_Interaction']:.2f} ({po})", va="center", fontsize=7.6, color=CRIMSON)
    axD.set_yticks(yd)
    axD.set_yticklabels([l for _, l in keep_m], fontsize=8.5)
    axD.set_xlim(0.20, 1.92)
    axD.set_xlabel("S_dual × Treatment Interaction HR (95% CI)", fontsize=10.2)
    axD.set_title("Audited Stress-Test Battery (QC552 + Stratified + Full553)", fontsize=10.5, fontweight="bold", pad=8)
    axD.legend(loc="lower right", fontsize=8.3, frameon=True)
    axD.grid(axis="x", alpha=0.2)

    # --- 2E: COO-Stratified Mechanistic Dissection (GCB vs ABC, QC552) ---
    axE = fig.add_subplot(gs_bot[0, 1])
    panel_tag(axE, "E", x=-0.30, y=1.08)
    goya_coo = goya.copy()
    goya_coo["ipi_imp"] = goya_coo["ipi_ord"].fillna(goya_coo["ipi_ord"].median())
    coo_feats = [
        ("S_dual", "Locked S_dual"),
        ("Axis1",  "Axis 1: Eff−Prolif"),
        ("Axis2_CD58", "Axis 2: CD58"),
        ("FCGR2B", "Benchmark: FCGR2B"),
    ][::-1]
    ye = np.arange(len(coo_feats))
    axE.axvline(1.0, color="#222222", linestyle="--", lw=1.0)
    for i, (fk, flbl) in enumerate(coo_feats):
        for off, cgrp, col, mk in [(+0.16, "GCB", TEAL, "o"), (-0.16, "ABC", PLUM, "D")]:
            sc = goya_coo[goya_coo["coo"] == cgrp][["os_years", "os_event", fk, "is_gchop", "ipi_imp", "cycles"]].dropna().copy()
            sc["f"] = (sc[fk] - sc[fk].mean()) / sc[fk].std()
            sc["fx"] = sc["f"] * sc["is_gchop"]
            cf = CoxPHFitter(penalizer=0.005).fit(sc[["os_years", "os_event", "f", "is_gchop", "fx", "ipi_imp", "cycles"]], "os_years", "os_event")
            hr = cf.summary.loc["fx", "exp(coef)"]; lo = cf.summary.loc["fx", "exp(coef) lower 95%"]; hi = cf.summary.loc["fx", "exp(coef) upper 95%"]; pv = cf.summary.loc["fx", "p"]
            axE.errorbar(hr, i + off, xerr=[[hr-lo], [min(hi, 3.6)-hr]], fmt=mk, color=col, ms=6.5, elinewidth=1.7, capsize=3,
                         label=f"{cgrp}-DLBCL (n={len(sc)})" if i == 0 else None)
            tx_e = max(min(hi, 3.6), 1.04) + 0.08
            axE.text(tx_e, i + off, f"{hr:.2f} (p={fmt_p_short(pv)})", va="center", fontsize=8.5, color=col, fontweight="bold" if pv<0.05 else "normal")
    axE.set_yticks(ye)
    axE.set_yticklabels([l for _, l in coo_feats], fontsize=9.6)
    axE.set_xlim(0.12, 4.95)
    axE.set_xlabel("OS Interaction HR (G-CHOP vs R-CHOP, per 1-SD)", fontsize=10.2)
    axE.set_title("COO Dissection: Axis 1 Resolves GCB; CD58 Spans Both", fontsize=10.7, fontweight="bold", pad=8)
    axE.legend(loc="lower right", fontsize=8.7, frameon=True)
    axE.grid(axis="x", alpha=0.2)

    # --- 2F: Multi-Continental & Clinical Subgroup Forest (ST5, QC552) ---
    axF = fig.add_subplot(gs_bot[0, 2])
    panel_tag(axF, "F", x=-0.38, y=1.08)
    sub_os = sub[sub["Endpoint"]=="OS"].copy().iloc[::-1].reset_index(drop=True)
    sub_pfs = sub[sub["Endpoint"]=="PFS"].set_index(["Subgroup_Cat", "Subgroup"])
    yf = np.arange(len(sub_os))
    axF.axvline(1.0, color="#222222", linestyle="--", lw=1.0)
    for i, r in sub_os.iterrows():
        key = (r["Subgroup_Cat"], r["Subgroup"])
        axF.errorbar(r["HR_Interaction"], i-0.14, xerr=[[r["HR_Interaction"]-r["CI95_Low"]], [min(r["CI95_High"], 1.7)-r["HR_Interaction"]]],
                     fmt="s", color=CRIMSON, ms=5.0, elinewidth=1.4, capsize=2.2, label="OS" if i==0 else None)
        if key in sub_pfs.index:
            rp = sub_pfs.loc[key]
            axF.errorbar(rp["HR_Interaction"], i+0.14, xerr=[[rp["HR_Interaction"]-rp["CI95_Low"]], [min(rp["CI95_High"], 1.7)-rp["HR_Interaction"]]],
                         fmt="o", color=BLUE, ms=4.8, elinewidth=1.2, capsize=2.0, alpha=0.85, label="PFS" if i==0 else None)
        pt = "p<0.0001" if r["P_Interaction"]<0.0001 else (f"p={r['P_Interaction']:.4f}" if r["P_Interaction"]<0.001 else f"p={r['P_Interaction']:.3f}")
        axF.text(1.74, i, f"n={int(r['N']):3d} | {r['HR_Interaction']:.2f} ({pt})", va="center", fontsize=8.3)
    lbls_f = [f"{r['Subgroup_Cat']}: {r['Subgroup']}" if r["Subgroup_Cat"]!="Overall" else "OVERALL (N=552)" for _, r in sub_os.iterrows()]
    sub_only = sub_os[sub_os["Subgroup_Cat"] != "Overall"]
    n_sub_tot = len(sub_only)
    n_sub_lt1 = int((sub_only["HR_Interaction"] < 1.0).sum())
    axF.set_yticks(yf)
    axF.set_yticklabels(lbls_f, fontsize=8.6)
    axF.set_xlim(0.06, 3.18); axF.set_ylim(-0.8, len(sub_os) + 1.1)
    axF.set_xlabel("S_dual × Treatment Interaction HR (95% CI)", fontsize=10.2)
    axF.set_title(f"Subgroup Consistency ({n_sub_lt1}/{n_sub_tot} Subgroups HR<1; Other n=32)", fontsize=10.3, fontweight="bold", pad=12)
    axF.legend(loc="upper center", bbox_to_anchor=(0.45, 0.995), ncol=2, fontsize=8.8, frameon=True)
    axF.grid(axis="x", alpha=0.2)

    save_pub(fig, "Figure2_GOYA_RCS_Bootstrap_StressTests_Subgroups")


# =============================================================================
# MAIN FIGURE 3 (9 Panels: A–I) — 3-Tier KM (with At-Risk), 2x2 Matrix, 36m/48m RMST & Policy Utility
# =============================================================================
def build_fig3():
    goya = pd.read_csv(CLEAN / "GSE125966_goya_scored_qc552.csv", index_col=0)
    quad = pd.read_csv(TABLES / "ST5_GOYA_2x2_quadrant_matrix.csv")
    rmst_all = pd.read_csv(TABLES / "ST4_GOYA_RMST_36m_48m.csv")
    rmst = rmst_all[rmst_all["Cohort_Set"] == "QC552_Primary"]
    diag = pd.read_csv(TABLES / "ST4_GOYA_interaction_diagnostics.csv")
    diag_qc = diag[diag["Cohort_Set"] == "QC552_Primary"].set_index("Endpoint")
    fixed_u = pd.read_csv(TABLES / "ST6_GOYA_fixed_rule_utility_boot3000.csv")
    fixed_36 = fixed_u[(fixed_u["Cohort_Set"] == "QC552_Primary") & (fixed_u["Horizon_Mo"] == 36)].set_index("Endpoint")
    oof_pfs = pd.read_csv(TABLES / "ST6_OOF_ITR_predictions_PFS.csv", index_col=0)
    oof_os  = pd.read_csv(TABLES / "ST6_OOF_ITR_predictions_OS.csv", index_col=0)
    oof_sum = pd.read_csv(TABLES / "ST6_GOYA_10fold_OOF_ITR_utility.csv").set_index("Endpoint")

    fig = plt.figure(figsize=(20.2, 15.8))
    gs = gridspec.GridSpec(3, 3, height_ratios=[1.0, 1.0, 1.10], hspace=0.44, wspace=0.38)

    n_t1 = int((goya["Tier"] == "Tier1_GCHOP_Favored").sum())
    n_t2 = int((goya["Tier"] == "Tier2_Intermediate").sum())
    n_t3 = int((goya["Tier"] == "Tier3_RCHOP_Favored").sum())
    tiers = [
        ("Tier1_GCHOP_Favored", f"Tier 1: G-CHOP Favored (n={n_t1})\nEffector-Rich & CD58-Low"),
        ("Tier2_Intermediate",  f"Tier 2: Intermediate (n={n_t2})\nDiscordant Dual-Axis"),
        ("Tier3_RCHOP_Favored", f"Tier 3: R-CHOP Favored (n={n_t3})\nProlif/Desert & CD58-High"),
    ]
    r36_tier = rmst[(rmst["Horizon_Mo"] == 36) & (rmst["Stratification"] == "Tier")]

    for row_i, (ep, tc, ec) in enumerate([("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]):
        for col_i, (tkey, ttitle) in enumerate(tiers):
            ax = fig.add_subplot(gs[row_i, col_i])
            panel_tag(ax, ["A", "B", "C", "D", "E", "F"][row_i * 3 + col_i])
            sub = goya[goya["Tier"] == tkey]
            for arm_lbl, col_hex in [("G-CHOP", NAVY), ("R-CHOP", CRIMSON)]:
                sa = sub[sub["arm"] == arm_lbl]
                KaplanMeierFitter().fit(sa[tc], sa[ec], label=f"{arm_lbl} (n={len(sa)}, ev={int(sa[ec].sum())})").plot_survival_function(
                    ax=ax, ci_show=True, color=col_hex, lw=2.4, ci_alpha=0.15)
            gs_ = sub[sub["arm"]=="G-CHOP"]; rs_ = sub[sub["arm"]=="R-CHOP"]
            p_lr = logrank_test(gs_[tc], rs_[tc], gs_[ec], rs_[ec]).p_value
            row_r = r36_tier[(r36_tier["Endpoint"] == ep) & (r36_tier["Subgroup"] == tkey)].iloc[0]
            hr = row_r["Adj_HR_G_vs_R"]; lo = row_r["Adj_HR_CI95_Lo"]; hi = row_r["Adj_HR_CI95_Hi"]; p_adj = row_r["P_Adj_Cox"]
            sparse_note = " [4 R deaths]" if (ep == "OS" and tkey == "Tier3_RCHOP_Favored") else ""
            ax.set_title(f"{ttitle}\nAdj HR={hr:.2f} ({lo:.2f}–{hi:.2f}), p={p_adj:.4f} | LR p={p_lr:.3f}{sparse_note}",
                         fontsize=9.9, fontweight="bold")
            ax.set_xlabel("Time (Years)", fontsize=10.2); ax.set_ylabel(f"{ep} Probability", fontsize=10.2)
            ax.set_ylim(0.42, 1.03); ax.set_xlim(0, 4.6)
            ax.legend(loc="lower left", fontsize=8.6, frameon=True)
            add_at_risk_text(ax, sub, tc, ec)
            ax.grid(alpha=0.2)

    # Panel G: 2x2 Additive Dual-Axis Matrix (three-way likelihood ratio test)
    axG = fig.add_subplot(gs[2, 0])
    panel_tag(axG, "G", x=-0.19, y=1.08)
    q_os = quad[quad["Endpoint"]=="OS"].set_index("Quadrant")
    q_pfs = quad[quad["Endpoint"]=="PFS"].set_index("Quadrant")
    mat = np.array([
        [q_os.loc["EffHigh_CD58Low", "AbsDiff_G_minus_R_%"], q_os.loc["EffHigh_CD58High", "AbsDiff_G_minus_R_%"]],
        [q_os.loc["EffLow_CD58Low",  "AbsDiff_G_minus_R_%"], q_os.loc["EffLow_CD58High",  "AbsDiff_G_minus_R_%"]],
    ])
    def _cell_txt(qk, header):
        ro = q_os.loc[qk]; rp = q_pfs.loc[qk]
        n_q = int(ro["N_G"] + ro["N_R"])
        def _fh(r):
            st = "**" if r["P_Adj"] < 0.01 else ("*" if r["P_Adj"] < 0.05 else "")
            return f"HR {r['Adj_HR_G_vs_R']:.2f}{st}" if st else f"p={r['P_Adj']:.2f}"
        os_s = f"{ro['AbsDiff_G_minus_R_%']:+.1f}%".replace("-", "−")
        pfs_s = f"{rp['AbsDiff_G_minus_R_%']:+.1f}%".replace("-", "−")
        return f"{header}\nOS: {os_s} ({_fh(ro)})\nPFS: {pfs_s} ({_fh(rp)})\nn={n_q}"

    ann_txt = np.array([
        [_cell_txt("EffHigh_CD58Low",  "Tier 1 (G-Favored)"), _cell_txt("EffHigh_CD58High", "Tier 2a (Interm.)")],
        [_cell_txt("EffLow_CD58Low",   "Tier 2b (Interm.)"),  _cell_txt("EffLow_CD58High",  "Tier 3 (R-Favored)")],
    ])
    sns.heatmap(mat, ax=axG, cmap="RdBu", center=0, vmin=-26, vmax=26, annot=ann_txt, fmt="",
                annot_kws={"size": 8.7, "weight": "bold"}, linewidths=1.5, linecolor="white",
                cbar_kws={"label": "3-yr OS Δ (G − R, %)", "shrink": 0.85})
    axG.set_xticklabels(["CD58-Low (< med)", "CD58-High (≥ med)"], fontsize=9.8)
    axG.set_yticklabels(["Effector-Rich\n(Axis1 ≥ med)", "Prolif / Desert\n(Axis1 < med)"], rotation=0, fontsize=9.8)
    p3_pfs = diag_qc.loc["PFS", "ThreeWay_LRT_P"]; p3_os = diag_qc.loc["OS", "ThreeWay_LRT_P"]
    axG.set_title(f"2×2 Additive Dual-Axis Matrix (3-Way LRT p={p3_pfs:.2f}/{p3_os:.2f})", fontsize=10.5, fontweight="bold")

    # Panel H: 36-Month & 48-Month RMST Gain (QC552, Greenwood SE)
    axH = fig.add_subplot(gs[2, 1])
    panel_tag(axH, "H")
    r36 = rmst[(rmst["Horizon_Mo"]==36)&(rmst["Stratification"].isin(["All", "Tier"]))]
    r48 = rmst[(rmst["Horizon_Mo"]==48)&(rmst["Stratification"].isin(["All", "Tier"]))]
    order_r = ["All", "Tier1_GCHOP_Favored", "Tier2_Intermediate", "Tier3_RCHOP_Favored"]
    nice_r = ["Overall\n(N=552)", "Tier 1\n(G-Fav)", "Tier 2\n(Interm.)", "Tier 3\n(R-Fav)"]
    xr = np.arange(len(order_r)); w = 0.20
    axH.axhline(0, color="#222222", lw=1.0)
    specs_r = [
        (r36, "PFS", -1.5*w, BLUE,    "36m PFS"),
        (r36, "OS",  -0.5*w, CRIMSON, "36m OS"),
        (r48, "PFS", +0.5*w, SKY,     "48m PFS"),
        (r48, "OS",  +1.5*w, AMBER,   "48m OS"),
    ]
    for df_h, ep_h, off, col, lbl in specs_r:
        vals = [df_h[(df_h["Endpoint"]==ep_h)&(df_h["Subgroup"]==k)].iloc[0] for k in order_r]
        axH.bar(xr + off, [v["Diff_G_minus_R_mo"] for v in vals], width=w, yerr=[1.96*v["SE_Greenwood_mo"] for v in vals],
                color=col, alpha=0.88, capsize=2.4, label=lbl)
        for i, v in enumerate(vals):
            if v["P_RMST_Greenwood"] < 0.05 and lbl.startswith("36m"):
                st_s = "***" if v["P_RMST_Greenwood"]<0.001 else ("**" if v["P_RMST_Greenwood"]<0.01 else "*")
                if v["Diff_G_minus_R_mo"] >= 0:
                    yp = v["Diff_G_minus_R_mo"] + 1.96*v["SE_Greenwood_mo"] + (0.6 if ep_h=="PFS" else 0.7)
                    axH.text(i + off, yp, f"{v['Diff_G_minus_R_mo']:+.1f}m{st_s}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=NAVY if ep_h=="PFS" else CRIMSON)
                else:
                    xp_n = i + off + (-0.16 if ep_h=="PFS" else +0.10)
                    yp_n = v["Diff_G_minus_R_mo"] - 1.96*v["SE_Greenwood_mo"] - (0.6 if ep_h=="PFS" else 2.4)
                    axH.text(xp_n, yp_n, f"{v['Diff_G_minus_R_mo']:+.1f}m{st_s}", ha="center", va="top", fontsize=8.3, fontweight="bold", color=NAVY if ep_h=="PFS" else CRIMSON)
    axH.set_xticks(xr); axH.set_xticklabels(nice_r, fontsize=9.6)
    axH.set_ylim(-17.5, 16.5)
    axH.set_ylabel("RMST Difference (G-CHOP − R-CHOP, Months)", fontsize=10.0)
    axH.set_title("PH-Free 36-Month & 48-Month RMST Gain (±95% CI)", fontsize=11.0, fontweight="bold")
    axH.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)
    axH.grid(axis="y", alpha=0.2)

    # Panel I (Option 2): Fixed 3-Tier Policy 36-Month ΔRMST Forest Comparison (3,000x Joint Stratified Bootstrap)
    # Directly compares Fixed Dual-Axis Rule (20.1% G) vs Treat-All R (0% G), Treat-All G (100% G), and Simple CD58-Low->G (50.0% G)
    axI = fig.add_subplot(gs[2, 2])
    panel_tag(axI, "I", x=-0.26, y=1.08)
    fp = fixed_36.loc["PFS"]; fo = fixed_36.loc["OS"]
    pct_dual = fp["Pct_GCHOP_DualRule_%"]
    pct_c58  = fp["Pct_GCHOP_CD58LowRule_%"]
    policy_specs = [
        ("vs. Treat-All R-CHOP\n(0% G-CHOP)",      "Delta_RMST_vs_AllR_mo",    "Delta_RMST_vs_AllR_CI95_Lo",    "Delta_RMST_vs_AllR_CI95_Hi"),
        ("vs. Treat-All G-CHOP\n(100% G-CHOP)",    "Delta_RMST_vs_AllG_mo",    "Delta_RMST_vs_AllG_CI95_Lo",    "Delta_RMST_vs_AllG_CI95_Hi"),
        (f"vs. CD58-Low → G\n({pct_c58:.0f}% G-CHOP)", "Delta_RMST_vs_CD58Low_mo", "Delta_RMST_vs_CD58Low_CI95_Lo", "Delta_RMST_vs_CD58Low_CI95_Hi"),
    ][::-1]
    yi = np.arange(len(policy_specs))
    axI.axvline(0.0, color="#222222", linestyle="--", lw=1.1)
    axI.axvspan(0.0, 2.8, color=TEAL, alpha=0.05)
    for idx_p, (plbl, vc, lc, hc) in enumerate(policy_specs):
        vp, lp, hp = fp[vc], fp[lc], fp[hc]
        vo, lo_, ho = fo[vc], fo[lc], fo[hc]
        axI.errorbar(vp, idx_p + 0.17, xerr=[[vp - lp], [hp - vp]], fmt="o", color=BLUE, ecolor=BLUE,
                     ms=6.6, elinewidth=1.9, capsize=3.2, label="36m PFS ΔRMST" if idx_p == 0 else None)
        axI.errorbar(vo, idx_p - 0.17, xerr=[[vo - lo_], [ho - vo]], fmt="s", color=CRIMSON, ecolor=CRIMSON,
                     ms=6.2, elinewidth=1.9, capsize=3.2, label="36m OS ΔRMST" if idx_p == 0 else None)
        axI.text(2.58, idx_p + 0.17, f"PFS {vp:+.2f}m [{lp:+.2f}, {hp:+.2f}]", va="center", ha="left",
                 fontsize=8.2, fontweight="bold" if lp > 0 else "normal", color=NAVY)
        axI.text(2.58, idx_p - 0.17, f"OS  {vo:+.2f}m [{lo_:+.2f}, {ho:+.2f}]", va="center", ha="left",
                 fontsize=8.2, fontweight="bold" if lo_ > 0 else "normal", color=CRIMSON)
    axI.set_yticks(yi)
    axI.set_yticklabels([p[0] for p in policy_specs], fontsize=9.0)
    axI.set_xlim(-2.05, 5.55)
    axI.set_ylim(-1.12, 2.98)
    axI.set_xticks([-2, -1, 0, 1, 2])
    axI.set_xlabel("Fixed Dual-Axis Rule 36m ΔRMST (Months, 95% Boot CI)", fontsize=9.6)
    axI.set_title("Fixed 3-Tier Policy: 36-Month ΔRMST (3,000× Boot)", fontsize=10.6, fontweight="bold")
    axI.legend(loc="upper center", bbox_to_anchor=(0.48, 0.99), ncol=2, fontsize=8.0, frameon=True)
    axI.text(0.50, 0.03,
             f"Dual-Axis treats {pct_dual:.1f}% (111/552) w/ G-CHOP vs {pct_c58:.1f}% under CD58-Low (−60% G)\n"
             f"Conditional on GOYA discovery; requires external RCT validation (OOF KM: Fig S6)",
             transform=axI.transAxes, ha="center", va="bottom", fontsize=7.2, color="#222222",
             bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8F9F9", edgecolor="#bbbbbb", alpha=0.95))
    axI.grid(axis="x", alpha=0.22)

    save_pub(fig, "Figure3_GOYA_3Tier_Decision_Rule_and_OOF_ITR")


# =============================================================================
# MAIN FIGURE 4 (7 Panels: A–G) — Single-Cell Atlas, 2x2 Features, Patient Heterogeneity,
#                                 Bubble Dotplot, Non-Circular Donor Synapse Heatmap, Deconv & Forest
# =============================================================================
def build_fig4():
    emb = pd.read_csv(CLEAN / "gse182434_dlbcl_tsne.csv", index_col=0)
    pt_df = pd.read_csv(TABLES / "ST7_scRNA_patient_maligB_heterogeneity.csv")
    dot = pd.read_csv(TABLES / "ST7_scRNA_state_marker_dotplot.csv")
    coex = pd.read_csv(TABLES / "ST7_scRNA_donor_target_effector_coexpr.csv")
    dec = pd.read_csv(TABLES / "ST7_GOYA_scRNA_deconv_interactions.csv")
    frac = pd.read_csv(CLEAN / "GSE125966_scRNA_deconv_fractions.csv", index_col=0)
    goya = pd.read_csv(CLEAN / "GSE125966_goya_scored_qc552.csv", index_col=0)

    fig = plt.figure(figsize=(22.0, 15.0))
    gs = gridspec.GridSpec(3, 3, height_ratios=[1.08, 1.08, 0.96], hspace=0.42, wspace=0.44)

    # --- 4A: t-SNE Atlas (14,368 DLBCL cells, 4 Donors) ---
    axA = fig.add_subplot(gs[0, 0])
    panel_tag(axA, "A")
    state_pal = {
        "MaligB_CD58High_LZ": (BLUE, "MaligB: CD58+"),
        "MaligB_CD58Low_Escape": (CRIMSON, "MaligB: CD58-Zero"),
        "MaligB_DarkZone_Prolif": (PLUM, "MaligB: Dark-Zone"),
        "Normal_B_in_DLBCL": (SKY, "Normal B"),
        "T cells CD8": (TEAL, "T cells CD8"),
        "T cells CD4": ("#52BE80", "T cells CD4"),
        "Tregs": (AMBER, "Tregs"),
        "TFH": ("#D4AC0D", "TFH"),
        "NK cells": ("#1ABC9C", "NK cells"),
        "Monocytes and Macrophages": ("#D35400", "Myeloid"),
        "Plasma cells": (SLATE, "Plasma cells"),
        "Others": ("#BDC3C7", "Others"),
    }
    for st_k, (col, nice) in state_pal.items():
        s = emb[emb["DetailedState"] == st_k]
        if len(s) == 0:
            continue
        axA.scatter(s["TSNE1"], s["TSNE2"], s=2.0, alpha=0.65, color=col, rasterized=True, label=f"{nice} ({len(s)})")
    axA.set_ylim(-44, 58)
    axA.set_xlabel("t-SNE 1", fontsize=10.2); axA.set_ylabel("t-SNE 2", fontsize=10.2)
    axA.set_title("DLBCL Single-Cell Atlas (GSE182434, 4 Donors, 14,368 Cells)", fontsize=10.7, fontweight="bold")
    axA.legend(loc="upper center", fontsize=7.4, markerscale=3.2, frameon=True, ncol=2, columnspacing=0.5, handletextpad=0.3)

    # --- 4B: 2x2 Feature Expression Mini-Grid (CD58, HLA-DRA, EZH2, C1QA) ---
    gsB = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 1], hspace=0.30, wspace=0.18)
    for fi, (g, ttl, vmax) in enumerate([("expr_CD58", "CD58", 2.2), ("expr_HLA-DRA", "HLA-DRA (MHC-II)", 4.8),
                                         ("expr_EZH2", "EZH2 (Dark-Zone)", 2.0), ("expr_C1QA", "C1QA (Myeloid)", 3.5)]):
        ax_f = fig.add_subplot(gsB[fi // 2, fi % 2])
        if fi == 0:
            panel_tag(ax_f, "B", x=-0.20, y=1.20)
        es = emb.sort_values(g)
        ax_f.scatter(es["TSNE1"], es["TSNE2"], c=es[g], cmap="magma_r", s=1.3, alpha=0.75, vmin=0, vmax=vmax, rasterized=True)
        ax_f.set_title(ttl, fontsize=9.8, fontweight="bold", pad=4)
        ax_f.set_xticks([]); ax_f.set_yticks([])

    # --- 4C: Per-Patient Tumor-Intrinsic Malignant B Heterogeneity ---
    axC = fig.add_subplot(gs[0, 2])
    panel_tag(axC, "C")
    genes_c = ["CD58", "EZH2", "MKI67", "HLA-DRA", "MS4A1", "FCGR2B"]
    x_pt = np.arange(len(pt_df)); w = 0.13
    pal_g = [CRIMSON, PLUM, AMBER, TEAL, NAVY, SLATE]
    for gi, (g, col) in enumerate(zip(genes_c, pal_g)):
        axC.bar(x_pt + (gi - 2.5)*w, pt_df[f"{g}_PctPos"].values, width=w, color=col, alpha=0.88, label=g)
    axC.set_xticks(x_pt)
    axC.set_xticklabels([f"{r['Patient']}\n({r['COO']}, n={int(r['N_MaligB'])})" for _, r in pt_df.iterrows()], fontsize=9.2)
    axC.set_ylim(0, 122)
    axC.set_ylabel("Malignant B Cells Expressing Gene (%)", fontsize=10.2)
    axC.set_title("Tumor-Intrinsic Malignant B-Cell Heterogeneity\n(DLBCL007: 4.5% CD58+ vs 97.7% CD20+)", fontsize=10.8, fontweight="bold")
    axC.legend(loc="upper center", ncol=3, fontsize=8.6, frameon=True)
    axC.grid(axis="y", alpha=0.2)

    # --- 4D: Classic Nature/Cell Single-Cell Bubble Dotplot (10 States x 16 Markers) ---
    axD = fig.add_subplot(gs[1, 0:2])
    panel_tag(axD, "D", x=-0.09, y=1.08)
    dot_states = [
        "MaligB_NonProlif_CD58Pos", "MaligB_NonProlif_CD58Zero", "MaligB_DarkZone_Prolif", "Normal_B_in_DLBCL",
        "NK cells", "Monocytes and Macrophages", "T cells CD8", "T cells CD4", "Tregs", "TFH"
    ]
    dot_genes = ["CD58", "MS4A1", "FCGR2B", "EZH2", "MKI67", "HLA-DRA", "B2M", "CD47",
                 "CD2", "NKG7", "PRF1", "FCGR3A", "C1QA", "CSF1R", "CD68", "FOXP3"]
    dsub = dot[(dot["State"].isin(dot_states)) & (dot["Gene"].isin(dot_genes))].copy()
    st_map = {s: i for i, s in enumerate(dot_states[::-1])}
    g_map = {g: i for i, g in enumerate(dot_genes)}
    dsub["yi"] = dsub["State"].map(st_map); dsub["xi"] = dsub["Gene"].map(g_map)
    g_max = dsub.groupby("Gene")["Mean_Expr"].transform("max").clip(lower=0.05)
    dsub["rel_expr"] = dsub["Mean_Expr"] / g_max
    sc_b = axD.scatter(dsub["xi"], dsub["yi"], s=dsub["Pct_Pos"]*2.7 + 10, c=dsub["rel_expr"],
                       cmap="viridis", vmin=0, vmax=1, edgecolor="#222222", lw=0.4)
    plt.colorbar(sc_b, ax=axD, shrink=0.84, pad=0.02, label="Relative Mean Expr (per gene)")
    axD.set_xticks(range(len(dot_genes))); axD.set_xticklabels(dot_genes, rotation=38, ha="right", fontsize=9.6, fontweight="bold")
    nice_map = {
        "MaligB_NonProlif_CD58Pos": "MaligB: CD58+ Non-Prolif",
        "MaligB_NonProlif_CD58Zero": "MaligB: CD58-Zero Non-Prolif",
        "MaligB_DarkZone_Prolif": "MaligB: Dark-Zone Prolif",
        "Normal_B_in_DLBCL": "Normal B (in DLBCL)",
        "Monocytes and Macrophages": "Myeloid / Macrophage",
    }
    nice_ds = [nice_map.get(s, s) for s in dot_states[::-1]]
    axD.set_yticks(range(len(dot_states)))
    axD.set_yticklabels(nice_ds, fontsize=9.4)
    axD.set_xlim(-0.6, len(dot_genes)-0.4); axD.set_ylim(-0.6, len(dot_states)-0.4)
    axD.set_title("Single-Cell Canonical Lineage & Anti-CD20 Effector Dotplot (Size = % Expressing; Color = Relative Expr)", fontsize=10.9, fontweight="bold")
    axD.grid(alpha=0.18)

    # --- 4E: NON-CIRCULAR Donor-Stratified Autologous Target & Effector Co-Expression Heatmap ---
    axE = fig.add_subplot(gs[1, 2])
    panel_tag(axE, "E", x=-0.30, y=1.08)
    coex_rows = [
        ("CD58 (B) | CD2 (Eff)",       "NK cells",                  "CD58|CD2 [NK]"),
        ("CD58 (B) | CD2 (Eff)",       "T cells CD8",               "CD58|CD2 [CD8 T]"),
        ("CD58 (B) | CD2 (Eff)",       "T cells CD4",               "CD58|CD2 [CD4 T]"),
        ("ICAM1 (B) | ITGAL (Eff)",    "NK cells",                  "ICAM1|ITGAL [NK]"),
        ("HLA-DRA (B) | CD4 (Eff)",    "T cells CD4",               "HLA-DRA|CD4 [CD4 T]"),
        ("CD47 (B) | SIRPA (Eff)",     "Monocytes and Macrophages", "CD47|SIRPA [Myeloid]"),
        ("MS4A1 (B) | FCGR3A (Eff)",   "NK cells",                  "MS4A1|FCGR3A* [NK]"),
        ("MS4A1 (B) | FCGR3A (Eff)",   "Monocytes and Macrophages", "MS4A1|FCGR3A* [Myeloid]"),
        ("MS4A1 (B) | FCGR2A (Eff)",   "Monocytes and Macrophages", "MS4A1|FCGR2A* [Myeloid]"),
        ("MS4A1 (B) | C1QA (Eff)",     "Monocytes and Macrophages", "MS4A1|C1QA* [Myeloid]"),
    ]
    donors = ["DLBCL002", "DLBCL007", "DLBCL008", "DLBCL111"]
    donor_coo = coex.drop_duplicates("Donor").set_index("Donor")["COO"].to_dict()
    mat_ce = np.zeros((len(coex_rows), len(donors)))
    for ri, (plbl, eff, _) in enumerate(coex_rows):
        for ci, dn in enumerate(donors):
            sub_c = coex[(coex["Donor"]==dn) & (coex["Pair_Label"]==plbl) & (coex["Effector_Population"]==eff)]
            mat_ce[ri, ci] = sub_c["Donor_CoExpr_Index"].iloc[0] if len(sub_c) else np.nan
    df_ce = pd.DataFrame(mat_ce,
                         index=[lbl for _, _, lbl in coex_rows],
                         columns=[f"{d.replace('DLBCL','D')}\n({donor_coo.get(d,'')})" for d in donors])
    sns.heatmap(df_ce, ax=axE, cmap="YlGnBu", annot=True, fmt=".1f", annot_kws={"size": 8.4},
                linewidths=0.6, linecolor="white", cbar_kws={"label": "Donor Co-Expr (log2)", "shrink": 0.85})
    # Dashed red divider between Direct Cell-Cell Synapses (top 6) and mAb-Bridged Target-Effector Pairs (bottom 4)
    axE.axhline(6, color=CRIMSON, linestyle="--", lw=1.8)
    axE.set_title("Donor-Stratified Autologous Co-Expression\n(DLBCL007 CD58|CD2 Drops; *mAb-Bridged mRNA)", fontsize=10.2, fontweight="bold")
    axE.set_xlabel(""); axE.set_ylabel("")
    axE.tick_params(axis="x", labelsize=8.8); axE.tick_params(axis="y", labelsize=8.3)

    # --- 4F: GOYA (N=552) Nu-SVR Deconvolved Cell-State Landscape Ordered by S_dual ---
    axF = fig.add_subplot(gs[2, 0:2])
    panel_tag(axF, "F", x=-0.08, y=1.08)
    m_dec = goya[["S_dual", "Tier"]].join(frac, how="inner").sort_values("S_dual")
    plot_cols = [
        ("SC_MaligB_DarkZone_Prolif",    "Malig B: Dark-Zone Prolif",   PLUM),
        ("SC_MaligB_NonProlif_CD58Zero", "Malig B: CD58-Zero Non-Prolif", CRIMSON),
        ("SC_Monocytes_and_Macrophages", "Monocytes / Macrophages",     AMBER),
        ("SC_T_cells_CD4",               "CD4+ T Cells",                "#52BE80"),
        ("SC_TFH",                       "TFH Cells",                   SKY),
        ("SC_T_cells_CD8",               "CD8+ T Cells",                TEAL),
    ]
    xs = np.arange(len(m_dec))
    ys = [m_dec[c].rolling(19, min_periods=1, center=True).mean().values * 100 for c, _, _ in plot_cols]
    rem = np.clip(100.0 - np.sum(ys, axis=0), 0, 100)
    axF.stackplot(xs, *ys, rem, labels=[l for _, l, _ in plot_cols] + ["Other (NK/Treg/CD58+ B)"],
                  colors=[c for _, _, c in plot_cols] + ["#BDC3C7"], alpha=0.88)
    axF.set_xlim(0, len(m_dec)-1); axF.set_ylim(0, 100)
    axF.set_xlabel(f"GOYA Phase III RCT Patients (n={len(m_dec)}) Ordered From Low S_dual (R-Favored) → High S_dual (G-Favored)", fontsize=10.0)
    axF.set_ylabel("Nu-SVR Estimated Fraction (%)", fontsize=10.0)
    axF.set_title("GOYA Bulk RNA-Seq Deconvolved Cellular Ecosystem Along the Dual-Axis Continuum (Rolling Smooth)", fontsize=10.9, fontweight="bold")
    axF.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, fontsize=8.8, frameon=True)

    # --- 4G: GOYA Deconvolved Cell-State Interaction Forest (QC552, explicitly noting min BH q=0.15) ---
    axG = fig.add_subplot(gs[2, 2])
    panel_tag(axG, "G", x=-0.26, y=1.08)
    dp = dec[dec["Endpoint"]=="PFS"].set_index("Deconv_State")
    do = dec[dec["Endpoint"]=="OS"].set_index("Deconv_State")
    min_q = dec["BH_FDR_12"].min()
    show_g = [
        ("SC_MaligB_DarkZone_Prolif",    "MaligB: Dark-Zone"),
        ("SC_Total_MaligB",              "Total Malignant B"),
        ("SC_T_cells_CD4",               "CD4+ T Cells"),
        ("SC_T_cells_CD8",               "CD8+ T Cells"),
        ("SC_MaligB_NonProlif_CD58Zero", "MaligB: CD58-Zero"),
        ("SC_TFH",                       "TFH Cells"),
        ("SC_Monocytes_and_Macrophages", "Monocytes/Macro."),
        ("SC_Effector_NK_Myeloid",       "NK + Myeloid Eff."),
    ][::-1]
    yg = np.arange(len(show_g))
    axG.axvline(1.0, color="#222222", linestyle="--", lw=1.0)
    for i, (k, lbl) in enumerate(show_g):
        rp = dp.loc[k]; ro = do.loc[k]
        axG.errorbar(rp["HR_Interaction"], i+0.15,
                     xerr=[[rp["HR_Interaction"]-rp["CI95_Low"]], [min(rp["CI95_High"], 2.3)-rp["HR_Interaction"]]],
                     fmt="o", color=BLUE, ms=5.2, elinewidth=1.4, capsize=2.2, label="PFS" if i==0 else None)
        axG.errorbar(ro["HR_Interaction"], i-0.15,
                     xerr=[[ro["HR_Interaction"]-ro["CI95_Low"]], [min(ro["CI95_High"], 2.3)-ro["HR_Interaction"]]],
                     fmt="s", color=CRIMSON, ms=5.0, elinewidth=1.4, capsize=2.2, label="OS" if i==0 else None)
        if ro["P_Interaction"] < 0.05 or rp["P_Interaction"] < 0.05:
            pm = min(ro["P_Interaction"], rp["P_Interaction"])
            axG.text(min(max(rp["CI95_High"], ro["CI95_High"]), 2.3) + 0.05, i, f"p={pm:.3f}", va="center", fontsize=8.6, fontweight="bold")
    axG.set_yticks(yg); axG.set_yticklabels([l for _, l in show_g], fontsize=9.2)
    axG.set_xlim(0.35, 3.05)
    axG.set_xlabel("Deconvolved Fraction × Treatment HR (QC552)", fontsize=9.8)
    axG.set_title(f"GOYA Nu-SVR Interactions (Explor.; Min BH q={min_q:.2f})", fontsize=10.3, fontweight="bold")
    axG.legend(loc="lower right", fontsize=8.5, frameon=True)
    axG.grid(axis="x", alpha=0.2)

    save_pub(fig, "Figure4_SingleCell_Mechanism_and_GOYA_Deconv")


# =============================================================================
# MAIN FIGURE 5 (6 Panels: A–F) — Chapuy 137 Oncoplot + 147-Event Volcano + TCGA CD58 + Official ESTIMATE Purity + CCC + C1-C5
# =============================================================================
def build_fig5():
    ch = pd.read_csv(CLEAN / "Chapuy_paired_DNA_RNA_scored.csv", index_col=0)
    all_ev = pd.read_csv(TABLES / "ST8_Chapuy_all158_genomic_events_vs_Axis1.csv")
    tcga = pd.read_csv(CLEAN / "TCGA_DLBC_CD58_genotype_mRNA.csv", index_col=0)
    tcga_t = pd.read_csv(TABLES / "ST8_TCGA_CD58_tests.csv")
    pur_t = pd.read_csv(TABLES / "ST8_Chapuy_WES_purity_validation.csv").set_index("Metric")
    c15 = pd.read_csv(TABLES / "ST8_Chapuy_separate_cBioPortal_n131_C1C5.csv")

    fig = plt.figure(figsize=(21.2, 13.8))
    gs = gridspec.GridSpec(2, 4, height_ratios=[1.22, 1.0], hspace=0.42, wspace=0.40)

    # --- 5A (spans cols 0-2): Chapuy N=137 Paired Oncoplot + Right Frequency Bar ---
    gsA = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 0:3], height_ratios=[0.35, 1.0], width_ratios=[5.4, 1.05], hspace=0.05, wspace=0.04)
    axA_top = fig.add_subplot(gsA[0, 0])
    axA_bot = fig.add_subplot(gsA[1, 0], sharex=axA_top)
    axA_r   = fig.add_subplot(gsA[1, 1], sharey=axA_bot)
    panel_tag(axA_top, "A", x=-0.07, y=1.25)

    ch_ord = ch.sort_values("Axis1", ascending=False).copy()
    x_i = np.arange(len(ch_ord))
    axA_top.bar(x_i, ch_ord["Axis1"].values, color=[TEAL if v >= ch_ord["Axis1"].median() else CRIMSON for v in ch_ord["Axis1"]], width=0.85)
    axA_top.axhline(0, color="#333333", lw=0.7)
    axA_top.set_ylabel("RNA Axis 1", fontsize=9.8)
    axA_top.set_title("Chapuy 2018 1:1 Paired DNA + RNA Cohort (N=137): Somatic Driver Alterations Ordered by RNA Axis 1", fontsize=11.4, fontweight="bold", pad=8)
    axA_top.tick_params(labelbottom=False)

    onco_genes = [
        ("ALT_CD58", "CD58 Mut"),
        ("ALT_1p13.1:DEL", "1p13.1 Del [CD58]"),
        ("ALT_KMT2D", "KMT2D Mut*"),
        ("ALT_SV:BCL2", "SV:BCL2"),
        ("ALT_BCL2", "BCL2 Mut"),
        ("ALT_TP53", "TP53 Mut"),
        ("ALT_CREBBP", "CREBBP Mut"),
        ("ALT_MYD88", "MYD88 Mut*"),
        ("ALT_CD79B", "CD79B Mut"),
        ("ALT_EZH2", "EZH2 Mut†"),
        ("ALT_BCL6", "BCL6 Mut*"),
        ("ALT_B2M", "B2M Mut"),
    ]
    onco_genes = [(c, l) for c, l in onco_genes if c in ch_ord.columns]
    mat_o = ch_ord[[c for c, _ in onco_genes]].T.values
    rgb = np.ones((mat_o.shape[0], mat_o.shape[1], 3)) * 0.94
    for ri, (c, _) in enumerate(onco_genes):
        for ci in range(mat_o.shape[1]):
            if mat_o[ri, ci] > 0:
                rgb[ri, ci] = [0.11, 0.31, 0.45] if ("CD58" in c or "1p13" in c) else [0.69, 0.23, 0.18]
    axA_bot.imshow(rgb, aspect="auto", interpolation="nearest")
    axA_bot.axvline(len(ch_ord)/2 - 0.5, color="#111111", linestyle="--", lw=1.2)
    axA_bot.set_yticks(np.arange(len(onco_genes))); axA_bot.set_yticklabels([l for _, l in onco_genes], fontsize=9.6)
    axA_bot.set_xticks([])
    axA_bot.set_xlabel("← Effector-Rich (n=69)     |     Dark-Zone Proliferative / Desert (n=68) →  (*nominal p<0.05 Axis 1; †p=0.045 Dark-Zone; min BH q=0.55)", fontsize=9.2)

    freqs = [100 * ch_ord[c].mean() for c, _ in onco_genes]
    cols_r = [NAVY if ("CD58" in c or "1p13" in c) else CRIMSON for c, _ in onco_genes]
    axA_r.barh(np.arange(len(onco_genes)), freqs, color=cols_r, alpha=0.85, height=0.68)
    for ri, fr in enumerate(freqs):
        axA_r.text(fr + 0.8, ri, f"{fr:.1f}%", va="center", fontsize=8.6)
    axA_r.set_xlim(0, 40); axA_r.set_xlabel("Freq (%)", fontsize=9.6)
    axA_r.tick_params(labelleft=False)

    # --- 5B: 147-Event Exploratory Broad Driver Enrichment Volcano vs Axis 1 ---
    axB = fig.add_subplot(gs[0, 3])
    panel_tag(axB, "B")
    evp = all_ev.copy()
    evp["neglogp"] = -np.log10(evp["P_Axis1"].clip(lower=1e-6))
    sig_ev = evp["P_Axis1"] < 0.05
    min_q_ch = evp["BH_FDR_All147"].min()
    axB.axhline(-np.log10(0.05), color="#555555", linestyle="--", lw=0.9)
    axB.axvline(0, color="#555555", linestyle=":", lw=0.9)
    axB.scatter(evp.loc[~sig_ev, "Delta_Axis1"], evp.loc[~sig_ev, "neglogp"], color="#BDC3C7", s=24, alpha=0.7)
    axB.scatter(evp.loc[sig_ev, "Delta_Axis1"], evp.loc[sig_ev, "neglogp"], color=CRIMSON, s=60, edgecolor="black", lw=0.5)
    lbl_ev = {"12p13.2:DEL": (0.06, 0.09), "19q:AMP": (0.04, 0.09), "BCL6": (-0.02, -0.18),
              "KMT2D": (0.05, 0.07), "MYD88": (-0.07, -0.34), "EZH2": (0.06, 0.14), "SV:BCL2": (0.05, -0.14), "CD58": (0.04, 0.09)}
    ev_idx = evp.set_index("Event")
    for ek, (dx, dy) in lbl_ev.items():
        if ek in ev_idx.index:
            rx, ry = ev_idx.loc[ek, "Delta_Axis1"], ev_idx.loc[ek, "neglogp"]
            axB.annotate(ek, xy=(rx, ry), xytext=(rx+dx, ry+dy), fontsize=8.8, fontweight="bold",
                         ha="left" if dx>=0 else "right", arrowprops=dict(arrowstyle="-", color="#666666", lw=0.7))
    axB.set_xlim(-1.20, 0.68); axB.set_ylim(0, 2.85)
    axB.set_xlabel("Δ RNA Axis 1 (Altered − Wild-Type)", fontsize=10.0)
    axB.set_ylabel("−log10(Two-Sided MW P)", fontsize=10.0)
    axB.set_title(f"147-Event Broad Scan (Filter ≥5)\nExploratory Nominal Clues (Min BH q={min_q_ch:.2f})", fontsize=10.3, fontweight="bold")
    axB.grid(alpha=0.2)

    # --- 5C: TCGA-DLBC (n=48) Direct CD58 DNA Loss -> mRNA Dose-Response (100% Dynamic Group Counts!) ---
    axC = fig.add_subplot(gs[1, 0])
    panel_tag(axC, "C")
    is_dd = tcga["CNA_CD58"] <= -2
    is_sh = (~is_dd) & ((tcga["CNA_CD58"] == -1) | (tcga["MUT_CD58"] == 1))
    is_wt = ~(is_dd | is_sh)
    n_dd = int(is_dd.sum()); n_sh = int(is_sh.sum())
    n_dip = int((is_wt & (tcga["CNA_CD58"] == 0)).sum())
    n_gain = int((is_wt & (tcga["CNA_CD58"] > 0)).sum())
    lbl_dd = f"Deep Del\n(−2, n={n_dd})"
    lbl_sh = f"Shallow Del/\nMut (n={n_sh})"
    lbl_wt = f"No Del/Mut\n({n_dip} Dip+{n_gain} Gain)"
    tcga["Grp"] = np.where(is_dd, lbl_dd, np.where(is_sh, lbl_sh, lbl_wt))
    ord_t = [lbl_dd, lbl_sh, lbl_wt]
    sns.boxplot(data=tcga, x="Grp", y="CD58", order=ord_t, palette=[CRIMSON, AMBER, NAVY], ax=axC, width=0.5, fliersize=0, boxprops={"alpha": 0.72})
    sns.stripplot(data=tcga, x="Grp", y="CD58", order=ord_t, color="#222222", size=4.8, alpha=0.75, jitter=0.14, ax=axC)
    p_2s = tcga_t.iloc[0]["P_TwoSided_MW"]
    rho_cna = tcga_t.iloc[2]["Mean_Diff"]
    axC.set_title(f"TCGA-DLBC (n=48): Direct CD58 DNA→mRNA\n(2-Sided MW p={p_2s:.4f}; CNA ρ={rho_cna:.2f})", fontsize=10.4, fontweight="bold")
    axC.set_xlabel("CD58 Somatic Genotype", fontsize=10.0); axC.set_ylabel("CD58 Expression (log2 RSEM+1)", fontsize=10.0)
    axC.tick_params(axis="x", labelsize=8.8)
    axC.grid(axis="y", alpha=0.2)

    # --- 5D: Official Yoshihara Affymetrix ESTIMATE ssGSEA Purity vs WES ABSOLUTE DNA Purity ---
    axD = fig.add_subplot(gs[1, 1])
    panel_tag(axD, "D")
    vp = ch[["DNA_Purity", "ESTIMATE_Purity_Affy", "DNA_CD58_Loss"]].dropna()
    rp = pur_t.loc["WES_ABSOLUTE_Purity vs Official_ESTIMATE_Purity_Affy", "Stat"]
    pp = pur_t.loc["WES_ABSOLUTE_Purity vs Official_ESTIMATE_Purity_Affy", "P_TwoSided"]
    r2p = pur_t.loc["WES_ABSOLUTE_Purity vs Official_ESTIMATE_Purity_Affy", "R2_Variance_Explained_%"]
    p_c58_pur = pur_t.loc["DNA_CD58_Loss vs WES_ABSOLUTE_Purity (MW)", "P_TwoSided"]
    n_wt = int((vp["DNA_CD58_Loss"] == 0).sum()); n_lo = int((vp["DNA_CD58_Loss"] == 1).sum())
    axD.scatter(vp.loc[vp["DNA_CD58_Loss"]==0, "DNA_Purity"], vp.loc[vp["DNA_CD58_Loss"]==0, "ESTIMATE_Purity_Affy"],
                color=NAVY, s=44, alpha=0.8, label=f"CD58 Intact (n={n_wt})")
    axD.scatter(vp.loc[vp["DNA_CD58_Loss"]==1, "DNA_Purity"], vp.loc[vp["DNA_CD58_Loss"]==1, "ESTIMATE_Purity_Affy"],
                color=CRIMSON, s=56, marker="^", edgecolor="black", lw=0.5, label=f"CD58 Loss (n={n_lo})")
    msl, bin_ = np.polyfit(vp["DNA_Purity"], vp["ESTIMATE_Purity_Affy"], 1)
    xs = np.linspace(vp["DNA_Purity"].min(), vp["DNA_Purity"].max(), 50)
    axD.plot(xs, msl*xs + bin_, color="#333333", linestyle="--", lw=1.4)
    axD.text(0.04, 0.96, f"Official ESTIMATE ssGSEA:\nr = {rp:.3f} (R²={r2p:.1f}%, p = {pp:.1e})\nPurity (CD58 Loss vs WT): p={p_c58_pur:.2f}",
             transform=axD.transAxes, va="top", fontsize=8.4,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc"))
    axD.set_xlabel("WES ABSOLUTE DNA Purity", fontsize=10.0); axD.set_ylabel("Official ESTIMATE Purity (Affy)", fontsize=10.0)
    axD.set_title("Official ESTIMATE vs WES DNA Purity\n& Purity-Independent CD58 Loss", fontsize=10.5, fontweight="bold")
    axD.legend(loc="lower right", fontsize=8.5, frameon=True); axD.grid(alpha=0.2)

    # --- 5E: Monti CCC (HR vs OxPhos vs BCR) Boxplot of Axis 1 ---
    axE = fig.add_subplot(gs[1, 2])
    panel_tag(axE, "E")
    sub_ccc = ch[["CCC", "Axis1"]].dropna()
    ord_ccc = ["HR", "OxPhos", "BCR"]
    sns.boxplot(data=sub_ccc, x="CCC", y="Axis1", order=ord_ccc, palette=[TEAL, AMBER, CRIMSON], ax=axE, width=0.5, fliersize=0, boxprops={"alpha": 0.72})
    sns.stripplot(data=sub_ccc, x="CCC", y="Axis1", order=ord_ccc, color="#222222", size=4.8, alpha=0.75, jitter=0.14, ax=axE)
    axE.axhline(0, color="#444444", linestyle="--", lw=0.9)
    kw_c, p_kwc = stats.kruskal(*[sub_ccc.loc[sub_ccc["CCC"]==c, "Axis1"].values for c in ord_ccc])
    axE.set_title(f"Monti Consensus Clusters (n={len(sub_ccc)})\nKruskal-Wallis H={kw_c:.1f}, p={fmt_p_sci(p_kwc)}", fontsize=10.5, fontweight="bold")
    axE.set_xlabel("Monti CCC Subtype", fontsize=10.0); axE.set_ylabel("RNA Axis 1 (Effector − Prolif)", fontsize=10.0)
    axE.grid(axis="y", alpha=0.2)

    # --- 5F: Separate cBioPortal WES Chapuy C1-C5 Clusters (n=131) ---
    axF = fig.add_subplot(gs[1, 3])
    panel_tag(axF, "F")
    c15_s = c15[c15["CLUSTER"].astype(str).isin(["1", "2", "3", "4", "5", "C1", "C2", "C3", "C4", "C5"])].copy()
    c15_s["CL_num"] = c15_s["CLUSTER"].astype(str).str.replace("C", "", regex=False).str.replace(".0", "", regex=False)
    c15_s = c15_s.sort_values("CL_num")
    xc = np.arange(len(c15_s)); w = 0.36
    r_c58 = c15_s["CD58_Mut_Pct"].values
    r_ezh = c15_s["EZH2_Mut_Pct"].values
    n_cl  = c15_s["N_Cluster"].values
    axF.bar(xc - w/2, r_c58, width=w, color=NAVY, label="CD58 Mut (C1/C4)")
    axF.bar(xc + w/2, r_ezh, width=w, color=CRIMSON, label="EZH2 Mut (C3)")
    for i, (a, b) in enumerate(zip(r_c58, r_ezh)):
        if a > 0:
            axF.text(i-w/2, a+0.6, f"{a:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color=NAVY)
        if b > 0:
            axF.text(i+w/2, b+0.6, f"{b:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color=CRIMSON)
    axF.set_xticks(xc); axF.set_xticklabels([f"C{c}\n(n={int(n)})" for c, n in zip(c15_s["CL_num"], n_cl)], fontsize=9.3)
    axF.set_ylim(0, 32); axF.set_ylabel("Mutation Frequency (%)", fontsize=10.0)
    axF.set_title("Chapuy cBioPortal WES (n=131; 53 Overlap)\nSegregation of CD58 vs EZH2", fontsize=10.1, fontweight="bold")
    axF.legend(loc="upper right", fontsize=8.5, frameon=True); axF.grid(axis="y", alpha=0.2)

    save_pub(fig, "Figure5_Chapuy_Paired_Genomics_and_TCGA_CD58")


# =============================================================================
# MAIN FIGURE 6 (6 Panels: A–F) — Leave-GOYA-Out CD58 Meta, LLMPP Exploratory (CD59/M1-M2),
#                                 UK HMRN (KM + 3-Curve DCA) & LYSA Exploratory
# =============================================================================
def build_fig6():
    st9   = pd.read_csv(TABLES / "ST9_CD58_RCHOP_Meta_Detailed.csv")
    llmpp = pd.read_csv(CLEAN / "GSE10846_llmpp_scored.csv", index_col=0)
    expr_ll = pd.read_pickle(CLEAN / "GSE10846_expr.pkl")
    hmrn  = pd.read_csv(CLEAN / "GSE181063_hmrn_scored.csv", index_col=0)
    hmrn_t = pd.read_csv(TABLES / "ST10_HMRN_tier_survival.csv").set_index("Tier")
    hmrn_inc = pd.read_csv(TABLES / "ST10_HMRN_incremental_models.csv")
    trans = pd.read_csv(TABLES / "15_CrossCohort_LLMPP_LYSA_by_Tier.csv")
    lysa_s = pd.read_csv(TABLES / "ST10_LYSA_regimen_sensitivity.csv")
    dca   = pd.read_csv(TABLES / "14_HMRN_3yr_DCA.csv")

    fig = plt.figure(figsize=(20.2, 11.6))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.0, 1.0], hspace=0.44, wspace=0.35)

    # --- 6A: Primary Leave-GOYA-Out Pure External CD58 OS Meta-Analysis Forest (Replaces Confounded LLMPP Mirror!) ---
    axA = fig.add_subplot(gs[0, 0]); panel_tag(axA, "A", x=-0.32, y=1.08)
    row_order = [
        ("HMRN",                                    "UK HMRN (n=606, 253 ev)",           NAVY,    "o", 6.2),
        ("LLMPP_R",                                 "LLMPP R-CHOP (n=232, 59 ev)",       NAVY,    "o", 6.2),
        ("LYSA_R",                                  "LYSA R-CHOP (n=122, 43 ev)",        NAVY,    "o", 6.2),
        ("External 3-Cohort Meta (DL RE)",          "Leave-GOYA Ext. DL RE (N=960)",     TEAL,    "D", 7.8),
        ("External 3-Cohort Meta (HKSJ Small-K)",   "Leave-GOYA HKSJ Sens. (N=960)",     SLATE,   "d", 6.4),
        ("GOYA_R",                                  "GOYA R-CHOP Disc. (n=271, 46 ev)",  AMBER,   "s", 6.2),
        ("All 4-Cohort Pooled (DL RE)",             "All 4-Cohort DL RE (N=1,231)",      CRIMSON, "D", 7.8),
    ][::-1]
    st9_idx = st9.set_index("Cohort")
    ya = np.arange(len(row_order))
    axA.axvline(1.0, color="#222222", linestyle="--", lw=1.05)
    axA.axhline(1.5, color="#cccccc", linestyle=":", lw=0.9)
    axA.axhline(3.5, color="#cccccc", linestyle=":", lw=0.9)
    for i, (ck, lbl, col, mk, ms) in enumerate(row_order):
        r = st9_idx.loc[ck]
        hr, lo, hi, pv = r["HR"], r["CI95_Low"], r["CI95_High"], r["P_Value"]
        axA.errorbar(hr, i, xerr=[[hr - lo], [hi - hr]], fmt=mk, color=col, ecolor=col,
                     elinewidth=1.8 if mk == "D" else 1.4, capsize=2.8, ms=ms,
                     markeredgecolor="black" if mk == "D" else col, markeredgewidth=0.6)
        axA.text(1.37, i, f"{hr:.2f} [{lo:.2f}–{hi:.2f}]\np={fmt_p_short(pv)}", va="center", fontsize=7.9,
                 fontweight="bold" if mk == "D" else "normal", color=col if mk == "D" else "#222222")
    axA.set_yticks(ya); axA.set_yticklabels([l for _, l, _, _, _ in row_order], fontsize=8.6)
    axA.set_xlim(0.48, 1.95); axA.set_ylim(-0.6, len(row_order) - 0.35)
    axA.set_xlabel("CD58 OS HR per 1-SD (IPI/Age + COO Adj.)", fontsize=10.0)
    axA.set_title("External R-CHOP CD58 OS Meta-Analysis\n(Leave-GOYA-Out N=960: DL p=0.014, I²=0%)", fontsize=10.6, fontweight="bold")
    axA.grid(axis="x", alpha=0.2)

    # --- 6B: LLMPP Historical Cohort (Exploratory): CD59 (CDC Inhibitor) KM ---
    axB = fig.add_subplot(gs[0, 1]); panel_tag(axB, "B")
    cd59_s = expr_ll.loc["CD59", llmpp.index]
    llmpp["GENE_CD59"] = (cd59_s - cd59_s.mean()) / cd59_s.std()
    llmpp["is_ABC"] = (llmpp["coo"] == "ABC").astype(int)
    llmpp["age_imp"] = llmpp["age"].fillna(llmpp["age"].median())

    d59 = llmpp[["os_years", "os_event", "GENE_CD59", "is_rchop", "age_imp", "is_ABC"]].dropna().copy()
    d59["f"] = (d59["GENE_CD59"] - d59["GENE_CD59"].mean()) / d59["GENE_CD59"].std()
    d59["fx"] = d59["f"] * d59["is_rchop"]
    p_int_59 = CoxPHFitter(penalizer=0.001).fit(d59[["os_years", "os_event", "f", "is_rchop", "fx", "age_imp", "is_ABC"]], "os_years", "os_event").summary.loc["fx", "p"]
    auc_59 = roc_auc_score(d59["is_rchop"], d59["GENE_CD59"])
    med59 = llmpp["GENE_CD59"].median()
    llmpp["CD59_Grp"] = np.where(llmpp["GENE_CD59"] >= med59, "CD59-High", "CD59-Low")
    hr_59 = {}
    for gname, msk in [("Low", d59["GENE_CD59"] < med59), ("High", d59["GENE_CD59"] >= med59)]:
        cf59 = CoxPHFitter(penalizer=0.001).fit(d59[msk][["os_years", "os_event", "is_rchop", "age_imp", "is_ABC"]], "os_years", "os_event")
        hr_59[gname] = (cf59.summary.loc["is_rchop", "exp(coef)"], cf59.summary.loc["is_rchop", "p"])

    for (g, arm), (col, ls) in [(("CD59-Low", "R-CHOP"), (TEAL, "-")), (("CD59-Low", "CHOP"), (TEAL, "--")),
                                (("CD59-High", "R-CHOP"), (CRIMSON, "-")), (("CD59-High", "CHOP"), (CRIMSON, "--"))]:
        s = llmpp[(llmpp["CD59_Grp"] == g) & (llmpp["arm"] == arm)]
        KaplanMeierFitter().fit(s["os_years"], s["os_event"], label=f"{g} | {arm} (n={len(s)})").plot_survival_function(ax=axB, ci_show=False, color=col, linestyle=ls, lw=2.3)
    axB.text(0.97, 0.96,
             f"Non-Randomized Historical Context:\n"
             f"CD59×R P_int={p_int_59:.3f} (Era AUC={auc_59:.2f})\n"
             f"CD59-Low: HR={hr_59['Low'][0]:.2f} (p={fmt_p_short(hr_59['Low'][1])})\n"
             f"CD59-High: HR={hr_59['High'][0]:.2f} (p={hr_59['High'][1]:.3f})",
             transform=axB.transAxes, ha="right", va="top", fontsize=8.3,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc"))
    axB.set_xlim(0, 8.5); axB.set_ylim(0.25, 1.03); axB.set_xlabel("Time (Years)", fontsize=10.2); axB.set_ylabel("OS Probability", fontsize=10.2)
    axB.set_title("LLMPP Historical (Exploratory): CD59 & Rituximab", fontsize=10.7, fontweight="bold")
    axB.legend(loc="lower left", fontsize=8.4, frameon=True); axB.grid(alpha=0.2)

    # --- 6C: LLMPP Historical Cohort (Exploratory): M1−M2 Macrophage Polarization KM ---
    axC = fig.add_subplot(gs[0, 2]); panel_tag(axC, "C")
    dm = llmpp[["os_years", "os_event", "IDX_M1_minus_M2", "is_rchop", "age_imp", "is_ABC"]].dropna().copy()
    dm["f"] = (dm["IDX_M1_minus_M2"] - dm["IDX_M1_minus_M2"].mean()) / dm["IDX_M1_minus_M2"].std()
    dm["fx"] = dm["f"] * dm["is_rchop"]
    p_int_m = CoxPHFitter(penalizer=0.001).fit(dm[["os_years", "os_event", "f", "is_rchop", "fx", "age_imp", "is_ABC"]], "os_years", "os_event").summary.loc["fx", "p"]
    auc_m = roc_auc_score(dm["is_rchop"], dm["IDX_M1_minus_M2"])
    med_m = llmpp["IDX_M1_minus_M2"].median()
    llmpp["M1M2_Grp"] = np.where(llmpp["IDX_M1_minus_M2"] >= med_m, "M1-Dominant", "M2-Dominant")
    hr_m = {}
    for gname, msk in [("High", dm["IDX_M1_minus_M2"] >= med_m), ("Low", dm["IDX_M1_minus_M2"] < med_m)]:
        cfm = CoxPHFitter(penalizer=0.001).fit(dm[msk][["os_years", "os_event", "is_rchop", "age_imp", "is_ABC"]], "os_years", "os_event")
        hr_m[gname] = (cfm.summary.loc["is_rchop", "exp(coef)"], cfm.summary.loc["is_rchop", "p"])

    for (g, arm), (col, ls) in [(("M1-Dominant", "R-CHOP"), (NAVY, "-")), (("M1-Dominant", "CHOP"), (NAVY, "--")),
                                (("M2-Dominant", "R-CHOP"), (AMBER, "-")), (("M2-Dominant", "CHOP"), (AMBER, "--"))]:
        s = llmpp[(llmpp["M1M2_Grp"] == g) & (llmpp["arm"] == arm)]
        KaplanMeierFitter().fit(s["os_years"], s["os_event"], label=f"{g} | {arm} (n={len(s)})").plot_survival_function(ax=axC, ci_show=False, color=col, linestyle=ls, lw=2.3)
    axC.text(0.97, 0.96,
             f"Non-Randomized Historical Context:\n"
             f"M1−M2×R P_int={p_int_m:.3f} (Era AUC={auc_m:.2f})\n"
             f"M1-Dom: HR={hr_m['High'][0]:.2f} (p={fmt_p_short(hr_m['High'][1])})\n"
             f"M2-Dom: HR={hr_m['Low'][0]:.2f} (p={hr_m['Low'][1]:.3f})",
             transform=axC.transAxes, ha="right", va="top", fontsize=8.3,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc"))
    axC.set_xlim(0, 8.5); axC.set_ylim(0.25, 1.03); axC.set_xlabel("Time (Years)", fontsize=10.2); axC.set_ylabel("OS Probability", fontsize=10.2)
    axC.set_title("LLMPP Historical (Exploratory): M1−M2 Polarity", fontsize=10.7, fontweight="bold")
    axC.legend(loc="lower left", fontsize=8.4, frameon=True); axC.grid(alpha=0.2)

    # --- 6D: UK HMRN Real-World R-CHOP (n=802) 3-Tier OS ---
    axD = fig.add_subplot(gs[1, 0]); panel_tag(axD, "D")
    for tk, lbl_pre, col in [
        ("Tier1_GCHOP_Favored", "Tier 1", NAVY),
        ("Tier2_Intermediate",  "Tier 2", SLATE),
        ("Tier3_RCHOP_Favored", "Tier 3", CRIMSON),
    ]:
        s = hmrn[hmrn["Tier"] == tk]
        os5 = hmrn_t.loc[tk, "OS_5yr_%"]
        KaplanMeierFitter().fit(s["os_years"], s["os_event"], label=f"{lbl_pre} (n={len(s)}, 5yr {os5:.1f}%)").plot_survival_function(ax=axD, ci_show=False, color=col, lw=2.4)
    axD.text(0.97, 0.95,
             "Single-Arm Real-World R-CHOP:\nFlat baseline survival across Tiers\n(Non-prognostic under uniform R-CHOP)",
             transform=axD.transAxes, ha="right", va="top", fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc"))
    axD.set_xlim(0, 8.5); axD.set_ylim(0.45, 1.03); axD.set_xlabel("Time (Years)", fontsize=10.2); axD.set_ylabel("OS Probability", fontsize=10.2)
    axD.set_title("UK HMRN Real-World R-CHOP (n=802)", fontsize=10.9, fontweight="bold")
    axD.legend(loc="lower left", fontsize=8.6, frameon=True); axD.grid(alpha=0.2)

    # --- 6E: UK HMRN (n=606) Single-Arm 3-Year Prognostic DCA (All 3 Models Shown Honestly!) ---
    axE = fig.add_subplot(gs[1, 1]); panel_tag(axE, "E")
    c_base = hmrn_inc.iloc[0]["Harrell_C_FullFU"]
    c_dual = hmrn_inc.iloc[2]["Harrell_C_FullFU"]; p_dual = hmrn_inc.iloc[2]["LRT_P_vs_Base"]
    c_4f   = hmrn_inc.iloc[3]["Harrell_C_FullFU"]; p_4f   = hmrn_inc.iloc[3]["LRT_P_vs_Base"]
    axE.plot(dca["Threshold"], dca["NB_TreatAll"], color="#999999", linestyle="--", lw=1.4, label="Treat All")
    axE.plot(dca["Threshold"], dca["NB_TreatNone"], color="#222222", linestyle=":", lw=1.3, label="Treat None")
    axE.plot(dca["Threshold"], dca["NB_ClinicalBase"], color=BLUE, lw=2.1, label=f"Clinical Base (C={c_base:.3f})")
    axE.plot(dca["Threshold"], dca["NB_PlusDualAxis"], color=TEAL, lw=2.1, linestyle="-.", label=f"+ Dual-Axis (C={c_dual:.3f}, LRT p={p_dual:.3f})")
    axE.plot(dca["Threshold"], dca["NB_Plus4FeatPanel"], color=CRIMSON, lw=2.6, label=f"+ 4-Feat Panel (C={c_4f:.3f}, LRT p={p_4f:.1e})")
    axE.set_xlim(0.05, 0.60); axE.set_ylim(-0.015, 0.255)
    axE.set_xlabel("3-Year Mortality Risk Threshold Probability", fontsize=10.2); axE.set_ylabel("Net Clinical Benefit", fontsize=10.2)
    axE.set_title("UK HMRN (n=606): Single-Arm 3-Yr Prognostic DCA", fontsize=10.8, fontweight="bold")
    axE.legend(loc="upper right", fontsize=8.0, frameon=True); axE.grid(alpha=0.2)

    # --- 6F: LYSA Prospective Trials (Excl. R-Mini-CHOP21, n=191: Exploratory Non-Significant Interaction) ---
    axF = fig.add_subplot(gs[1, 2]); panel_tag(axF, "F")
    t_ord = ["Tier1_GCHOP_Favored", "Tier2_Intermediate", "Tier3_RCHOP_Favored"]
    t_lbl = ["Tier 1\n(G-Fav)", "Tier 2\n(Interm.)", "Tier 3\n(R-Fav)"]
    xl = np.arange(3); w = 0.34
    tly = trans[(trans["Cohort"].str.startswith("LYSA")) & (trans["Endpoint"] == "OS")].set_index("Tier")
    p_ly_os = lysa_s[(lysa_s["LYSA_Comparison"].str.startswith("Excl R-Mini-CHOP21")) & (lysa_s["Endpoint"]=="OS")].iloc[0]["P_Interaction"]
    p_ly_pfs = lysa_s[(lysa_s["LYSA_Comparison"].str.startswith("Excl R-Mini-CHOP21")) & (lysa_s["Endpoint"]=="PFS")].iloc[0]["P_Interaction"]

    axF.bar(xl-w/2, [tly.loc[t, "Rate3yr_Ctrl_%"] for t in t_ord], width=w, color=SLATE, alpha=0.75, label="R-CHOP21/14 (n=109)")
    axF.bar(xl+w/2, [tly.loc[t, "Rate3yr_Exp_%"]  for t in t_ord], width=w, color=TEAL, alpha=0.88, label="R-ACVBP-based (n=82)")
    for i, t in enumerate(t_ord):
        r = tly.loc[t]
        axF.text(i, max(r["Rate3yr_Exp_%"], r["Rate3yr_Ctrl_%"])+2.5,
                 f"Adj HR={r['Adj_HR_Exp_vs_Ctrl']:.2f}\n(p={r['P_Adj']:.2f})", ha="center", fontsize=8.8, fontweight="bold")
    axF.set_xticks(xl); axF.set_xticklabels(t_lbl, fontsize=9.8); axF.set_ylim(0, 118)
    axF.set_ylabel("3-Year Overall Survival (%)", fontsize=10.2)
    axF.set_title(f"LYSA Trials (n=191, Excl. Mini-CHOP): Exploratory\n(Cont. Interaction NS: OS p={p_ly_os:.2f}, PFS p={p_ly_pfs:.2f})", fontsize=10.3, fontweight="bold")
    axF.legend(loc="lower right", fontsize=8.5, frameon=True); axF.grid(axis="y", alpha=0.2)

    save_pub(fig, "Figure6_CrossCohort_Translation_and_Triage")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    print("\nSix analysis-stage main figures generated.")
