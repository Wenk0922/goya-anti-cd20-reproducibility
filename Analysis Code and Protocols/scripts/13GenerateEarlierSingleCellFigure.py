"""
13GenerateEarlierSingleCellFigure.py
Generate 300-DPI PNG + vector PDF Figure 4:
  Single-Cell Mechanistic Decoding in GSE182434 (14,368 DLBCL cells + 1,683 Tonsil Normal B)
  & Single-Cell Reference NNLS Deconvolution in GOYA Phase III RCT (n=553).
"""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

PROJ = Path(__file__).resolve().parent.parent
CLEAN = PROJ / "data" / "clean"
TABLES = PROJ / "results" / "tables"
PUB = PROJ / "results" / "figures" / "publication"
PUB.mkdir(parents=True, exist_ok=True)

NAVY = "#1B4F72"
BLUE = "#2E86C1"
CRIMSON = "#B03A2E"
TEAL = "#148F77"
AMBER = "#D68910"
SLATE = "#566573"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main():
    emb = pd.read_csv(CLEAN / "gse182434_dlbcl_tsne.csv", index_col=0)
    pt_df = pd.read_csv(TABLES / "ST7_scRNA_patient_maligB_heterogeneity.csv")
    lr_df = pd.read_csv(TABLES / "ST7_scRNA_ligand_receptor_matrix.csv")
    dec = pd.read_csv(TABLES / "ST7_GOYA_scRNA_deconv_interactions.csv")

    fig = plt.figure(figsize=(18.5, 11.8))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.34)

    # Panel A: t-SNE of 14,368 DLBCL cells colored by DetailedState
    axA = fig.add_subplot(gs[0, 0])
    state_pal = {
        "MaligB_CD58High_LZ": "#2E86C1",
        "MaligB_CD58Low_Escape": "#C0392B",
        "MaligB_DarkZone_Prolif": "#8E44AD",
        "Normal_B_in_DLBCL": "#85C1E9",
        "T cells CD8": "#148F77",
        "T cells CD4": "#52BE80",
        "Tregs": "#F39C12",
        "TFH": "#D4AC0D",
        "NK cells": "#1ABC9C",
        "Monocytes and Macrophages": "#D35400",
        "Plasma cells": "#7F8C8D",
        "Others": "#BDC3C7",
    }
    for st, col in state_pal.items():
        s = emb[emb["DetailedState"] == st]
        if len(s) == 0:
            continue
        nice = st.replace("MaligB_", "Malig B: ").replace("Normal_B_in_DLBCL", "Normal B").replace("Monocytes and Macrophages", "Myeloid/Macro")
        axA.scatter(s["TSNE1"], s["TSNE2"], s=2.2, alpha=0.65, color=col, rasterized=True, label=f"{nice} ({len(s)})")
    axA.set_xlabel("t-SNE 1", fontsize=9)
    axA.set_ylabel("t-SNE 2", fontsize=9)
    axA.set_title("A. DLBCL Single-Cell Atlas (GSE182434, 14,368 cells)\nMalignant B-Cell States & Immune Effector Lineages", fontsize=10.0, fontweight="bold")
    axA.legend(loc="best", fontsize=6.6, markerscale=3.2, frameon=True, ncol=2, columnspacing=0.6, handletextpad=0.3)

    # Panel B: Feature overlay of CD58 expression across the single-cell landscape (proving malignant B heterogeneity!)
    axB = fig.add_subplot(gs[0, 1])
    emb_s = emb.sort_values("expr_CD58")
    sc = axB.scatter(emb_s["TSNE1"], emb_s["TSNE2"], c=emb_s["expr_CD58"], cmap="magma_r", s=2.5, alpha=0.75, vmin=0, vmax=2.5, rasterized=True)
    plt.colorbar(sc, ax=axB, shrink=0.78, label="CD58 log1p(CP10K)")
    axB.set_xlabel("t-SNE 1", fontsize=9)
    axB.set_ylabel("t-SNE 2", fontsize=9)
    axB.set_title("B. Single-Cell CD58 Expression Landscape\nDiscrete Loss Within Malignant B-Cell Clones", fontsize=10.0, fontweight="bold")

    # Panel C: Per-Patient Malignant B-Cell Intrinsic Heterogeneity (CD58 vs EZH2 vs HLA-DRA vs MS4A1)
    axC = fig.add_subplot(gs[0, 2])
    genes_c = ["CD58", "EZH2", "MKI67", "HLA-DRA", "MS4A1"]
    x_pt = np.arange(len(pt_df))
    w = 0.15
    pal_g = [CRIMSON, "#8E44AD", AMBER, TEAL, NAVY]
    for gi, (g, col) in enumerate(zip(genes_c, pal_g)):
        col_pct = f"{g}_PctPos"
        if col_pct in pt_df.columns:
            axC.bar(x_pt + (gi - 2) * w, pt_df[col_pct].values, width=w, color=col, alpha=0.88, label=g)
    axC.set_xticks(x_pt)
    axC.set_xticklabels([f"{r['Patient']}\n({r['COO']}, n={int(r['N_MaligB'])})" for _, r in pt_df.iterrows()], fontsize=8.3)
    axC.set_ylabel("Malignant B Cells Expressing Gene (%)", fontsize=9)
    axC.set_ylim(0, 112)
    axC.set_title("C. Tumor-Intrinsic Malignant B Heterogeneity\nAcross DLBCL Patients (Independent of TME Purity)", fontsize=10.0, fontweight="bold")
    axC.legend(loc="upper right", ncol=3, fontsize=7.6, frameon=True)
    axC.grid(axis="y", alpha=0.22)

    # Panel D: Ligand-Receptor Communication Heatmap (CD58->CD2, HLA-DRA->CD4, ICAM1->ITGB2, FCGR3A->MS4A1, CD47->SIRPA)
    axD = fig.add_subplot(gs[1, 0:2])
    keep_lr = ["CD58->CD2", "ICAM1->ITGB2", "HLA-DRA->CD4", "HLA-DRA->LAG3", "B2M->KLRD1", "FCGR3A->MS4A1", "FCGR2A->MS4A1", "CD47->SIRPA"]
    lr_sub = lr_df[lr_df["LR_Pair"].isin(keep_lr)].copy()
    lr_sub["ColKey"] = lr_sub["MaligB_State"].str.replace("MaligB_", "", regex=False) + "\n× " + lr_sub["Effector_Cell"].str.replace("Monocytes and Macrophages", "Myeloid").str.replace("T cells ", "")
    # Select the most informative effector per LR or show clean pivot: rows = LR_Pair x Effector (top relevant pairs), cols = 3 MaligB states!
    key_combos = [
        ("CD58->CD2", "NK cells"), ("CD58->CD2", "T cells CD8"), ("CD58->CD2", "T cells CD4"),
        ("ICAM1->ITGB2", "NK cells"), ("ICAM1->ITGB2", "Monocytes and Macrophages"),
        ("HLA-DRA->CD4", "T cells CD4"), ("HLA-DRA->CD4", "TFH"),
        ("B2M->KLRD1", "NK cells"),
        ("FCGR3A->MS4A1", "NK cells"), ("FCGR3A->MS4A1", "Monocytes and Macrophages"),
        ("FCGR2A->MS4A1", "Monocytes and Macrophages"),
        ("CD47->SIRPA", "Monocytes and Macrophages"),
    ]
    lr_filt = lr_sub[lr_sub.apply(lambda r: (r["LR_Pair"], r["Effector_Cell"]) in key_combos, axis=1)].copy()
    lr_filt["RowLbl"] = lr_filt["LR_Pair"] + "  [" + lr_filt["Effector_Cell"].str.replace("Monocytes and Macrophages", "Myeloid").str.replace("T cells ", "") + "]"
    piv_lr = lr_filt.pivot_table(index="RowLbl", columns="MaligB_State", values="LR_Score")
    col_ord = ["MaligB_CD58High_LZ", "MaligB_CD58Low_Escape", "MaligB_DarkZone_Prolif"]
    piv_lr = piv_lr[[c for c in col_ord if c in piv_lr.columns]]
    piv_lr.columns = ["Malignant B:\nCD58-High LZ", "Malignant B:\nCD58-Low Escape", "Malignant B:\nDark-Zone Prolif"]
    # Preserve biological ordering
    row_ord = [f"{a}  [{b.replace('Monocytes and Macrophages','Myeloid').replace('T cells ','')}]" for a, b in key_combos]
    piv_lr = piv_lr.reindex([r for r in row_ord if r in piv_lr.index])

    sns.heatmap(piv_lr, ax=axD, cmap="YlGnBu", annot=True, fmt=".2f", annot_kws={"size": 8.4},
                linewidths=0.7, linecolor="white", cbar_kws={"label": "L–R Score  √(mean_L × mean_R)", "shrink": 0.85})
    axD.set_title("D. Anti-CD20 Synapse & Effector Ligand–Receptor Landscape Across Malignant B States\n(CD58→CD2 Collapses in Escape State While FcγR3A/2A→CD20 Target Remains Preserved)",
                  fontsize=10.0, fontweight="bold", pad=10)
    axD.set_xlabel("")
    axD.set_ylabel("")
    axD.tick_params(axis="x", labelsize=9.0)
    axD.tick_params(axis="y", labelsize=8.4)

    # Panel E: Single-Cell NNLS Deconvolved Cell-State Interaction Forest in GOYA (PFS & OS)
    axE = fig.add_subplot(gs[1, 2])
    dec_pfs = dec[dec["Endpoint"] == "PFS"].set_index("Deconv_State")
    dec_os  = dec[dec["Endpoint"] == "OS"].set_index("Deconv_State")
    st_show = [
        ("SC_MaligB_DarkZone_Prolif", "Malig B: Dark-Zone Prolif"),
        ("SC_MaligB_CD58High_LZ", "Malig B: CD58-High LZ"),
        ("SC_Total_MaligB", "Total Malignant B Frac."),
        ("SC_MaligB_CD58Low_Escape", "Malig B: CD58-Low Escape"),
        ("SC_CD58Low_Frac_of_B", "CD58-Low / Total B Ratio"),
        ("SC_Effector_NK_Myeloid", "NK + Myeloid Effectors"),
        ("SC_Monocytes_and_Macrophages", "Monocytes / Macrophages"),
        ("SC_NK_cells", "NK Cells"),
        ("SC_Tregs", "Tregs"),
        ("SC_T_cells_CD4", "CD4+ T Cells"),
        ("SC_T_cells_CD8", "CD8+ T Cells"),
    ][::-1]
    st_show = [(k, lbl) for k, lbl in st_show if k in dec_os.index]
    ye = np.arange(len(st_show))
    axE.axvline(1.0, color="#222222", linestyle="--", lw=1.0)
    for i, (k, lbl) in enumerate(st_show):
        rp = dec_pfs.loc[k]; ro = dec_os.loc[k]
        hi_p = min(rp["CI95_High"], 2.30); hi_o = min(ro["CI95_High"], 2.30)
        axE.errorbar(rp["HR_Interaction"], i + 0.15,
                     xerr=[[rp["HR_Interaction"] - rp["CI95_Low"]], [hi_p - rp["HR_Interaction"]]],
                     fmt="o", color=BLUE, markersize=5.2, elinewidth=1.3, capsize=2.2, label="GOYA PFS" if i == 0 else None)
        axE.errorbar(ro["HR_Interaction"], i - 0.15,
                     xerr=[[ro["HR_Interaction"] - ro["CI95_Low"]], [hi_o - ro["HR_Interaction"]]],
                     fmt="s", color=CRIMSON, markersize=5.0, elinewidth=1.3, capsize=2.2, label="GOYA OS" if i == 0 else None)
        if ro["P_Interaction"] < 0.05 or rp["P_Interaction"] < 0.05:
            p_m = min(ro["P_Interaction"], rp["P_Interaction"])
            axE.text(min(max(hi_p, hi_o) + 0.04, 2.02), i + 0.25 if hi_o > 2.0 else i, f"p={p_m:.3f}", va="center", fontsize=7.6, fontweight="bold")
    axE.set_yticks(ye)
    axE.set_yticklabels([lbl for _, lbl in st_show], fontsize=8.3)
    axE.set_xlim(0.25, 2.48)
    axE.set_xlabel("Deconvolved Fraction × Treatment HR\n← Favors G-CHOP | Favors R-CHOP →", fontsize=8.6)
    axE.set_title("E. Single-Cell Nu-SVR Deconvolution in GOYA\n(Cell-State Interaction With G-CHOP vs R-CHOP)", fontsize=9.8, fontweight="bold")
    axE.legend(loc="lower right", fontsize=7.8, frameon=True)
    axE.grid(axis="x", alpha=0.22)

    fig.savefig(PUB / "Figure4_SingleCell_Mechanism_and_GOYA_Deconv.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(PUB / "Figure4_SingleCell_Mechanism_and_GOYA_Deconv.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {PUB / 'Figure4_SingleCell_Mechanism_and_GOYA_Deconv.png'} & .pdf")


if __name__ == "__main__":
    main()
