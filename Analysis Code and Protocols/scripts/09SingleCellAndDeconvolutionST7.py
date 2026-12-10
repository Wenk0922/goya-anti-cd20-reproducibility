"""
09SingleCellAndDeconvolutionST7.py
ST7: Audited single-cell transcriptomic context in GSE182434
(Steen et al. Cancer Cell 2021: 14,368 DLBCL cells from 4 donors + 1,663 Tonsil B cells from 1 reference donor).

Key methodological fixes:
  1. Reports donor-level (pseudobulk) expression, library depth (median UMI & genes/cell),
     detection rate (% non-zero), and leave-one-donor-out consistency (4 DLBCL donors;
     1 Tonsil donor explicitly marked as single-donor descriptive reference).
  2. Eliminates circular CD58==0 ligand-receptor zero-scoring and removes direct L-R arrows
     for FCGR3A/FCGR2A vs MS4A1; instead outputs donor-stratified autologous target & effector
     co-expression explicitly distinguishing direct synapse pairs from antibody-bridged targets.
"""
import warnings
warnings.filterwarnings("ignore")

import gzip
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

PROJ = Path(__file__).resolve().parent.parent
RAW = PROJ / "data" / "raw"
CLEAN = PROJ / "data" / "clean"
TABLES = PROJ / "results" / "tables"

KEY_GENES = [
    "CD58", "MS4A1", "CD19", "CD79A", "FCGR2B", "EZH2", "MKI67", "TOP2A", "MYC", "BCL6", "BCL2",
    "HLA-DRA", "HLA-DRB1", "CD74", "CIITA", "B2M", "HLA-A",
    "CD2", "CD3D", "CD8A", "CD4", "FOXP3", "PDCD1", "CXCL13",
    "NKG7", "PRF1", "GZMB", "GNLY", "FCGR3A", "KLRK1", "KLRC1",
    "C1QA", "C1QB", "C1QC", "CSF1R", "CD68", "CD163", "FCGR2A", "FCGR1A",
    "CD47", "SIRPA", "CD24", "SIGLEC10", "CD274", "CTSB", "CTSD", "LAMP1", "ICAM1", "ITGB2", "ITGAL"
]


def load_sc_fast(gz_path: Path, keep_cell_set: set[str]):
    t0 = time.time()
    genes, rows = [], []
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        col_cells = hdr[1:]
        keep_idx = [i for i, c in enumerate(col_cells) if c in keep_cell_set]
        kept_cells = [col_cells[i] for i in keep_idx]
        keep_idx_np = np.array(keep_idx, dtype=np.int64)
        print(f"  Streaming {len(kept_cells)}/{len(col_cells)} target cells from {gz_path.name}...")
        for ln_i, line in enumerate(f):
            tab = line.find("\t")
            g = line[:tab]
            vals = np.fromstring(line[tab + 1:], dtype=np.float32, sep="\t")
            sub = vals[keep_idx_np]
            if np.count_nonzero(sub) >= 15 or g in KEY_GENES:
                genes.append(g)
                rows.append(sub)
            if (ln_i + 1) % 5000 == 0:
                print(f"    processed {ln_i+1} genes ({len(genes)} kept) in {time.time()-t0:.1f}s")
    df = pd.DataFrame(np.vstack(rows), index=genes, columns=kept_cells, dtype=np.float32)
    print(f"  Loaded compact scRNA matrix: {df.shape[0]} genes x {df.shape[1]} cells in {time.time()-t0:.1f}s")
    return df


def pseudobulk_log2cpm(counts_sub: pd.DataFrame) -> pd.Series:
    summed = counts_sub.sum(axis=1).astype(np.float64)
    tot = max(float(summed.sum()), 1.0)
    return np.log2((summed / tot) * 1e6 + 1.0)


def main():
    print("=== 1. Fast Streaming Load of GSE182434 (4 DLBCL Donors + 1 Tonsil Reference Donor) ===")
    ann = pd.read_csv(RAW / "GSE182434_cell_annotation.txt.gz", sep="\t").set_index("ID")
    keep_mask = (ann["Tissue"] == "DLBCL") | ((ann["Tissue"] == "Tonsil") & (ann["CellType"] == "B cells"))
    ann_keep = ann.loc[keep_mask].copy()

    counts = load_sc_fast(RAW / "GSE182434_raw_count_matrix.txt.gz", set(ann_keep.index))
    ann_keep = ann_keep.loc[counts.columns].copy()

    # Compute per-cell library depth (total UMIs & detected genes)
    ann_keep["total_umi"] = counts.sum(axis=0).values
    ann_keep["n_genes_det"] = (counts > 0).sum(axis=0).values

    dlbcl_ids = ann_keep[ann_keep["Tissue"] == "DLBCL"].index
    tonsil_b_ids = ann_keep[ann_keep["Tissue"] == "Tonsil"].index

    ann_dl = ann_keep.loc[dlbcl_ids].copy()
    c_dl = counts[dlbcl_ids]
    norm_dl = np.log1p(c_dl.div(np.maximum(c_dl.sum(axis=0).values, 1.0), axis=1) * 1e4)

    ann_tb = ann_keep.loc[tonsil_b_ids].copy()
    c_tb = counts[tonsil_b_ids]
    norm_tb = np.log1p(c_tb.div(np.maximum(c_tb.sum(axis=0).values, 1.0), axis=1) * 1e4)
    print(f"  DLBCL cells={len(dlbcl_ids)} ({ann_dl['Patient'].nunique()} donors), Tonsil normal B={len(tonsil_b_ids)} ({ann_tb['Patient'].nunique()} reference donor)")

    ann_dl["FineGroup"] = np.where(
        ann_dl["CellType"] == "B cells",
        np.where(ann_dl["TumorNormal"] == "Tumor", "Malignant_B", "Normal_B_in_DLBCL"),
        ann_dl["CellType"]
    )
    malig_ids = ann_dl[ann_dl["FineGroup"] == "Malignant_B"].index
    normb_ids = ann_dl[ann_dl["FineGroup"] == "Normal_B_in_DLBCL"].index

    # =========================================================================
    # 2. DONOR-LEVEL PSEUDOBULK, LIBRARY DEPTH & DETECTION RATE AUDIT
    # =========================================================================
    print("\n=== 2. Donor-Level Pseudobulk & Sequencing Depth Audit ===")
    pb_rows = []
    pb_genes = ["CD58", "MS4A1", "FCGR2B", "EZH2", "MKI67", "TOP2A", "MYC",
                "HLA-DRA", "HLA-DRB1", "CD74", "CIITA", "B2M", "CD47",
                "CD2", "FCGR3A", "FCGR2A", "C1QA", "SIRPA", "NKG7", "PRF1"]
    for pt in sorted(ann_dl["Patient"].unique()):
        coo_p = ann_dl.loc[ann_dl["Patient"] == pt, "COO"].mode()[0]
        for grp in ["Malignant_B", "NK cells", "Monocytes and Macrophages", "T cells CD8", "T cells CD4", "Tregs", "TFH"]:
            ids_pg = ann_dl[(ann_dl["Patient"] == pt) & (ann_dl["FineGroup"] == grp)].index
            if len(ids_pg) == 0:
                continue
            pb = pseudobulk_log2cpm(c_dl[ids_pg])
            rec = {
                "Donor": pt, "Tissue": "DLBCL", "COO": coo_p, "Cell_Group": grp,
                "N_Cells": len(ids_pg),
                "Median_UMI": round(float(ann_dl.loc[ids_pg, "total_umi"].median()), 1),
                "Median_Genes": round(float(ann_dl.loc[ids_pg, "n_genes_det"].median()), 1),
            }
            for g in pb_genes:
                if g in pb.index:
                    rec[f"{g}_PB_log2CPM"] = round(float(pb.loc[g]), 3)
                    rec[f"{g}_PctPos"] = round(float(100.0 * (norm_dl.loc[g, ids_pg].values > 0).mean()), 1)
            pb_rows.append(rec)

    # Single Tonsil normal-B reference donor (explicitly labeled descriptive reference)
    pb_tb = pseudobulk_log2cpm(c_tb)
    rec_tb = {
        "Donor": f"{ann_tb['Patient'].iloc[0]} (Single_Ref)", "Tissue": "Tonsil_Ref", "COO": "Normal_B",
        "Cell_Group": "Tonsil_Normal_B", "N_Cells": len(tonsil_b_ids),
        "Median_UMI": round(float(ann_tb["total_umi"].median()), 1),
        "Median_Genes": round(float(ann_tb["n_genes_det"].median()), 1),
    }
    for g in pb_genes:
        if g in pb_tb.index:
            rec_tb[f"{g}_PB_log2CPM"] = round(float(pb_tb.loc[g]), 3)
            rec_tb[f"{g}_PctPos"] = round(float(100.0 * (norm_tb.loc[g].values > 0).mean()), 1)
    pb_rows.append(rec_tb)

    pb_df = pd.DataFrame(pb_rows)
    pb_df.to_csv(TABLES / "ST7_scRNA_donor_pseudobulk.csv", index=False)
    print(pb_df[pb_df["Cell_Group"].isin(["Malignant_B", "Tonsil_Normal_B"])][
        ["Donor", "COO", "N_Cells", "Median_UMI", "CD58_PB_log2CPM", "CD58_PctPos", "MS4A1_PB_log2CPM", "HLA-DRA_PB_log2CPM", "MKI67_PB_log2CPM"]
    ].to_string(index=False))

    # Per-patient malignant B heterogeneity table (with depth & pseudobulk!)
    pt_rows = []
    for pt in sorted(ann_dl["Patient"].unique()):
        ids_p = ann_dl[(ann_dl["FineGroup"] == "Malignant_B") & (ann_dl["Patient"] == pt)].index
        if len(ids_p) == 0:
            continue
        pb_p = pseudobulk_log2cpm(c_dl[ids_p])
        rec = {
            "Patient": pt,
            "COO": ann_dl.loc[ids_p, "COO"].mode()[0],
            "N_MaligB": len(ids_p),
            "Median_UMI": round(float(ann_dl.loc[ids_p, "total_umi"].median()), 1),
            "Median_Genes": round(float(ann_dl.loc[ids_p, "n_genes_det"].median()), 1),
        }
        for g in ["CD58", "EZH2", "MKI67", "HLA-DRA", "B2M", "MS4A1", "FCGR2B"]:
            if g in norm_dl.index:
                v = norm_dl.loc[g, ids_p].values
                rec[f"{g}_Mean"] = round(float(v.mean()), 3)
                rec[f"{g}_PctPos"] = round(float(100.0 * (v > 0).mean()), 1)
                rec[f"{g}_PB_log2CPM"] = round(float(pb_p.loc[g]), 3)
        pt_rows.append(rec)
    pd.DataFrame(pt_rows).to_csv(TABLES / "ST7_scRNA_patient_maligB_heterogeneity.csv", index=False)

    # Malignant B intrinsic summary (cell-level + donor-pseudobulk range & leave-one-donor-out)
    intr_rows = []
    donors = sorted(ann_dl["Patient"].unique())
    for g in ["CD58", "MS4A1", "FCGR2B", "EZH2", "MKI67", "TOP2A", "MYC", "HLA-DRA", "HLA-DRB1", "CD74", "CIITA", "B2M", "BCL2", "CD47", "LAMP1"]:
        if g not in norm_dl.index:
            continue
        vm = norm_dl.loc[g, malig_ids].values
        vn = norm_dl.loc[g, normb_ids].values
        vt = norm_tb.loc[g].values if g in norm_tb.index else np.array([np.nan])
        donor_pbs = [float(pseudobulk_log2cpm(c_dl[ann_dl[(ann_dl["FineGroup"] == "Malignant_B") & (ann_dl["Patient"] == d)].index]).loc[g])
                     for d in donors if len(ann_dl[(ann_dl["FineGroup"] == "Malignant_B") & (ann_dl["Patient"] == d)]) > 0]
        donor_pcts = [float(100 * (norm_dl.loc[g, ann_dl[(ann_dl["FineGroup"] == "Malignant_B") & (ann_dl["Patient"] == d)].index].values > 0).mean())
                      for d in donors if len(ann_dl[(ann_dl["FineGroup"] == "Malignant_B") & (ann_dl["Patient"] == d)]) > 0]
        # Leave-one-donor-out range of malignant B mean
        lodo_means = []
        for drop_d in donors:
            sub_ids = ann_dl[(ann_dl["FineGroup"] == "Malignant_B") & (ann_dl["Patient"] != drop_d)].index
            lodo_means.append(float(norm_dl.loc[g, sub_ids].mean()))
        intr_rows.append({
            "Gene": g,
            "MaligB_CellMean": round(float(vm.mean()), 3),
            "MaligB_PctPos": round(float(100 * (vm > 0).mean()), 1),
            "Donor_PB_Min": round(min(donor_pbs), 2),
            "Donor_PB_Max": round(max(donor_pbs), 2),
            "Donor_PctPos_Min": round(min(donor_pcts), 1),
            "Donor_PctPos_Max": round(max(donor_pcts), 1),
            "LODO_Mean_Min": round(min(lodo_means), 3),
            "LODO_Mean_Max": round(max(lodo_means), 3),
            "NormB_inDLBCL_PctPos": round(float(100 * (vn > 0).mean()), 1),
            "SingleTonsilRef_PctPos": round(float(100 * (vt > 0).mean()), 1),
        })
    pd.DataFrame(intr_rows).to_csv(TABLES / "ST7_scRNA_malignant_B_intrinsic_expression.csv", index=False)

    # =========================================================================
    # 3. DONOR-STRATIFIED TARGET & EFFECTOR CO-EXPRESSION (NON-CIRCULAR!)
    # =========================================================================
    print("\n=== 3. Donor-Stratified Autologous Malignant-B Target & Effector Co-Expression ===")
    # Strictly distinguish direct cell-cell pairs vs antibody-bridged target-effector transcripts!
    coexpr_specs = [
        ("CD58", "CD2", "Direct_CellCell_Synapse", "Costimulatory CD58-CD2 adhesion/activation"),
        ("ICAM1", "ITGAL", "Direct_CellCell_Synapse", "ICAM1-LFA1 synapse adhesion"),
        ("HLA-DRA", "CD4", "Direct_CellCell_AntigenPres", "MHC-II antigen presentation"),
        ("CD47", "SIRPA", "Direct_CellCell_Checkpoint", "Phagocytic CD47-SIRPA checkpoint"),
        ("MS4A1", "FCGR3A", "Antibody_Bridged_CoExpression", "CD20 target & FcgammaRIIIa (requires anti-CD20 Fab/Fc bridge; not direct L-R)"),
        ("MS4A1", "FCGR2A", "Antibody_Bridged_CoExpression", "CD20 target & FcgammaRIIa (requires anti-CD20 Fab/Fc bridge; not direct L-R)"),
        ("MS4A1", "C1QA", "Antibody_Bridged_CoExpression", "CD20 target & classical complement C1q (antibody-dependent)"),
    ]
    eff_groups = ["NK cells", "Monocytes and Macrophages", "T cells CD8", "T cells CD4"]
    co_rows = []
    for pt in donors:
        mb_ids_p = ann_dl[(ann_dl["Patient"] == pt) & (ann_dl["FineGroup"] == "Malignant_B")].index
        if len(mb_ids_p) < 10:
            continue
        coo_p = ann_dl.loc[mb_ids_p, "COO"].mode()[0]
        pb_mb = pseudobulk_log2cpm(c_dl[mb_ids_p])
        for b_gene, e_gene, mech, note in coexpr_specs:
            if b_gene not in norm_dl.index or e_gene not in norm_dl.index:
                continue
            b_pb = float(pb_mb.loc[b_gene])
            b_pct = float(100 * (norm_dl.loc[b_gene, mb_ids_p].values > 0).mean())
            for eg in eff_groups:
                e_ids_p = ann_dl[(ann_dl["Patient"] == pt) & (ann_dl["FineGroup"] == eg)].index
                if len(e_ids_p) < 5:
                    continue
                pb_eg = pseudobulk_log2cpm(c_dl[e_ids_p])
                e_pb = float(pb_eg.loc[e_gene])
                e_pct = float(100 * (norm_dl.loc[e_gene, e_ids_p].values > 0).mean())
                geom_pb = float(np.sqrt(max(b_pb, 0.0) * max(e_pb, 0.0)))
                co_rows.append({
                    "Donor": pt, "COO": coo_p, "N_MaligB": len(mb_ids_p),
                    "Effector_Population": eg, "N_Effector": len(e_ids_p),
                    "Pair_Label": f"{b_gene} (B) | {e_gene} (Eff)",
                    "MaligB_Gene": b_gene, "Effector_Gene": e_gene,
                    "Mechanism_Class": mech, "Note": note,
                    "MaligB_PB_log2CPM": round(b_pb, 3),
                    "MaligB_PctPos": round(b_pct, 1),
                    "Effector_PB_log2CPM": round(e_pb, 3),
                    "Effector_PctPos": round(e_pct, 1),
                    "Donor_CoExpr_Index": round(geom_pb, 3),
                })
    co_df = pd.DataFrame(co_rows)
    co_df.to_csv(TABLES / "ST7_scRNA_donor_target_effector_coexpr.csv", index=False)
    print(co_df[co_df["Pair_Label"].isin(["CD58 (B) | CD2 (Eff)", "MS4A1 (B) | FCGR3A (Eff)", "MS4A1 (B) | FCGR2A (Eff)"]) &
                co_df["Effector_Population"].isin(["NK cells", "Monocytes and Macrophages", "T cells CD8"])][
        ["Donor", "Effector_Population", "Pair_Label", "MaligB_PB_log2CPM", "Effector_PB_log2CPM", "Donor_CoExpr_Index"]
    ].to_string(index=False))

    # =========================================================================
    # 4. CELL-STATE REFERENCE MATRIX FOR DECONVOLUTION + 2D t-SNE
    # =========================================================================
    mb_expr = norm_dl[malig_ids]
    dz_score = mb_expr.loc[[g for g in ["MKI67", "TOP2A", "CDK1", "CCNB1", "AURKB", "EZH2", "MYC"] if g in mb_expr.index]].mean(axis=0)
    cd58_val = mb_expr.loc["CD58"]
    dz_cut = dz_score.quantile(0.75)
    mb_state = np.where(
        dz_score >= dz_cut, "MaligB_DarkZone_Prolif",
        np.where(cd58_val <= 0, "MaligB_NonProlif_CD58Zero", "MaligB_NonProlif_CD58Pos")
    )
    ann_dl["DetailedState"] = ann_dl["FineGroup"].copy()
    ann_dl.loc[malig_ids, "DetailedState"] = mb_state

    lin_rows = []
    for st in ann_dl["DetailedState"].unique():
        ids_s = ann_dl[ann_dl["DetailedState"] == st].index
        if len(ids_s) < 20:
            continue
        for g in KEY_GENES:
            if g not in norm_dl.index:
                continue
            v = norm_dl.loc[g, ids_s].values
            lin_rows.append({
                "State": st, "N_Cells": len(ids_s), "Gene": g,
                "Mean_Expr": round(float(v.mean()), 4),
                "Pct_Pos": round(float(100 * (v > 0).mean()), 1),
            })
    pd.DataFrame(lin_rows).to_csv(TABLES / "ST7_scRNA_state_marker_dotplot.csv", index=False)

    # Save donor-specific count sums per FineGroup for leave-one-donor-out deconvolution calibration
    cal_rows = []
    for pt in donors:
        for st in ann_dl["DetailedState"].unique():
            ids_ps = ann_dl[(ann_dl["Patient"] == pt) & (ann_dl["DetailedState"] == st)].index
            if len(ids_ps) < 5:
                continue
            for g in KEY_GENES:
                if g in norm_dl.index:
                    cal_rows.append({"Donor": pt, "State": st, "N_Cells": len(ids_ps), "Gene": g,
                                     "Mean_Expr": float(norm_dl.loc[g, ids_ps].mean())})
    pd.DataFrame(cal_rows).to_csv(CLEAN / "gse182434_donor_state_means.csv", index=False)

    # Only recompute t-SNE if missing (keeps runtime fast while staying deterministic)
    tsne_path = CLEAN / "gse182434_dlbcl_tsne.csv"
    if not tsne_path.exists():
        g_mean = norm_dl.mean(axis=1)
        g_var = norm_dl.var(axis=1)
        hvg = g_var[g_mean > 0.05].sort_values(ascending=False).head(1500).index
        X_pca = PCA(n_components=25, random_state=42).fit_transform(norm_dl.loc[hvg].T.values)
        X_tsne = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto", max_iter=500, n_jobs=-1).fit_transform(X_pca)
        emb = ann_dl[["Patient", "COO", "CellType", "TumorNormal", "FineGroup", "DetailedState"]].copy()
        emb["TSNE1"] = X_tsne[:, 0]
        emb["TSNE2"] = X_tsne[:, 1]
        for g in ["CD58", "EZH2", "MKI67", "HLA-DRA", "NKG7", "C1QA", "CD3D", "MS4A1", "FCGR2B"]:
            if g in norm_dl.index:
                emb[f"expr_{g}"] = norm_dl.loc[g, emb.index].values
        emb.to_csv(tsne_path)
    else:
        print(f"  Reusing existing deterministic t-SNE embedding: {tsne_path.name}")

    print("[ST7 PART 1 COMPLETE] Saved donor pseudobulk, target-effector co-expression, and reference matrices.")


if __name__ == "__main__":
    main()
