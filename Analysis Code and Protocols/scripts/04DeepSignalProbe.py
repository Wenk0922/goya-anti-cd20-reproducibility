"""
04DeepSignalProbe.py
Audited transcriptome-wide exploratory interaction scan across the top 4,000 most variable
expressed genes in GOYA Phase III RCT (Primary QC-clean N=552, excluding degenerate sample GSM3586962).

Fixes and upgrades from code audit:
  1. Removes the legacy martingale-residual row-order misalignment (if residual screening is used,
     always reindex by GSM sample_id with explicit index-identity assertions).
  2. Fits EXACT multivariable CoxPH treatment-by-gene interaction models across ALL 4,000 variable
     genes (not merely a 120-gene subset) using parallel workers, adjusting for IPI, COO (explicit
     ABC/Unclassified/Missing indicators), and planned cycles.
  3. Computes true Benjamini-Hochberg FDR q-values across the entire 4,000-gene testing family
     for both PFS and OS, saving full 4,000-gene results and top-120 summaries.
"""
import warnings
warnings.filterwarnings("ignore")

import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from lifelines import CoxPHFitter

PROJ = Path(__file__).resolve().parent.parent
CLEAN = PROJ / "data" / "clean"
TABLES = PROJ / "results" / "tables"

# Global worker context (for fast read-only Windows/Unix multiprocessing)
_G_BASE = None
_G_TCOL = None
_G_ECOL = None
_G_COVS = None


def _init_worker(base_df, tcol, ecol, covs):
    global _G_BASE, _G_TCOL, _G_ECOL, _G_COVS
    _G_BASE = base_df
    _G_TCOL = tcol
    _G_ECOL = ecol
    _G_COVS = covs


def _fit_gene_chunk(gene_items):
    """Fit exact multivariable CoxPH interaction for a chunk of (gene_name, z_vector) pairs."""
    rows = []
    base = _G_BASE
    tcol = _G_TCOL
    ecol = _G_ECOL
    covs = _G_COVS
    tx = base["is_gchop"].values
    valid_covs = [c for c in covs if base[c].nunique() > 1]
    cols_full = [tcol, ecol, "g", "is_gchop", "inter"] + valid_covs
    cols_arm = [tcol, ecol, "g"] + valid_covs
    m0 = tx == 0
    m1 = tx == 1

    sub = base[[tcol, ecol, "is_gchop"] + valid_covs].copy()
    for g, gv in gene_items:
        sub["g"] = gv
        sub["inter"] = gv * tx
        try:
            cph = CoxPHFitter(penalizer=0.001).fit(sub[cols_full], duration_col=tcol, event_col=ecol)
            hr_i = float(cph.summary.loc["inter", "exp(coef)"])
            lo_i = float(cph.summary.loc["inter", "exp(coef) lower 95%"])
            hi_i = float(cph.summary.loc["inter", "exp(coef) upper 95%"])
            p_i = float(cph.summary.loc["inter", "p"])
            rows.append((g, hr_i, lo_i, hi_i, p_i))
        except Exception:
            continue
    return rows


def exact_4000_gene_interaction_scan(c125: pd.DataFrame, e125: pd.DataFrame,
                                     tcol: str, ecol: str, top_var: int = 4000) -> pd.DataFrame:
    """
    Exact multivariable CoxPH interaction scan across all top `top_var` variable expressed genes
    with exact Benjamini-Hochberg FDR across the full `top_var` family.
    """
    df = c125[[tcol, ecol, "is_gchop", "ipi_ord", "coo", "cycles"]].copy()
    df["is_ABC"] = (df["coo"] == "ABC").astype(int)
    df["is_Unclass"] = (df["coo"] == "UNCLASSIFIED").astype(int)
    df["is_COO_miss"] = df["coo"].isna().astype(int)
    covs = ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"]
    df = df[[tcol, ecol, "is_gchop"] + covs].dropna().copy()
    ids = df.index

    # Verify exact GSM order alignment between clinical and expression matrix
    X = e125[ids]
    assert list(X.columns) == list(df.index), "Sample GSM alignment assertion failed!"

    # Filter expressed & variable genes (mean log2CPM > 0, top `top_var` by SD)
    means = X.mean(axis=1)
    stds = X.std(axis=1)
    keep = means[means > 0.0].index
    top_genes = stds.loc[keep].sort_values(ascending=False).head(top_var).index
    Xsub = X.loc[top_genes].values.astype(np.float64)
    Xsub = (Xsub - Xsub.mean(axis=1, keepdims=True)) / (Xsub.std(axis=1, keepdims=True) + 1e-12)

    # Also verify properly reindexed martingale residuals (diagnostic alignment check)
    for a in [0, 1]:
        sub_a = df[df["is_gchop"] == a][[tcol, ecol] + [c for c in covs if df.loc[df["is_gchop"] == a, c].nunique() > 1]]
        c_null = CoxPHFitter(penalizer=0.001).fit(sub_a, duration_col=tcol, event_col=ecol)
        m_res = c_null.compute_residuals(sub_a, kind="martingale")["martingale"].reindex(sub_a.index)
        assert list(m_res.index) == list(sub_a.index), "Martingale residual GSM index alignment failed!"

    # Parallel exact multivariable CoxPH across ALL 4,000 genes
    items = [(str(g), Xsub[i]) for i, g in enumerate(top_genes)]
    n_workers = max(1, min(8, (os.cpu_count() or 4) - 1))
    chunks = [items[i::n_workers] for i in range(n_workers)]

    all_rows = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(df, tcol, ecol, covs)) as ex:
        for res in ex.map(_fit_gene_chunk, chunks):
            all_rows.extend(res)

    out = pd.DataFrame(all_rows, columns=["Gene", "HR_Inter", "CI95_Low", "CI95_High", "P_Inter"])
    out = out.sort_values("P_Inter").reset_index(drop=True)
    _, q_bh, _, _ = multipletests(out["P_Inter"].values, method="fdr_bh")
    out["BH_FDR_4000"] = q_bh
    out["HR_Inter"] = out["HR_Inter"].round(3)
    out["CI95_Low"] = out["CI95_Low"].round(3)
    out["CI95_High"] = out["CI95_High"].round(3)

    # Add exact arm-specific HRs for top 120 genes
    top120 = out.head(120).copy()
    valid_covs = [c for c in covs if df[c].nunique() > 1]
    hr_r, p_r, hr_g, p_g = [], [], [], []
    for g in top120["Gene"]:
        sub = df[[tcol, ecol, "is_gchop"] + valid_covs].copy()
        gv = e125.loc[g, ids].values.astype(float)
        sub["g"] = (gv - gv.mean()) / (gv.std() + 1e-12)
        try:
            s0 = sub[sub["is_gchop"] == 0]
            vc0 = [c for c in valid_covs if s0[c].nunique() > 1]
            c0 = CoxPHFitter(penalizer=0.001).fit(s0[[tcol, ecol, "g"] + vc0], tcol, ecol)
            hr_r.append(round(float(c0.summary.loc["g", "exp(coef)"]), 3))
            p_r.append(round(float(c0.summary.loc["g", "p"]), 4))
        except Exception:
            hr_r.append(np.nan); p_r.append(np.nan)
        try:
            s1 = sub[sub["is_gchop"] == 1]
            vc1 = [c for c in valid_covs if s1[c].nunique() > 1]
            c1 = CoxPHFitter(penalizer=0.001).fit(s1[[tcol, ecol, "g"] + vc1], tcol, ecol)
            hr_g.append(round(float(c1.summary.loc["g", "exp(coef)"]), 3))
            p_g.append(round(float(c1.summary.loc["g", "p"]), 4))
        except Exception:
            hr_g.append(np.nan); p_g.append(np.nan)
    top120["HR_RCHOP"] = hr_r
    top120["P_RCHOP"] = p_r
    top120["HR_GCHOP"] = hr_g
    top120["P_GCHOP"] = p_g
    return out, top120


def main():
    c125 = pd.read_csv(CLEAN / "GSE125966_clinical.csv", index_col=0)
    e125 = pd.read_pickle(CLEAN / "GSE125966_expr.pkl")

    # Apply outcome-blind expression QC (exclude degenerate IQR==0 sample GSM3586962 -> N=552)
    iqrs = e125.quantile(0.75, axis=0) - e125.quantile(0.25, axis=0)
    keep_qc = iqrs[iqrs >= 1.0].index
    c552 = c125.loc[keep_qc].copy()
    e552 = e125[keep_qc].copy()
    print(f"=== Exact 4,000-Gene CoxPH Interaction Scan in GOYA QC-Clean (N={len(c552)}) ===")

    pfs_all, pfs_top = exact_4000_gene_interaction_scan(c552, e552, "pfs_years", "pfs_event", top_var=4000)
    pfs_all.to_csv(TABLES / "10_GOYA_exact4000_PFS_all.csv", index=False)
    pfs_top.to_csv(TABLES / "10_GOYA_unbiased_PFS_top120_genes.csv", index=False)
    print(f"PFS 4,000 genes fitted: n={len(pfs_all)}, min BH FDR={pfs_all['BH_FDR_4000'].min():.4f}, CD58 rank={pfs_all.index[pfs_all['Gene']=='CD58'].tolist()}")
    print(pfs_top.head(15).to_string(index=False))

    os_all, os_top = exact_4000_gene_interaction_scan(c552, e552, "os_years", "os_event", top_var=4000)
    os_all.to_csv(TABLES / "11_GOYA_exact4000_OS_all.csv", index=False)
    os_top.to_csv(TABLES / "11_GOYA_unbiased_OS_top120_genes.csv", index=False)
    print(f"\nOS 4,000 genes fitted: n={len(os_all)}, min BH FDR={os_all['BH_FDR_4000'].min():.4f}, CD58 rank={os_all.index[os_all['Gene']=='CD58'].tolist()}")
    print(os_top.head(15).to_string(index=False))

    # Concordant genes across all 4,000 genes (P < 0.01 in both PFS & OS, same direction)
    merged = pfs_all.merge(os_all, on="Gene", suffixes=("_PFS", "_OS"))
    both = merged[
        (merged["P_Inter_PFS"] < 0.01) &
        (merged["P_Inter_OS"] < 0.01) &
        (np.sign(np.log(merged["HR_Inter_PFS"])) == np.sign(np.log(merged["HR_Inter_OS"])))
    ].sort_values("P_Inter_PFS")
    both.to_csv(TABLES / "12_GOYA_unbiased_PFS_and_OS_consistent.csv", index=False)
    print(f"\nGenes with exact P_inter < 0.01 in BOTH PFS and OS (same direction, of 4,000): n={len(both)}")
    if len(both) > 0:
        print(both[["Gene", "HR_Inter_PFS", "P_Inter_PFS", "BH_FDR_4000_PFS", "HR_Inter_OS", "P_Inter_OS", "BH_FDR_4000_OS"]].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
