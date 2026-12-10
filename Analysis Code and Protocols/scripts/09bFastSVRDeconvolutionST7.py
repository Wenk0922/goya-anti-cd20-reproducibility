"""
09bFastSVRDeconvolutionST7.py
CIBERSORT-style Nu-SVR single-cell deconvolution of GSE182434 into GOYA (Primary QC-clean N=552)
with:
  1. Leave-one-donor-out synthetic pseudobulk calibration benchmark across the 4 DLBCL donors
  2. Exact Benjamini-Hochberg FDR q-values across all 12 tested deconvolved states per endpoint
  3. Consistent M1 covariates (IPI, explicit COO categories, planned cycles) and transparent
     reporting of sparse NK fraction (~0.1%) vs myeloid-dominated combined effector fraction (~21.7%).
"""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.svm import NuSVR
from statsmodels.stats.multitest import multipletests
from lifelines import CoxPHFitter

PROJ = Path(__file__).resolve().parent.parent
CLEAN = PROJ / "data" / "clean"
TABLES = PROJ / "results" / "tables"


def run_nusvr_matrix(S: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """CIBERSORT-style linear Nu-SVR selecting nu in {0.25, 0.5, 0.75} by lowest RMSE."""
    S_z = (S - S.mean(axis=0, keepdims=True)) / (S.std(axis=0, keepdims=True) + 1e-12)
    Y_z = (Y - Y.mean(axis=0, keepdims=True)) / (Y.std(axis=0, keepdims=True) + 1e-12)
    n_samples = Y_z.shape[1]
    n_states = S_z.shape[1]
    fracs = np.zeros((n_samples, n_states))
    for j in range(n_samples):
        best_rmse = np.inf
        best_w = None
        for nu in (0.25, 0.5, 0.75):
            svr = NuSVR(kernel="linear", nu=nu, C=1.0)
            svr.fit(S_z, Y_z[:, j])
            w = np.maximum(svr.coef_.ravel(), 0.0)
            w_norm = w / w.sum() if w.sum() > 0 else np.ones(n_states) / n_states
            rmse = float(np.sqrt(np.mean((Y_z[:, j] - S_z @ w_norm) ** 2)))
            if rmse < best_rmse:
                best_rmse = rmse
                best_w = w_norm
        fracs[j] = best_w
    return fracs


def run_lodo_pseudobulk_calibration(states: list[str], common_g: list[str]):
    """Leave-one-donor-out synthetic mixture calibration benchmark across 4 DLBCL donors."""
    cal_path = CLEAN / "gse182434_donor_state_means.csv"
    if not cal_path.exists():
        return
    df_c = pd.read_csv(cal_path)
    donors = sorted(df_c["Donor"].unique())
    rng = np.random.default_rng(2026)

    all_true, all_est = [], []
    for hold_d in donors:
        # Build reference S from the OTHER 3 donors
        tr = df_c[df_c["Donor"] != hold_d].groupby(["Gene", "State"])["Mean_Expr"].mean().unstack("State")
        tr = tr.reindex(index=common_g, columns=states).fillna(0.0)
        # Build held-out donor profiles (falling back to global mean if a rare cell type absent in that donor)
        te = df_c[df_c["Donor"] == hold_d].groupby(["Gene", "State"])["Mean_Expr"].mean().unstack("State")
        te = te.reindex(index=common_g, columns=states).fillna(tr)
        # Simulate 25 Dirichlet mixtures per held-out donor
        W_true = rng.dirichlet(np.ones(len(states)), size=25)
        Y_sim = te.values @ W_true.T
        W_est = run_nusvr_matrix(tr.values, Y_sim)
        all_true.append(W_true)
        all_est.append(W_est)

    T = np.vstack(all_true)
    E = np.vstack(all_est)
    cal_rows = []
    for i, st in enumerate(states):
        r, p = stats.pearsonr(T[:, i], E[:, i])
        mae = float(np.mean(np.abs(T[:, i] - E[:, i])))
        cal_rows.append({"State": st, "LODO_Pearson_r": round(float(r), 3), "LODO_P": p, "LODO_MAE": round(mae, 3)})
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(TABLES / "ST7_scRNA_deconv_pseudobulk_calibration.csv", index=False)
    print("\n--- Leave-One-Donor-Out Synthetic Pseudobulk Deconvolution Calibration (100 mixtures) ---")
    print(cal_df.to_string(index=False))


def main():
    dot = pd.read_csv(TABLES / "ST7_scRNA_state_marker_dotplot.csv")
    e125 = pd.read_pickle(CLEAN / "GSE125966_expr.pkl")
    goya_qc = pd.read_csv(CLEAN / "GSE125966_goya_scored_qc552.csv", index_col=0)

    states = [
        "MaligB_DarkZone_Prolif", "MaligB_NonProlif_CD58Zero", "MaligB_NonProlif_CD58Pos",
        "NK cells", "Monocytes and Macrophages", "T cells CD8", "T cells CD4", "Tregs", "TFH"
    ]
    piv = dot.pivot_table(index="Gene", columns="State", values="Mean_Expr").reindex(columns=states).dropna()
    common_g = [g for g in piv.index if g in e125.index]
    S = piv.loc[common_g].values

    run_lodo_pseudobulk_calibration(states, common_g)

    # Deconvolve QC-clean GOYA N=552
    e552 = e125[goya_qc.index]
    Y = e552.loc[common_g].values
    fracs = run_nusvr_matrix(S, Y)

    col_names = [f"SC_{s.replace(' ', '_')}" for s in states]
    deconv_df = pd.DataFrame(fracs, index=e552.columns, columns=col_names)
    deconv_df["SC_Total_MaligB"] = (
        deconv_df["SC_MaligB_DarkZone_Prolif"]
        + deconv_df["SC_MaligB_NonProlif_CD58Zero"]
        + deconv_df["SC_MaligB_NonProlif_CD58Pos"]
    )
    deconv_df["SC_Effector_NK_Myeloid"] = deconv_df["SC_NK_cells"] + deconv_df["SC_Monocytes_and_Macrophages"]
    deconv_df["SC_CD58Zero_Frac_of_B"] = deconv_df["SC_MaligB_NonProlif_CD58Zero"] / np.maximum(deconv_df["SC_Total_MaligB"], 0.02)
    deconv_df.to_csv(CLEAN / "GSE125966_scRNA_deconv_fractions.csv")

    print("\n=== Nu-SVR Single-Cell Deconvolution Summary in GOYA QC-Clean (N=552) ===")
    summary_frac = pd.DataFrame({
        "Mean_%": (deconv_df.mean() * 100).round(2),
        "SD_%": (deconv_df.std() * 100).round(2),
        "Pct_NonZero": ((deconv_df > 0.001).mean() * 100).round(1),
    })
    print(summary_frac.to_string())

    df_m = goya_qc.join(deconv_df)
    c_cols = list(deconv_df.columns)
    covs = ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"]

    dec_rows = []
    for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
        ep_rows = []
        for col in c_cols:
            if df_m[col].std() < 1e-6:
                continue
            d = df_m[[tc, ec, col, "is_gchop"] + covs].dropna().copy()
            d["z"] = (d[col] - d[col].mean()) / (d[col].std() + 1e-12)
            d["zx"] = d["z"] * d["is_gchop"]
            valid_c = [c for c in covs if d[c].nunique() > 1]
            cph = CoxPHFitter(penalizer=0.001).fit(d[[tc, ec, "z", "is_gchop", "zx"] + valid_c], tc, ec)
            ep_rows.append({
                "Deconv_State": col,
                "Endpoint": ep,
                "N": len(d),
                "Events": int(d[ec].sum()),
                "Mean_Frac_%": round(float(df_m[col].mean() * 100), 2),
                "HR_Interaction": round(float(cph.summary.loc["zx", "exp(coef)"]), 3),
                "CI95_Low": round(float(cph.summary.loc["zx", "exp(coef) lower 95%"]), 3),
                "CI95_High": round(float(cph.summary.loc["zx", "exp(coef) upper 95%"]), 3),
                "P_Interaction": float(cph.summary.loc["zx", "p"]),
            })
        ep_df = pd.DataFrame(ep_rows)
        _, q_bh, _, _ = multipletests(ep_df["P_Interaction"].values, method="fdr_bh")
        ep_df["BH_FDR_12"] = np.round(q_bh, 4)
        ep_df["P_Interaction"] = ep_df["P_Interaction"].round(5)
        dec_rows.append(ep_df)

    dec_res = pd.concat(dec_rows, ignore_index=True).sort_values(["Endpoint", "P_Interaction"])
    dec_res.to_csv(TABLES / "ST7_GOYA_scRNA_deconv_interactions.csv", index=False)
    print("\n--- GOYA QC-Clean (N=552) Nu-SVR Deconvolved Interactions with True 12-State BH FDR ---")
    print(dec_res.to_string(index=False))


if __name__ == "__main__":
    main()
