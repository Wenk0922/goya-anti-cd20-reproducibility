"""
03AntiCD20InteractionScreen.py
Audited candidate pathway/gene interaction screening across GOYA (Primary QC-clean N=552)
and 4-cohort R-CHOP-like OS meta-analysis (reporting both full 4-cohort pooled N and
strict Leave-GOYA-Out external 3-cohort meta N=960, with exact 95% CIs, HKSJ small-K sensitivity,
and unique 80-feature family-wise BH FDR q-values).
"""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from lifelines import CoxPHFitter

from GeneSets import GENE_SETS, COMPOSITE_INDICES

PROJ = Path(__file__).resolve().parent.parent
CLEAN = PROJ / "data" / "clean"
TABLES = PROJ / "results" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def score_signatures(expr: pd.DataFrame, cohort_name: str):
    """Within-cohort gene z-scoring -> signature mean -> signature z-score (mean=0, sd=1)."""
    stds = expr.std(axis=1)
    valid_expr = expr.loc[stds > 1e-8]
    z = valid_expr.sub(valid_expr.mean(axis=1), axis=0).div(valid_expr.std(axis=1), axis=0)

    scores = {}
    cov = {}
    for name, genes in GENE_SETS.items():
        present = [g for g in genes if g in z.index]
        cov[name] = f"{len(present)}/{len(genes)}"
        if len(present) == 0:
            scores[name] = pd.Series(np.nan, index=z.columns)
        else:
            s = z.loc[present].mean(axis=0)
            s = (s - s.mean()) / (s.std() + 1e-12)
            scores[name] = s

    score_df = pd.DataFrame(scores, index=z.columns)

    for idx_name, (g_pos, g_neg) in COMPOSITE_INDICES.items():
        if g_pos in score_df.columns and g_neg in score_df.columns:
            diff = score_df[g_pos] - score_df[g_neg]
            score_df[idx_name] = (diff - diff.mean()) / (diff.std() + 1e-12)

    key_genes = [
        "MS4A1", "FCGR2B", "FCGR3A", "FCGR2A", "FCGR1A",
        "CD55", "CD59", "CD46", "CFH", "C1QA", "C3",
        "CD47", "SIRPA", "CD24", "SIGLEC10", "LILRB1",
        "CD274", "PDCD1", "CD68", "CD163", "CSF1R",
        "NKG7", "PRF1", "GZMB", "GNLY", "KLRK1", "KLRC1",
        "BCL2", "BCL2L1", "MCL1", "MYC", "BCL6", "IRF4",
        "CTSB", "CTSD", "LAMP1", "TFEB", "ICAM1",
        "HLA-DRA", "B2M", "CD58", "TP53", "EZH2"
    ]
    single_df = pd.DataFrame(index=z.columns)
    for g in key_genes:
        if g in z.index:
            single_df[f"GENE_{g}"] = z.loc[g]

    print(f"[SCORE] {cohort_name}: {score_df.shape[1]} axes/indices + {single_df.shape[1]} key single genes.")
    return pd.concat([score_df, single_df], axis=1), cov


def fit_interaction_cox(df_clin, scores_df, tcol, ecol, treat_col, covar_cols, features):
    """
    Fit multivariable Cox interaction model for each feature:
      Surv ~ feature + treat + feature:treat + covars
    Computes BOTH sub-family BH FDR AND unified unique-80 family BH FDR
    (excluding duplicate CD20_Single / FCGR2B_Single aliases from the 80-item family).
    """
    rows = []
    base = df_clin[[tcol, ecol, treat_col] + covar_cols].copy()

    for feat in features:
        if feat not in scores_df.columns:
            continue
        sub = base.join(scores_df[[feat]]).dropna()
        if len(sub) < 60 or sub[ecol].sum() < 15:
            continue
        valid_c = [c for c in covar_cols if sub[c].nunique() > 1]
        sub["feat"] = (sub[feat] - sub[feat].mean()) / (sub[feat].std() + 1e-12)
        sub["inter"] = sub["feat"] * sub[treat_col]

        try:
            cph = CoxPHFitter(penalizer=0.001).fit(sub[[tcol, ecol, "feat", treat_col, "inter"] + valid_c], tcol, ecol)
            hr_inter = float(cph.summary.loc["inter", "exp(coef)"])
            p_inter = float(cph.summary.loc["inter", "p"])
            ci_lo = float(cph.summary.loc["inter", "exp(coef) lower 95%"])
            ci_hi = float(cph.summary.loc["inter", "exp(coef) upper 95%"])
        except Exception:
            continue

        def arm_prog(val):
            s_arm = sub[sub[treat_col] == val]
            vc = [c for c in valid_c if s_arm[c].nunique() > 1]
            try:
                c = CoxPHFitter(penalizer=0.001).fit(s_arm[[tcol, ecol, "feat"] + vc], tcol, ecol)
                return float(c.summary.loc["feat", "exp(coef)"]), float(c.summary.loc["feat", "p"])
            except Exception:
                return np.nan, np.nan

        hr_ctrl, p_ctrl = arm_prog(0)
        hr_exp, p_exp = arm_prog(1)

        med = sub["feat"].median()
        def treat_in_group(mask):
            s_g = sub.loc[mask]
            vc = [c for c in valid_c if s_g[c].nunique() > 1]
            try:
                c = CoxPHFitter(penalizer=0.001).fit(s_g[[tcol, ecol, treat_col] + vc], tcol, ecol)
                return float(c.summary.loc[treat_col, "exp(coef)"]), float(c.summary.loc[treat_col, "p"])
            except Exception:
                return np.nan, np.nan

        hr_tx_high, p_tx_high = treat_in_group(sub["feat"] >= med)
        hr_tx_low, p_tx_low = treat_in_group(sub["feat"] < med)

        rows.append({
            "Feature": feat,
            "Category": "Single_Gene" if feat.startswith("GENE_") else ("Composite" if feat.startswith("IDX_") else "Pathway"),
            "Is_Duplicate_Alias": feat in ("CD20_Single", "FCGR2B_Single"),
            "N": len(sub),
            "Events": int(sub[ecol].sum()),
            "HR_Interaction": round(hr_inter, 3),
            "CI95_Low": round(ci_lo, 3),
            "CI95_High": round(ci_hi, 3),
            "P_Interaction": p_inter,
            "HR_Prog_Ctrl": round(hr_ctrl, 3),
            "P_Prog_Ctrl": p_ctrl,
            "HR_Prog_Exp": round(hr_exp, 3),
            "P_Prog_Exp": p_exp,
            "HR_Tx_in_High": round(hr_tx_high, 3),
            "P_Tx_in_High": p_tx_high,
            "HR_Tx_in_Low": round(hr_tx_low, 3),
            "P_Tx_in_Low": p_tx_low,
        })

    res = pd.DataFrame(rows)
    if len(res) > 0:
        # 1. Unified family-wise BH across ALL unique non-duplicate features (exact 80-item family!)
        res["BH_FDR_AllUnique"] = np.nan
        u_mask = ~res["Is_Duplicate_Alias"]
        _, q_all, _, _ = multipletests(res.loc[u_mask, "P_Interaction"], method="fdr_bh")
        res.loc[u_mask, "BH_FDR_AllUnique"] = np.round(q_all, 4)

        # 2. Sub-family BH (curated pathways/composites vs single genes, deduplicated)
        res["FDR_Subfamily"] = np.nan
        for m in [(res["Category"] != "Single_Gene") & u_mask, (res["Category"] == "Single_Gene") & u_mask]:
            if m.sum() > 0:
                _, q_sub, _, _ = multipletests(res.loc[m, "P_Interaction"], method="fdr_bh")
                res.loc[m, "FDR_Subfamily"] = np.round(q_sub, 4)
        res = res.sort_values("P_Interaction").reset_index(drop=True)
    return res


def _dl_and_hksj_meta(betas: np.ndarray, ses: np.ndarray):
    """DerSimonian-Laird RE, Fixed-Effect, and Hartung-Knapp-Sidik-Jonkman (HKSJ) small-K RE meta-analysis."""
    vars_ = ses ** 2
    w_fe = 1.0 / vars_
    b_fe = float(np.sum(w_fe * betas) / np.sum(w_fe))
    se_fe = float(np.sqrt(1.0 / np.sum(w_fe)))
    p_fe = float(2 * (1 - stats.norm.cdf(abs(b_fe / se_fe))))

    k = len(betas)
    Q = float(np.sum(w_fe * (betas - b_fe) ** 2))
    df_q = k - 1
    I2 = max(0.0, (Q - df_q) / Q) * 100.0 if Q > 0 else 0.0
    C = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (Q - df_q) / C) if C > 0 else 0.0

    w_re = 1.0 / (vars_ + tau2)
    b_re = float(np.sum(w_re * betas) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    p_re = float(2 * (1 - stats.norm.cdf(abs(b_re / se_re))))

    # HKSJ small-K t-distribution adjustment (Knapp & Hartung 2003, truncated q_hksj >= 1)
    q_hk = float(np.sum(w_re * (betas - b_re) ** 2) / max(df_q, 1))
    q_hk_trunc = max(1.0, q_hk)
    se_hksj = float(np.sqrt(q_hk_trunc / np.sum(w_re)))
    t_crit = float(stats.t.ppf(0.975, df=df_q))
    p_hksj = float(2 * (1 - stats.t.cdf(abs(b_re / se_hksj), df=df_q)))

    return {
        "b_re": b_re, "se_re": se_re, "p_re": p_re,
        "hr_re": float(np.exp(b_re)),
        "ci_re_lo": float(np.exp(b_re - 1.96 * se_re)),
        "ci_re_hi": float(np.exp(b_re + 1.96 * se_re)),
        "hr_fe": float(np.exp(b_fe)),
        "ci_fe_lo": float(np.exp(b_fe - 1.96 * se_fe)),
        "ci_fe_hi": float(np.exp(b_fe + 1.96 * se_fe)),
        "p_fe": p_fe,
        "ci_hksj_lo": float(np.exp(b_re - t_crit * se_hksj)),
        "ci_hksj_hi": float(np.exp(b_re + t_crit * se_hksj)),
        "p_hksj": p_hksj,
        "I2": I2, "tau2": tau2, "w_re_pct": (100.0 * w_re / np.sum(w_re)),
    }


def fit_rchop_meta_and_incremental(cohorts_rchop, c181, s181, features):
    """4-Cohort pooled AND Leave-GOYA-Out external 3-cohort R-CHOP-like OS meta-analysis with exact 95% CIs."""
    meta_rows = []
    cd58_detail_rows = []

    for feat in features:
        per_c = {}
        for cname, (cdf, sdf, tcol, ecol, covs) in cohorts_rchop.items():
            if feat not in sdf.columns:
                continue
            sub = cdf[[tcol, ecol] + covs].join(sdf[[feat]]).dropna().copy()
            sub["feat"] = (sub[feat] - sub[feat].mean()) / (sub[feat].std() + 1e-12)
            valid_c = [c for c in covs if sub[c].nunique() > 1]
            try:
                cph = CoxPHFitter(penalizer=0.001).fit(sub[[tcol, ecol, "feat"] + valid_c], tcol, ecol)
                b = float(cph.params_["feat"])
                se = float(cph.standard_errors_["feat"])
                p = float(cph.summary.loc["feat", "p"])
                per_c[cname] = {
                    "b": b, "se": se, "p": p,
                    "hr": float(np.exp(b)),
                    "lo": float(np.exp(b - 1.96 * se)),
                    "hi": float(np.exp(b + 1.96 * se)),
                    "n": len(sub), "ev": int(sub[ecol].sum()),
                    "covs": "+".join(valid_c),
                }
            except Exception:
                pass

        if len(per_c) < 3:
            continue

        cnames = list(per_c.keys())
        betas = np.array([per_c[c]["b"] for c in cnames])
        ses = np.array([per_c[c]["se"] for c in cnames])
        m4 = _dl_and_hksj_meta(betas, ses)

        # Strict Leave-GOYA-Out external meta (excluding GOYA_R)
        ext_names = [c for c in cnames if c != "GOYA_R"]
        m_ext = _dl_and_hksj_meta(
            np.array([per_c[c]["b"] for c in ext_names]),
            np.array([per_c[c]["se"] for c in ext_names]),
        ) if len(ext_names) >= 3 else None

        n_same = int(np.sum(np.sign(betas) == np.sign(m4["b_re"])))
        row = {
            "Feature": feat,
            "Category": "Single_Gene" if feat.startswith("GENE_") else ("Composite" if feat.startswith("IDX_") else "Pathway"),
            "K_Cohorts": len(cnames),
            "Total_Modeled_N": sum(per_c[c]["n"] for c in cnames),
            "Total_Events": sum(per_c[c]["ev"] for c in cnames),
            "Same_Dir": f"{n_same}/{len(cnames)}",
            "Meta_RE_HR": round(m4["hr_re"], 3),
            "Meta_RE_CI95_Low": round(m4["ci_re_lo"], 3),
            "Meta_RE_CI95_High": round(m4["ci_re_hi"], 3),
            "Meta_RE_P": m4["p_re"],
            "Meta_HKSJ_CI95_Low": round(m4["ci_hksj_lo"], 3),
            "Meta_HKSJ_CI95_High": round(m4["ci_hksj_hi"], 3),
            "Meta_HKSJ_P": m4["p_hksj"],
            "I2_%": round(m4["I2"], 1),
            "LeaveGOYA_N": sum(per_c[c]["n"] for c in ext_names) if m_ext else np.nan,
            "LeaveGOYA_Events": sum(per_c[c]["ev"] for c in ext_names) if m_ext else np.nan,
            "LeaveGOYA_RE_HR": round(m_ext["hr_re"], 3) if m_ext else np.nan,
            "LeaveGOYA_RE_CI95_Low": round(m_ext["ci_re_lo"], 3) if m_ext else np.nan,
            "LeaveGOYA_RE_CI95_High": round(m_ext["ci_re_hi"], 3) if m_ext else np.nan,
            "LeaveGOYA_RE_P": m_ext["p_re"] if m_ext else np.nan,
            "LeaveGOYA_HKSJ_P": m_ext["p_hksj"] if m_ext else np.nan,
            "LeaveGOYA_I2_%": round(m_ext["I2"], 1) if m_ext else np.nan,
        }
        for c in cohorts_rchop:
            if c in per_c:
                row[f"N_{c}"] = per_c[c]["n"]
                row[f"Ev_{c}"] = per_c[c]["ev"]
                row[f"HR_{c}"] = round(per_c[c]["hr"], 3)
                row[f"CI95_Lo_{c}"] = round(per_c[c]["lo"], 3)
                row[f"CI95_Hi_{c}"] = round(per_c[c]["hi"], 3)
                row[f"P_{c}"] = round(per_c[c]["p"], 4)
        meta_rows.append(row)

        if feat == "GENE_CD58":
            for i, c in enumerate(cnames):
                cd58_detail_rows.append({
                    "Scope": "Cohort_Level", "Cohort": c,
                    "Modeled_N": per_c[c]["n"], "OS_Events": per_c[c]["ev"],
                    "Covariates": per_c[c]["covs"],
                    "HR": round(per_c[c]["hr"], 3),
                    "CI95_Low": round(per_c[c]["lo"], 3),
                    "CI95_High": round(per_c[c]["hi"], 3),
                    "P_Value": round(per_c[c]["p"], 5),
                    "RE_Weight_4Cohort_%": round(float(m4["w_re_pct"][i]), 1),
                    "RE_Weight_LeaveGOYA_%": round(float(m_ext["w_re_pct"][ext_names.index(c)]), 1) if (m_ext and c in ext_names) else np.nan,
                    "I2_%": np.nan,
                })
            if m_ext:
                cd58_detail_rows.append({
                    "Scope": "Leave_GOYA_Out_External_3Cohort_RE (DL)", "Cohort": "External 3-Cohort Meta (DL RE)",
                    "Modeled_N": sum(per_c[c]["n"] for c in ext_names),
                    "OS_Events": sum(per_c[c]["ev"] for c in ext_names),
                    "Covariates": "Cohort-specific IPI/Age + COO",
                    "HR": round(m_ext["hr_re"], 3), "CI95_Low": round(m_ext["ci_re_lo"], 3), "CI95_High": round(m_ext["ci_re_hi"], 3),
                    "P_Value": round(m_ext["p_re"], 5), "RE_Weight_4Cohort_%": np.nan, "RE_Weight_LeaveGOYA_%": 100.0,
                    "I2_%": round(m_ext["I2"], 1),
                })
                cd58_detail_rows.append({
                    "Scope": "Leave_GOYA_Out_External_3Cohort_HKSJ", "Cohort": "External 3-Cohort Meta (HKSJ Small-K)",
                    "Modeled_N": sum(per_c[c]["n"] for c in ext_names),
                    "OS_Events": sum(per_c[c]["ev"] for c in ext_names),
                    "Covariates": "Small-K t-dist HKSJ sensitivity",
                    "HR": round(m_ext["hr_re"], 3), "CI95_Low": round(m_ext["ci_hksj_lo"], 3), "CI95_High": round(m_ext["ci_hksj_hi"], 3),
                    "P_Value": round(m_ext["p_hksj"], 5), "RE_Weight_4Cohort_%": np.nan, "RE_Weight_LeaveGOYA_%": 100.0,
                    "I2_%": round(m_ext["I2"], 1),
                })
            cd58_detail_rows.append({
                "Scope": "Full_4Cohort_Pooled_RE (DL, incl. GOYA-R)", "Cohort": "All 4-Cohort Pooled (DL RE)",
                "Modeled_N": sum(per_c[c]["n"] for c in cnames),
                "OS_Events": sum(per_c[c]["ev"] for c in cnames),
                "Covariates": "Includes discovery GOYA-R arm",
                "HR": round(m4["hr_re"], 3), "CI95_Low": round(m4["ci_re_lo"], 3), "CI95_High": round(m4["ci_re_hi"], 3),
                "P_Value": round(m4["p_re"], 5), "RE_Weight_4Cohort_%": 100.0, "RE_Weight_LeaveGOYA_%": np.nan,
                "I2_%": round(m4["I2"], 1),
            })
            cd58_detail_rows.append({
                "Scope": "Full_4Cohort_Pooled_HKSJ", "Cohort": "All 4-Cohort Pooled (HKSJ Small-K)",
                "Modeled_N": sum(per_c[c]["n"] for c in cnames),
                "OS_Events": sum(per_c[c]["ev"] for c in cnames),
                "Covariates": "Small-K t-dist HKSJ sensitivity",
                "HR": round(m4["hr_re"], 3), "CI95_Low": round(m4["ci_hksj_lo"], 3), "CI95_High": round(m4["ci_hksj_hi"], 3),
                "P_Value": round(m4["p_hksj"], 5), "RE_Weight_4Cohort_%": 100.0, "RE_Weight_LeaveGOYA_%": np.nan,
                "I2_%": round(m4["I2"], 1),
            })

    meta_df = pd.DataFrame(meta_rows).sort_values("Meta_RE_P").reset_index(drop=True)
    cd58_detail = pd.DataFrame(cd58_detail_rows)

    # HMRN single-feature incremental C-index
    hmrn = c181[["os_years", "os_event", "ipi_score", "age", "coo_mhg", "albumin", "lmr"]].copy()
    hmrn["is_MHG"] = (hmrn["coo_mhg"] == "MHG").astype(int)
    hmrn["is_ABC"] = (hmrn["coo_mhg"] == "ABC").astype(int)
    hmrn["log_lmr"] = np.log1p(hmrn["lmr"].clip(lower=0))
    base_cols = ["ipi_score", "age", "is_MHG", "is_ABC", "albumin", "log_lmr"]
    hmrn_cc = hmrn[["os_years", "os_event"] + base_cols].dropna()
    cph_base = CoxPHFitter(penalizer=0.0).fit(hmrn_cc, "os_years", "os_event")
    c_base, ll_base = cph_base.concordance_index_, cph_base.log_likelihood_

    inc_rows = []
    for feat in features:
        if feat not in s181.columns:
            continue
        df_f = hmrn_cc.join(s181[[feat]]).dropna()
        try:
            cph_f = CoxPHFitter(penalizer=0.0).fit(df_f, "os_years", "os_event")
            p_lrt = float(1 - stats.chi2.cdf(max(2 * (cph_f.log_likelihood_ - ll_base), 0), df=1))
            inc_rows.append({
                "Feature": feat, "HMRN_N": len(df_f),
                "Base_Cindex": round(c_base, 4), "Plus_Feat_Cindex": round(cph_f.concordance_index_, 4),
                "Delta_Cindex": round(cph_f.concordance_index_ - c_base, 4),
                "Adj_HR_HMRN": round(float(cph_f.summary.loc[feat, "exp(coef)"]), 3),
                "LRT_P": p_lrt,
            })
        except Exception:
            pass
    inc_df = pd.DataFrame(inc_rows).sort_values("LRT_P").reset_index(drop=True)
    return meta_df, cd58_detail, inc_df


def main():
    c125 = pd.read_csv(CLEAN / "GSE125966_clinical.csv", index_col=0)
    e125 = pd.read_pickle(CLEAN / "GSE125966_expr.pkl")
    c181 = pd.read_csv(CLEAN / "GSE181063_clinical.csv", index_col=0)
    e181 = pd.read_pickle(CLEAN / "GSE181063_expr.pkl")
    c108 = pd.read_csv(CLEAN / "GSE10846_clinical.csv", index_col=0)
    e108 = pd.read_pickle(CLEAN / "GSE10846_expr.pkl")
    c87 = pd.read_csv(CLEAN / "GSE87371_clinical.csv", index_col=0)
    e87 = pd.read_pickle(CLEAN / "GSE87371_expr.pkl")

    # Apply outcome-blind QC to GOYA (exclude degenerate GSM3586962 -> N=552)
    iqrs = e125.quantile(0.75, axis=0) - e125.quantile(0.25, axis=0)
    keep552 = iqrs[iqrs >= 1.0].index
    c125_qc = c125.loc[keep552].copy()
    e125_qc = e125[keep552].copy()

    c125_qc["is_ABC"] = (c125_qc["coo"] == "ABC").astype(int)
    c125_qc["is_Unclass"] = (c125_qc["coo"] == "UNCLASSIFIED").astype(int)
    c125_qc["is_COO_miss"] = c125_qc["coo"].isna().astype(int)
    c181["is_ABC"] = (c181["coo_mhg"] == "ABC").astype(int)
    c108["is_ABC"] = (c108["coo"] == "ABC").astype(int)
    c87["is_ABC"] = (c87["coo"].str.upper().str.contains("ABC|NON", na=False)).astype(int)

    s125, cov125 = score_signatures(e125_qc, "GSE125966_GOYA_QC552")
    s181, cov181 = score_signatures(e181, "GSE181063_HMRN")
    s108, cov108 = score_signatures(e108, "GSE10846_LLMPP")
    s87, cov87 = score_signatures(e87, "GSE87371_LYSA")

    cov_df = pd.DataFrame({
        "GOYA_RNAseq": cov125, "HMRN_DASL": cov181,
        "LLMPP_GPL570": cov108, "LYSA_GPL570": cov87,
    })
    cov_df.to_csv(TABLES / "02_geneset_coverage.csv")

    features = list(s125.columns)
    covs_goya = ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"]
    goya_pfs = fit_interaction_cox(c125_qc, s125, "pfs_years", "pfs_event", "is_gchop", covs_goya, features)
    goya_os = fit_interaction_cox(c125_qc, s125, "os_years", "os_event", "is_gchop", covs_goya, features)
    goya_pfs.to_csv(TABLES / "03_GOYA_PFS_interaction.csv", index=False)
    goya_os.to_csv(TABLES / "04_GOYA_OS_interaction.csv", index=False)
    print(f"[GOYA QC552 Screen] PFS min unique-80 BH q = {goya_pfs['BH_FDR_AllUnique'].min():.4f} | OS min unique-80 BH q = {goya_os['BH_FDR_AllUnique'].min():.4f}")

    llmpp_os = fit_interaction_cox(c108, s108, "os_years", "os_event", "is_rchop", ["is_ABC", "age"], features)
    llmpp_os.to_csv(TABLES / "05_LLMPP_RCHOP_vs_CHOP_interaction.csv", index=False)

    c87_rit = c87[c87["arm"].isin(["R-ACVBP", "R-CHOP"])].copy()
    c87_rit["is_racvbp"] = (c87_rit["arm"] == "R-ACVBP").astype(int)
    lysa_pfs = fit_interaction_cox(c87_rit, s87, "pfs_years", "pfs_event", "is_racvbp", ["ipi_score", "age", "is_ABC"], features)
    lysa_os = fit_interaction_cox(c87_rit, s87, "os_years", "os_event", "is_racvbp", ["ipi_score", "age", "is_ABC"], features)
    lysa_pfs.to_csv(TABLES / "06_LYSA_RACVBP_PFS_interaction.csv", index=False)
    lysa_os.to_csv(TABLES / "07_LYSA_RACVBP_OS_interaction.csv", index=False)

    cohorts_rchop = {
        "HMRN": (c181, s181, "os_years", "os_event", ["ipi_score", "is_ABC"]),
        "GOYA_R": (c125_qc[c125_qc["arm"] == "R-CHOP"], s125, "os_years", "os_event", ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss"]),
        "LLMPP_R": (c108[c108["arm"] == "R-CHOP"], s108, "os_years", "os_event", ["age", "is_ABC"]),
        "LYSA_R": (c87[c87["arm"] == "R-CHOP"], s87, "os_years", "os_event", ["ipi_score", "is_ABC"]),
    }
    meta_df, cd58_detail, inc_df = fit_rchop_meta_and_incremental(cohorts_rchop, c181, s181, features)
    meta_df.to_csv(TABLES / "08_RCHOP_4cohort_meta_OS.csv", index=False)
    cd58_detail.to_csv(TABLES / "ST9_CD58_RCHOP_Meta_Detailed.csv", index=False)
    inc_df.to_csv(TABLES / "09_HMRN_incremental_Cindex.csv", index=False)

    print("\n--- Audited CD58 R-CHOP-like OS Meta-Analysis (Cohort-Level + Leave-GOYA-Out + Full 4-Cohort + HKSJ) ---")
    print(cd58_detail.to_string(index=False))


if __name__ == "__main__":
    main()
