"""
11CrossCohortAndTables.py
Audited cross-cohort scoring, baseline Tables 1A & 1B (using Schemper-Smith reverse-KM
median follow-up across all cohorts), HMRN single-arm prognostic models & DCA,
LLMPP historical era/batch confounding audit (AUC=0.810, 2-df LRT P=0.603),
and LYSA R-CHOP-like regimen-breakdown & sensitivity analyses (excluding R-Mini-CHOP21).
"""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from lifelines import CoxPHFitter, KaplanMeierFitter
from importlib import import_module

scr = import_module("03AntiCD20InteractionScreen")

PROJ = Path(__file__).resolve().parent.parent
CLEAN = PROJ / "data" / "clean"
TABLES = PROJ / "results" / "tables"


def reverse_km_median(time_arr, event_arr) -> float:
    km = KaplanMeierFitter().fit(time_arr, 1 - np.asarray(event_arr, dtype=int))
    return float(km.median_survival_time_)


def add_locked_dual_axis(clin: pd.DataFrame, expr: pd.DataFrame, name: str) -> pd.DataFrame:
    sc, _ = scr.score_signatures(expr, name)
    a1 = sc[["MHC_II_Presentation", "Complement_Classical", "Macrophage_ADCP", "NK_ADCC_Effector"]].mean(axis=1) - sc["DarkZone_MHG_Prolif"]
    out = clin.copy()
    out["Axis1"] = (a1 - a1.mean()) / a1.std()
    out["Axis2_CD58"] = (sc["GENE_CD58"] - sc["GENE_CD58"].mean()) / sc["GENE_CD58"].std()
    sd = out["Axis1"] - out["Axis2_CD58"]
    out["S_dual"] = (sd - sd.mean()) / sd.std()
    for c in ["GENE_FCGR2B", "GENE_MS4A1", "GCB_LightZone_Diff", "Lysosomal_LMP_Program",
              "DarkZone_MHG_Prolif", "MHC_II_Presentation", "NK_ADCC_Effector",
              "Macrophage_ADCP", "T_Cell_Effector", "IDX_CD20_minus_FCGR2B", "IDX_M1_minus_M2"]:
        if c in sc.columns:
            out[c.replace("GENE_", "")] = sc[c]
    m1, m2 = out["Axis1"].median(), out["Axis2_CD58"].median()
    out["Tier"] = np.select(
        [(out["Axis1"] >= m1) & (out["Axis2_CD58"] < m2),
         (out["Axis1"] < m1) & (out["Axis2_CD58"] >= m2)],
        ["Tier1_GCHOP_Favored", "Tier3_RCHOP_Favored"],
        default="Tier2_Intermediate"
    )
    q33, q67 = out["S_dual"].quantile([1 / 3, 2 / 3])
    out["Tertile"] = pd.cut(out["S_dual"], [-np.inf, q33, q67, np.inf],
                            labels=["T1_RCHOP_Favored", "T2_Intermediate", "T3_GCHOP_Favored"])
    return out


def compute_dca_survival(df: pd.DataFrame, tcol: str, ecol: str, risk_prob_col: str, horizon: float = 3.0,
                         thresholds=np.linspace(0.05, 0.65, 61)):
    km_all = KaplanMeierFitter().fit(df[tcol], df[ecol])
    p_event_all = 1.0 - float(km_all.predict(horizon))
    rows = []
    for pt in thresholds:
        w = pt / (1.0 - pt)
        nb_all = p_event_all - (1.0 - p_event_all) * w
        mask = df[risk_prob_col] >= pt
        frac_pos = mask.mean()
        if mask.sum() >= 10:
            km_pos = KaplanMeierFitter().fit(df.loc[mask, tcol], df.loc[mask, ecol])
            p_ev_pos = 1.0 - float(km_pos.predict(horizon))
            nb_mod = p_ev_pos * frac_pos - (1.0 - p_ev_pos) * frac_pos * w
        else:
            nb_mod = 0.0
        rows.append({"Threshold": round(float(pt), 3), "NB_Model": nb_mod, "NB_TreatAll": nb_all, "NB_TreatNone": 0.0})
    return pd.DataFrame(rows)


def main():
    goya_qc = pd.read_csv(CLEAN / "GSE125966_goya_scored_qc552.csv", index_col=0)
    goya_full = pd.read_csv(CLEAN / "GSE125966_goya_scored.csv", index_col=0)
    c181 = pd.read_csv(CLEAN / "GSE181063_clinical.csv", index_col=0)
    e181 = pd.read_pickle(CLEAN / "GSE181063_expr.pkl")
    c108 = pd.read_csv(CLEAN / "GSE10846_clinical.csv", index_col=0)
    e108 = pd.read_pickle(CLEAN / "GSE10846_expr.pkl")
    c87 = pd.read_csv(CLEAN / "GSE87371_clinical.csv", index_col=0)
    e87 = pd.read_pickle(CLEAN / "GSE87371_expr.pkl")
    chapuy = pd.read_csv(CLEAN / "Chapuy_paired_DNA_RNA_scored.csv", index_col=0)

    hmrn = add_locked_dual_axis(c181, e181, "HMRN")
    llmpp = add_locked_dual_axis(c108, e108, "LLMPP")
    lysa = add_locked_dual_axis(c87, e87, "LYSA")
    hmrn.to_csv(CLEAN / "GSE181063_hmrn_scored.csv")
    llmpp.to_csv(CLEAN / "GSE10846_llmpp_scored.csv")
    lysa.to_csv(CLEAN / "GSE87371_lysa_scored.csv")

    # =========================================================================
    # 1. TABLE 1B: GOYA Arm Balance Audit on Primary QC-Clean N=552 (and N=553)
    # =========================================================================
    bal_rows = []
    for scope_lbl, sub in [
        ("Overall_QC552 (Primary)", goya_qc),
        ("Tier1_GCHOP_Favored (QC552)", goya_qc[goya_qc["Tier"] == "Tier1_GCHOP_Favored"]),
        ("Tier2_Intermediate (QC552)", goya_qc[goya_qc["Tier"] == "Tier2_Intermediate"]),
        ("Tier3_RCHOP_Favored (QC552)", goya_qc[goya_qc["Tier"] == "Tier3_RCHOP_Favored"]),
        ("Overall_Full553 (Sens)", goya_full),
    ]:
        g = sub[sub["arm"] == "G-CHOP"]
        r = sub[sub["arm"] == "R-CHOP"]
        def chi_p(col, val_fn):
            a1 = int(val_fn(g[col]).sum()); a0 = len(g) - a1
            b1 = int(val_fn(r[col]).sum()); b0 = len(r) - b1
            _, p = stats.fisher_exact([[a1, a0], [b1, b0]])
            return f"{a1} ({100*a1/len(g):.1f}%)", f"{b1} ({100*b1/len(r):.1f}%)", round(float(p), 3)

        g_ipi, r_ipi, p_ipi = chi_p("ipi_ord", lambda s: s >= 3)
        g_abc, r_abc, p_abc = chi_p("coo", lambda s: s == "ABC")
        g_gcb, r_gcb, p_gcb = chi_p("coo", lambda s: s == "GCB")
        g_sex, r_sex, p_sex = chi_p("sex", lambda s: s == "Male")
        g_c6, r_c6, p_c6 = chi_p("cycles", lambda s: s == 6)
        bal_rows.append({
            "Stratum": scope_lbl, "N_Total": len(sub), "N_GCHOP": len(g), "N_RCHOP": len(r),
            "IPI_HighIntHigh_G": g_ipi, "IPI_HighIntHigh_R": r_ipi, "P_IPI": p_ipi,
            "COO_GCB_G": g_gcb, "COO_GCB_R": r_gcb, "P_GCB": p_gcb,
            "COO_ABC_G": g_abc, "COO_ABC_R": r_abc, "P_ABC": p_abc,
            "Sex_Male_G": g_sex, "Sex_Male_R": r_sex, "P_Sex": p_sex,
            "Cycles_6_G": g_c6, "Cycles_6_R": r_c6, "P_Cycles": p_c6,
        })
    pd.DataFrame(bal_rows).to_csv(TABLES / "Table1B_GOYA_randomization_balance_by_tier.csv", index=False)

    # =========================================================================
    # 2. TABLE 1A: Multi-Cohort Overview with REVERSE-KM MEDIAN FOLLOW-UP
    # =========================================================================
    t1a = pd.DataFrame([
        {"Cohort": "GOYA Phase III RCT (GSE125966, Primary QC-Clean)", "Role": "Discovery & RCT Treatment-Effect Modification",
         "Modality": "Illumina TruSeq RNA-Seq (55/58 locked genes)", "N": f"{len(goya_qc)} (553 GEO; 1 outlier excl.)",
         "Regimens": "G-CHOP (281) vs R-CHOP (271)",
         "GCB_%": round(100 * (goya_qc["coo"] == "GCB").mean(), 1),
         "ABC_%": round(100 * (goya_qc["coo"] == "ABC").mean(), 1),
         "ReverseKM_Median_FU_yr": round(reverse_km_median(goya_qc["os_years"], goya_qc["os_event"]), 2),
         "PFS_Events": int(goya_qc["pfs_event"].sum()), "OS_Events": int(goya_qc["os_event"].sum())},
        {"Cohort": "UK HMRN Real-World (GSE181063)", "Role": "External Single-Arm R-CHOP Prognosis & CD58 Meta",
         "Modality": "Illumina WG-DASL v4", "N": f"{len(hmrn)} (606 complete IPI+Age)",
         "Regimens": "First-line R-CHOP (802)",
         "GCB_%": round(100 * (hmrn["coo_mhg"] == "GCB").mean(), 1),
         "ABC_%": round(100 * (hmrn["coo_mhg"] == "ABC").mean(), 1),
         "ReverseKM_Median_FU_yr": round(reverse_km_median(hmrn["os_years"], hmrn["os_event"]), 2),
         "PFS_Events": "NA", "OS_Events": int(hmrn["os_event"].sum())},
        {"Cohort": "LLMPP Multicenter (GSE10846)", "Role": "External R-CHOP CD58 Meta (Historical Era Confounded for CHOP vs R-CHOP)",
         "Modality": "Affymetrix GPL570", "N": str(len(llmpp)),
         "Regimens": "R-CHOP-like (232) vs historical CHOP-like (180)",
         "GCB_%": round(100 * (llmpp["coo"] == "GCB").mean(), 1),
         "ABC_%": round(100 * (llmpp["coo"] == "ABC").mean(), 1),
         "ReverseKM_Median_FU_yr": round(reverse_km_median(llmpp["os_years"], llmpp["os_event"]), 2),
         "PFS_Events": "NA", "OS_Events": int(llmpp["os_event"].sum())},
        {"Cohort": "LYSA Prospective Trials (GSE87371)", "Role": "External R-CHOP-like CD58 Meta & Intensification Sensitivity",
         "Modality": "Affymetrix GPL570", "N": str(len(lysa)),
         "Regimens": "R-CHOP-like 122 (R-CHOP21 76, R-CHOP14 33, R-Mini-CHOP21 13) vs R-ACVBP-based 82 (Conso 71, ASCT 11) vs ACVBP 17",
         "GCB_%": round(100 * (lysa["coo"].str.upper() == "GC").mean(), 1),
         "ABC_%": round(100 * (lysa["coo"].str.upper().str.contains("ABC|NON", na=False)).mean(), 1),
         "ReverseKM_Median_FU_yr": round(reverse_km_median(lysa["os_years"], lysa["os_event"]), 2),
         "PFS_Events": int(lysa["pfs_event"].sum()), "OS_Events": int(lysa["os_event"].sum())},
        {"Cohort": "DFCI/Chapuy Paired (GSE98588 + Broad WES)", "Role": "Paired DNA+RNA Genomic Context (n=137; WES purity n=55; CCC n=54; sep cBioPortal n=131)",
         "Modality": "Paired Broad 158-Driver WES + Affy RNA (CD58 probe absent)", "N": str(len(chapuy)),
         "Regimens": "R-CHOP-like (DFCI/Broad)", "GCB_%": "Paired CCC (n=54)", "ABC_%": "Sep C1-C5 (n=131)",
         "ReverseKM_Median_FU_yr": "Genomic Anchor", "PFS_Events": "NA", "OS_Events": "NA"},
        {"Cohort": "TCGA-DLBC Paired (cBioPortal PanCanAtlas)", "Role": "Direct CD58 Genotype -> mRNA Dosage Validation",
         "Modality": "Paired WES + GISTIC CNA + RNA-Seq", "N": "48",
         "Regimens": "Genotype->CD58 mRNA Proof", "GCB_%": "NA", "ABC_%": "NA",
         "ReverseKM_Median_FU_yr": "Genomic Anchor", "PFS_Events": "NA", "OS_Events": "NA"},
        {"Cohort": "Stanford scRNA Atlas (GSE182434)", "Role": "Donor-Level Single-Cell Context & Deconvolution Ref",
         "Modality": "10x scRNA-seq (14,368 DLBCL + 1,663 single-donor Tonsil B)", "N": "4 DLBCL + 1 Tonsil Ref",
         "Regimens": "Treatment-naive biopsies", "GCB_%": "1 GCB", "ABC_%": "3 ABC",
         "ReverseKM_Median_FU_yr": "Single-Cell Ref", "PFS_Events": "NA", "OS_Events": "NA"},
    ])
    t1a.to_csv(TABLES / "Table1A_MultiCohort_Overview.csv", index=False)
    print("=== Table 1A (Reverse-KM Follow-Up) ===")
    print(t1a[["Cohort", "N", "ReverseKM_Median_FU_yr", "PFS_Events", "OS_Events"]].to_string(index=False))

    # =========================================================================
    # 3. HMRN SINGLE-ARM PROGNOSTIC MODELS & 3-YR DCA (SAVED TO TABLE S10!)
    # =========================================================================
    hmrn["is_MHG"] = (hmrn["coo_mhg"] == "MHG").astype(int)
    hmrn["is_ABC"] = (hmrn["coo_mhg"] == "ABC").astype(int)
    h_cc = hmrn[["os_years", "os_event", "ipi_score", "age", "is_MHG", "is_ABC",
                 "Axis1", "Axis2_CD58", "S_dual", "GCB_LightZone_Diff", "IDX_CD20_minus_FCGR2B", "Tier"]].dropna().copy()

    # Use unpenalized Cox for exact LRT!
    m_base = CoxPHFitter(penalizer=0.0).fit(h_cc[["os_years", "os_event", "ipi_score", "age", "is_MHG", "is_ABC"]], "os_years", "os_event")
    m_cd58 = CoxPHFitter(penalizer=0.0).fit(h_cc[["os_years", "os_event", "ipi_score", "age", "is_MHG", "is_ABC", "Axis2_CD58"]], "os_years", "os_event")
    m_dual = CoxPHFitter(penalizer=0.0).fit(h_cc[["os_years", "os_event", "ipi_score", "age", "is_MHG", "is_ABC", "Axis1", "Axis2_CD58"]], "os_years", "os_event")
    m_full = CoxPHFitter(penalizer=0.0).fit(h_cc[["os_years", "os_event", "ipi_score", "age", "is_MHG", "is_ABC",
                                                  "GCB_LightZone_Diff", "IDX_CD20_minus_FCGR2B", "Axis1", "Axis2_CD58"]], "os_years", "os_event")

    hmrn_inc_rows = [
        {"Model": "Clinical_Base (IPI+Age+MHG+ABC)", "N": len(h_cc), "Events": int(h_cc["os_event"].sum()),
         "Harrell_C_FullFU": round(m_base.concordance_index_, 4), "Delta_C": 0.0,
         "LRT_Chi2_vs_Base": 0.0, "LRT_df": 0, "LRT_P_vs_Base": np.nan},
        {"Model": "+ CD58 Alone", "N": len(h_cc), "Events": int(h_cc["os_event"].sum()),
         "Harrell_C_FullFU": round(m_cd58.concordance_index_, 4), "Delta_C": round(m_cd58.concordance_index_ - m_base.concordance_index_, 4),
         "LRT_Chi2_vs_Base": round(2 * (m_cd58.log_likelihood_ - m_base.log_likelihood_), 3), "LRT_df": 1,
         "LRT_P_vs_Base": round(float(1 - stats.chi2.cdf(max(2 * (m_cd58.log_likelihood_ - m_base.log_likelihood_), 0), df=1)), 5)},
        {"Model": "+ Dual-Axis (Axis1 + CD58)", "N": len(h_cc), "Events": int(h_cc["os_event"].sum()),
         "Harrell_C_FullFU": round(m_dual.concordance_index_, 4), "Delta_C": round(m_dual.concordance_index_ - m_base.concordance_index_, 4),
         "LRT_Chi2_vs_Base": round(2 * (m_dual.log_likelihood_ - m_base.log_likelihood_), 3), "LRT_df": 2,
         "LRT_P_vs_Base": round(float(1 - stats.chi2.cdf(max(2 * (m_dual.log_likelihood_ - m_base.log_likelihood_), 0), df=2)), 5)},
        {"Model": "+ 4-Feature Exploratory Panel (+GCB-LZ + CD20/FCGR2B)", "N": len(h_cc), "Events": int(h_cc["os_event"].sum()),
         "Harrell_C_FullFU": round(m_full.concordance_index_, 4), "Delta_C": round(m_full.concordance_index_ - m_base.concordance_index_, 4),
         "LRT_Chi2_vs_Base": round(2 * (m_full.log_likelihood_ - m_base.log_likelihood_), 3), "LRT_df": 4,
         "LRT_P_vs_Base": round(float(1 - stats.chi2.cdf(max(2 * (m_full.log_likelihood_ - m_base.log_likelihood_), 0), df=4)), 5)},
    ]
    pd.DataFrame(hmrn_inc_rows).to_csv(TABLES / "ST10_HMRN_incremental_models.csv", index=False)

    hmrn_tier_rows = []
    for t in ["Tier1_GCHOP_Favored", "Tier2_Intermediate", "Tier3_RCHOP_Favored"]:
        sub = hmrn[hmrn["Tier"] == t]
        km = KaplanMeierFitter().fit(sub["os_years"], sub["os_event"])
        hmrn_tier_rows.append({
            "Cohort": "UK_HMRN_RCHOP (Single-Arm)", "Tier": t, "N": len(sub), "Events": int(sub["os_event"].sum()),
            "OS_3yr_%": round(float(km.predict(3.0)) * 100, 1),
            "OS_5yr_%": round(float(km.predict(5.0)) * 100, 1),
        })
    pd.DataFrame(hmrn_tier_rows).to_csv(TABLES / "ST10_HMRN_tier_survival.csv", index=False)

    h_cc["risk3_base"] = 1.0 - m_base.predict_survival_function(h_cc, times=[3.0]).iloc[0].values
    h_cc["risk3_dual"] = 1.0 - m_dual.predict_survival_function(h_cc, times=[3.0]).iloc[0].values
    h_cc["risk3_full"] = 1.0 - m_full.predict_survival_function(h_cc, times=[3.0]).iloc[0].values
    dca = compute_dca_survival(h_cc, "os_years", "os_event", "risk3_base", 3.0).rename(columns={"NB_Model": "NB_ClinicalBase"})
    dca["NB_PlusDualAxis"] = compute_dca_survival(h_cc, "os_years", "os_event", "risk3_dual", 3.0)["NB_Model"]
    dca["NB_Plus4FeatPanel"] = compute_dca_survival(h_cc, "os_years", "os_event", "risk3_full", 3.0)["NB_Model"]
    dca.to_csv(TABLES / "14_HMRN_3yr_DCA.csv", index=False)

    # =========================================================================
    # 4. LLMPP HISTORICAL CONFOUNDING AUDIT
    # =========================================================================
    llmpp["is_ABC"] = (llmpp["coo"] == "ABC").astype(int)
    auc_sep = float(roc_auc_score(llmpp["is_rchop"], -llmpp["S_dual"]))
    d_l = llmpp[["os_years", "os_event", "S_dual", "Tier", "is_rchop", "is_ABC", "age"]].dropna().copy()
    d_l["Sx"] = d_l["S_dual"] * d_l["is_rchop"]
    c_l_cont = CoxPHFitter(penalizer=0.0).fit(d_l[["os_years", "os_event", "S_dual", "is_rchop", "Sx", "is_ABC", "age"]], "os_years", "os_event")
    d_l["T1"] = (d_l["Tier"] == "Tier1_GCHOP_Favored").astype(int)
    d_l["T3"] = (d_l["Tier"] == "Tier3_RCHOP_Favored").astype(int)
    d_l["T1x"] = d_l["T1"] * d_l["is_rchop"]
    d_l["T3x"] = d_l["T3"] * d_l["is_rchop"]
    c_l0 = CoxPHFitter(penalizer=0.0).fit(d_l[["os_years", "os_event", "T1", "T3", "is_rchop", "is_ABC", "age"]], "os_years", "os_event")
    c_l1 = CoxPHFitter(penalizer=0.0).fit(d_l[["os_years", "os_event", "T1", "T3", "is_rchop", "T1x", "T3x", "is_ABC", "age"]], "os_years", "os_event")
    p_l_2df = float(1 - stats.chi2.cdf(max(2 * (c_l1.log_likelihood_ - c_l0.log_likelihood_), 0), df=2))

    ct_l = pd.crosstab(llmpp["Tier"], llmpp["arm"])
    llmpp_audit = pd.DataFrame([{
        "Cohort": "LLMPP (GSE10846, Historical CHOP vs R-CHOP)",
        "N_Total": len(llmpp),
        "AUC_negSdual_Separating_RCHOP_vs_CHOP": round(auc_sep, 3),
        "Tier1_RCHOP_vs_CHOP": f"{ct_l.loc['Tier1_GCHOP_Favored','R-CHOP']} vs {ct_l.loc['Tier1_GCHOP_Favored','CHOP']}",
        "Tier2_RCHOP_vs_CHOP": f"{ct_l.loc['Tier2_Intermediate','R-CHOP']} vs {ct_l.loc['Tier2_Intermediate','CHOP']}",
        "Tier3_RCHOP_vs_CHOP": f"{ct_l.loc['Tier3_RCHOP_Favored','R-CHOP']} vs {ct_l.loc['Tier3_RCHOP_Favored','CHOP']}",
        "Cont_Interaction_HR": round(float(c_l_cont.summary.loc["Sx", "exp(coef)"]), 3),
        "Cont_Interaction_CI95": f"{c_l_cont.summary.loc['Sx','exp(coef) lower 95%']:.3f}-{c_l_cont.summary.loc['Sx','exp(coef) upper 95%']:.3f}",
        "Cont_Interaction_P": round(float(c_l_cont.summary.loc["Sx", "p"]), 4),
        "Tier_2df_LRT_P": round(p_l_2df, 4),
        "Conclusion": "Severe era/batch separation (AUC=0.810); NOT valid for treatment-interaction validation; R-CHOP arm retained only in external CD58 OS meta-analysis.",
    }])
    llmpp_audit.to_csv(TABLES / "ST10_LLMPP_confounding_audit.csv", index=False)
    print("\n=== LLMPP Confounding Audit ===")
    print(llmpp_audit.to_string(index=False))

    # =========================================================================
    # 5. LYSA REGIMEN-SPECIFIC & NO-R-MINI-CHOP SENSITIVITY AUDIT
    # =========================================================================
    lysa["is_ABC"] = lysa["coo"].str.upper().str.contains("ABC|NON", na=False).astype(int)
    lysa_rows = []
    for sub_lbl, d_sub in [
        ("All R-ACVBP-based (n=82) vs R-CHOP-like (n=122)", lysa[lysa["arm"].isin(["R-ACVBP", "R-CHOP"])].copy()),
        ("Excl R-Mini-CHOP21: R-ACVBP-based (n=82) vs R-CHOP21/14 (n=109)", lysa[lysa["arm_raw"].isin(["R-ACVBP+Conso", "R-ACVBP+ASCT", "R-CHOP21", "R-CHOP14"])].copy()),
        ("Primary Conso Only: R-ACVBP+Conso (n=71) vs R-CHOP21/14 (n=109)", lysa[lysa["arm_raw"].isin(["R-ACVBP+Conso", "R-CHOP21", "R-CHOP14"])].copy()),
    ]:
        d_sub["is_racvbp"] = (d_sub["arm"] == "R-ACVBP").astype(int)
        for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
            d_f = d_sub[[tc, ec, "S_dual", "is_racvbp", "ipi_score", "age", "is_ABC"]].dropna().copy()
            d_f["Sx"] = d_f["S_dual"] * d_f["is_racvbp"]
            c_i = CoxPHFitter(penalizer=0.001).fit(d_f, tc, ec)
            lysa_rows.append({
                "LYSA_Comparison": sub_lbl, "Endpoint": ep, "N": len(d_f), "Events": int(d_f[ec].sum()),
                "Cont_Sdual_x_Regimen_HR": round(float(c_i.summary.loc["Sx", "exp(coef)"]), 3),
                "CI95_Lo": round(float(c_i.summary.loc["Sx", "exp(coef) lower 95%"]), 3),
                "CI95_Hi": round(float(c_i.summary.loc["Sx", "exp(coef) upper 95%"]), 3),
                "P_Interaction": round(float(c_i.summary.loc["Sx", "p"]), 4),
            })
    lysa_sens = pd.DataFrame(lysa_rows)
    lysa_sens.to_csv(TABLES / "ST10_LYSA_regimen_sensitivity.csv", index=False)
    print("\n=== LYSA Regimen-Specific Sensitivity ===")
    print(lysa_sens.to_string(index=False))

    # Keep descriptive per-tier breakdown table cleanly labeled as descriptive/exploratory
    trans_rows = []
    for t in ["Tier1_GCHOP_Favored", "Tier2_Intermediate", "Tier3_RCHOP_Favored"]:
        sub = lysa[lysa["arm_raw"].isin(["R-ACVBP+Conso", "R-ACVBP+ASCT", "R-CHOP21", "R-CHOP14"]) & (lysa["Tier"] == t)].copy()
        sub["is_racvbp"] = (sub["arm"] == "R-ACVBP").astype(int)
        for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
            d = sub[[tc, ec, "is_racvbp", "ipi_score", "age", "is_ABC", "arm"]].dropna()
            e_g = d[d["arm"] == "R-ACVBP"]; c_g = d[d["arm"] == "R-CHOP"]
            if len(e_g) < 6 or len(c_g) < 6:
                continue
            cph = CoxPHFitter(penalizer=0.02).fit(d[[tc, ec, "is_racvbp", "ipi_score", "age", "is_ABC"]], tc, ec)
            trans_rows.append({
                "Cohort": "LYSA_ExclMiniCHOP (Exploratory)", "Endpoint": ep, "Tier": t,
                "N_Exp": len(e_g), "N_Ctrl": len(c_g),
                "Rate3yr_Exp_%": round(float(KaplanMeierFitter().fit(e_g[tc], e_g[ec]).predict(3.0)) * 100, 1),
                "Rate3yr_Ctrl_%": round(float(KaplanMeierFitter().fit(c_g[tc], c_g[ec]).predict(3.0)) * 100, 1),
                "Adj_HR_Exp_vs_Ctrl": round(float(cph.summary.loc["is_racvbp", "exp(coef)"]), 3),
                "CI95_Low": round(float(cph.summary.loc["is_racvbp", "exp(coef) lower 95%"]), 3),
                "CI95_High": round(float(cph.summary.loc["is_racvbp", "exp(coef) upper 95%"]), 3),
                "P_Adj": round(float(cph.summary.loc["is_racvbp", "p"]), 4),
            })
    pd.DataFrame(trans_rows).to_csv(TABLES / "15_CrossCohort_LLMPP_LYSA_by_Tier.csv", index=False)
    print("\n[DONE] Audited Tables 1A, 1B, HMRN, LLMPP confounding audit, and LYSA sensitivity saved.")


if __name__ == "__main__":
    main()
