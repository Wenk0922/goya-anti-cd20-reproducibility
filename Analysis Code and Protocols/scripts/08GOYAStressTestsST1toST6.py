"""
08GOYAStressTestsST1toST6.py
Comprehensive, audited GOYA Phase III RCT (GSE125966) primary & sensitivity analysis suite:
  - Outcome-blind expression QC audit (identifying degenerate profile GSM3586962 -> Primary QC-clean N=552,
    Strict-detection QC N=548, Full GEO N=553, True complete COO N=537 / N=538).
  - Exact official Yoshihara et al. (2013) ESTIMATE ssGSEA (141 stromal + 141 immune on 10,391 common genes).
  - Exact official Ennishi et al. (2019) 104-gene DHITsig weighted linear predictor (PRPS weights) +
    accurately named alternative-module sensitivity analyses.
  - Unpenalized & lightly penalized multivariable Cox interaction models with explicit COO missingness
    and GOYA randomization strata (IPI, planned cycles, region).
  - Formal 2-df 3-tier LRT, 3-way multiplicative interaction test (Axis1 x CD58 x Tx),
    unpenalized 3-knot RCS (linear Wald, 2-df spline LRT, 1-df nonlinearity LRT),
    1,000x consistent bootstrap (all draws + convergence counts saved),
    1,000x stratified treatment-arm permutation test (trial strata IPI x Cycles x Region & IPI x COO),
    lifelines rank-time PH diagnostic test,
    36-month (primary) & 48-month (sensitivity) per-tier RMST / absolute survival rate / at-risk counts,
    and 3,000x joint stratified bootstrap evaluation of the FIXED 3-tier rule vs Treat-All R-CHOP & Treat-All G-CHOP.
"""
import warnings
warnings.filterwarnings("ignore")

import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from lifelines.utils import restricted_mean_survival_time
from importlib import import_module

scr = import_module("03AntiCD20InteractionScreen")
ext = import_module("ExternalSignatures")

PROJ = Path(__file__).resolve().parent.parent
CLEAN = PROJ / "data" / "clean"
TABLES = PROJ / "results" / "tables"

# Alternative published-module sensitivity gene sets (explicitly named as alternative modules,
# distinct from exact official Ennishi 104-gene DHITsig computed via ExternalSignatures.py)
ALT_PROLIF_MODULE = [
    "MYC", "BCL6", "MKI67", "TOP2A", "CCNA2", "CCNB1", "CCNB2", "CDK1",
    "BUB1", "BUB1B", "CDC20", "CENPF", "AURKA", "AURKB", "BIRC5", "EZH2",
    "TCF3", "FOXM1", "RRM2", "UBE2C", "PCNA", "MCM2", "MCM4", "MCM6", "HMMR", "NUSAP1"
]
ALT_HOST_MODULE = [
    "FN1", "SPARC", "COL1A1", "COL1A2", "COL3A1", "COL6A1", "COL6A2", "COL6A3",
    "MMP2", "MMP9", "CTSK", "LUM", "DCN", "THBS2",
    "HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "CD74", "CIITA",
    "C1QA", "C1QB", "C1QC", "C1R", "C1S", "C3", "CD68", "CSF1R", "CD3D", "CD8A", "NKG7", "GZMA"
]


def zscore_sig(expr_z: pd.DataFrame, genes: list[str]) -> pd.Series:
    present = [g for g in genes if g in expr_z.index]
    s = expr_z.loc[present].mean(axis=0)
    return (s - s.mean()) / (s.std() + 1e-12)


def reverse_km_median(time_arr, event_arr) -> float:
    """Schemper & Smith (1996) reverse Kaplan-Meier median follow-up."""
    km = KaplanMeierFitter().fit(time_arr, 1 - np.asarray(event_arr, dtype=int))
    return float(km.median_survival_time_)


def rmst_and_rate_one_arm(t, e, tau=3.0):
    """Exact RMST, Greenwood SE, and survival probability at horizon tau (years)."""
    km = KaplanMeierFitter().fit(t, e)
    rmst_val = float(restricted_mean_survival_time(km, t=tau))
    rate_val = float(km.predict(tau))
    sf = km.survival_function_["KM_estimate"]
    times = sf.index.values
    vals = sf.values
    ev_tbl = km.event_table
    mask_t = ev_tbl.index.values <= tau
    t_ev = ev_tbl.index.values[mask_t]
    d = ev_tbl["observed"].values[mask_t]
    n = ev_tbl["at_risk"].values[mask_t]
    grid_t = np.append(times[times < tau], tau)
    idx_right = np.clip(np.searchsorted(times, grid_t[:-1], side="right") - 1, 0, len(vals) - 1)
    s_step = vals[idx_right]
    areas = s_step * np.diff(grid_t)
    var_rmst = 0.0
    for ti, di, ni in zip(t_ev, d, n):
        if di > 0 and ni > di:
            rem = np.sum(areas[grid_t[:-1] >= ti])
            var_rmst += (rem ** 2) * (di / (ni * (ni - di)))
    at_risk_tau = int(np.sum(np.asarray(t) >= tau))
    return rmst_val, np.sqrt(max(var_rmst, 1e-12)), rate_val, at_risk_tau


def fast_km_rmst_and_rate(times: np.ndarray, events: np.ndarray, tau: float) -> tuple[float, float]:
    """Ultra-fast exact Kaplan-Meier RMST (years) and S(tau) for 3,000x bootstrap."""
    order = np.argsort(times, kind="mergesort")
    t_s = times[order]
    e_s = events[order]
    n = len(t_s)
    if n == 0:
        return np.nan, np.nan
    # Event times <= tau
    uniq_t, first_idx = np.unique(t_s, return_index=True)
    S = 1.0
    prev_t = 0.0
    area = 0.0
    for k, ut in enumerate(uniq_t):
        if ut > tau:
            break
        area += S * (ut - prev_t)
        start = first_idx[k]
        end = first_idx[k + 1] if k + 1 < len(uniq_t) else n
        at_risk = n - start
        d_k = np.sum(e_s[start:end])
        if d_k > 0 and at_risk > 0:
            S *= (1.0 - d_k / at_risk)
        prev_t = ut
    if prev_t < tau:
        area += S * (tau - prev_t)
    return area, S


def rcs_basis(x: np.ndarray, knots: list[float]):
    """Harrell 3-knot Restricted Cubic Spline basis -> returns [x, rcs1]."""
    k1, k2, k3 = knots
    def pos3(u): return np.maximum(u, 0.0) ** 3
    denom = (k3 - k1) ** 2
    rcs1 = (pos3(x - k1) - pos3(x - k2) * (k3 - k1) / (k3 - k2) + pos3(x - k3) * (k2 - k1) / (k3 - k2)) / denom
    return x, rcs1


def _run_boot_chunk(args):
    d, tc, ec, covs_m1, draw_ids, seed = args
    rng = np.random.default_rng(seed)
    n_obs = len(d)
    out = []
    n_fail = 0
    for draw_id in draw_ids:
        idx = rng.integers(0, n_obs, size=n_obs)
        db = d.iloc[idx]
        valid_c = [c for c in covs_m1 if db[c].nunique() > 1]
        try:
            cp = CoxPHFitter(penalizer=0.001).fit(db[[tc, ec, "S_dual", "is_gchop", "S_x_Tx"] + valid_c], tc, ec)
            out.append((draw_id, float(cp.summary.loc["S_x_Tx", "exp(coef)"])))
        except Exception:
            n_fail += 1
    return out, n_fail


def _run_perm_chunk(args):
    base_c, tc, ec, tx_orig, s_vals, strata_idx, n_iter, seed = args
    rng = np.random.default_rng(seed)
    df_w = base_c.copy()
    zs = []
    for _ in range(n_iter):
        tx_p = tx_orig.copy()
        for idx in strata_idx:
            if len(idx) > 1:
                tx_p[idx] = rng.permutation(tx_p[idx])
        df_w["is_gchop"] = tx_p
        df_w["Sx"] = s_vals * tx_p
        try:
            cp = CoxPHFitter(penalizer=0.001).fit(df_w, tc, ec)
            zs.append(abs(float(cp.summary.loc["Sx", "z"])))
        except Exception:
            pass
    return zs


def score_goya_subset(clin_sub: pd.DataFrame, expr_sub: pd.DataFrame, label: str) -> pd.DataFrame:
    """Score locked dual-axis, official ESTIMATE ssGSEA, official Ennishi 104-gene DHITsig, and benchmarks from raw genes."""
    c = clin_sub.copy()
    c["is_ABC"] = (c["coo"] == "ABC").astype(int)
    c["is_GCB"] = (c["coo"] == "GCB").astype(int)
    c["is_Unclass"] = (c["coo"] == "UNCLASSIFIED").astype(int)
    c["is_COO_miss"] = c["coo"].isna().astype(int)

    stds = expr_sub.std(axis=1)
    e_valid = expr_sub.loc[stds > 1e-8]
    e_z = e_valid.sub(e_valid.mean(axis=1), axis=0).div(e_valid.std(axis=1), axis=0)

    s, _ = scr.score_signatures(expr_sub, label)
    a1_raw = s[["MHC_II_Presentation", "Complement_Classical", "Macrophage_ADCP", "NK_ADCC_Effector"]].mean(axis=1) - s["DarkZone_MHG_Prolif"]
    s["Axis1"] = (a1_raw - a1_raw.mean()) / a1_raw.std()
    s["Axis2_CD58"] = (s["GENE_CD58"] - s["GENE_CD58"].mean()) / s["GENE_CD58"].std()
    sd_raw = s["Axis1"] - s["Axis2_CD58"]
    s["S_dual"] = (sd_raw - sd_raw.mean()) / sd_raw.std()

    s["FCGR2B"] = s["GENE_FCGR2B"]
    s["CD274"] = s["GENE_CD274"]
    s["MS4A1"] = s["GENE_MS4A1"]
    s["Macro_Score"] = s["Macrophage_ADCP"]
    s["Macro_Low_Tert"] = (s["Macrophage_ADCP"] < s["Macrophage_ADCP"].quantile(1 / 3)).astype(float)
    s["Macro_Low_Med"] = (s["Macrophage_ADCP"] < s["Macrophage_ADCP"].median()).astype(float)

    # 1. Exact official Yoshihara 2013 ESTIMATE ssGSEA
    est_df, est_meta = ext.compute_official_estimate_ssgsea(expr_sub, is_affymetrix=False)
    print(f"  [{label}] Official ESTIMATE ssGSEA matched: common={est_meta['n_common_genes']}, "
          f"stromal={est_meta['n_stromal_matched']}/{est_meta['n_stromal_total']}, "
          f"immune={est_meta['n_immune_matched']}/{est_meta['n_immune_total']}")

    # 2. Exact official Ennishi 2019 104-gene DHITsig
    dhit_s, dhit_meta = ext.compute_official_ennishi_dhitsig(expr_sub)
    print(f"  [{label}] Official Ennishi 2019 DHITsig matched: {dhit_meta['n_matched']}/{dhit_meta['n_total']} "
          f"(+{dhit_meta['n_pos_weights']}/-{dhit_meta['n_neg_weights']})")
    s["Ennishi104_DHITsig"] = dhit_s
    s_en_raw = (-dhit_s) - s["Axis2_CD58"]
    s["S_dual_Ennishi104_CD58"] = (s_en_raw - s_en_raw.mean()) / s_en_raw.std()

    # 3. Alternative published-module sensitivity (custom 26-gene prolif & 33-gene host + CD58)
    alt_dz = zscore_sig(e_z, ALT_PROLIF_MODULE)
    alt_host = zscore_sig(e_z, ALT_HOST_MODULE)
    alt_a1 = alt_host - alt_dz
    alt_a1 = (alt_a1 - alt_a1.mean()) / alt_a1.std()
    s["Alt_Axis1"] = alt_a1
    s_alt_raw = alt_a1 - s["Axis2_CD58"]
    s["S_dual_AltModules"] = (s_alt_raw - s_alt_raw.mean()) / s_alt_raw.std()

    # Keep backwards-compatible alias column while preserving exact official ssGSEA
    df = c.join(s[["Axis1", "Axis2_CD58", "S_dual", "FCGR2B", "CD274", "MS4A1",
                   "Macro_Score", "Macro_Low_Tert", "Macro_Low_Med",
                   "Ennishi104_DHITsig", "S_dual_Ennishi104_CD58",
                   "Alt_Axis1", "S_dual_AltModules"]]).join(est_df).copy()
    df["TumorPurity_Proxy"] = df["ESTIMATE_RelPurity_z"]
    df["S_dual_External"] = df["S_dual_Ennishi104_CD58"]

    # Fixed median-split 3-Tier & equal Tertiles within this analytic cohort
    m1 = df["Axis1"].median()
    m2 = df["Axis2_CD58"].median()
    df["Tier"] = np.select(
        [(df["Axis1"] >= m1) & (df["Axis2_CD58"] < m2),
         (df["Axis1"] < m1) & (df["Axis2_CD58"] >= m2)],
        ["Tier1_GCHOP_Favored", "Tier3_RCHOP_Favored"],
        default="Tier2_Intermediate"
    )
    df["Quadrant"] = np.where(df["Axis1"] >= m1, "EffHigh", "EffLow") + "_" + np.where(df["Axis2_CD58"] >= m2, "CD58High", "CD58Low")
    df["Tier_Ord"] = df["Tier"].map({"Tier1_GCHOP_Favored": 1, "Tier2_Intermediate": 0, "Tier3_RCHOP_Favored": -1})
    q33, q67 = df["S_dual"].quantile([1 / 3, 2 / 3])
    df["Tertile"] = pd.cut(df["S_dual"], [-np.inf, q33, q67, np.inf],
                           labels=["T1_RCHOP_Favored", "T2_Intermediate", "T3_GCHOP_Favored"])
    return df


def eval_fixed_rule_bootstrap(df: pd.DataFrame, cohort_lbl: str, n_boot: int = 3000, seed: int = 2026) -> pd.DataFrame:
    """
    Evaluate EXACT fixed 3-tier dual-axis rule (Tier 1 -> G-CHOP; Tier 2 & Tier 3 -> R-CHOP; ~20.1% G)
    vs Treat-All R-CHOP (0% G), Treat-All G-CHOP (100% G), AND Simple CD58-Low->G rule (50.0% G)
    using 3,000x joint stratified bootstrap across the 8 (Quadrant x Arm) cells so shared-patient
    variance is properly accounted for across all policy contrasts.
    """
    rng = np.random.default_rng(seed)
    quads = ["EffHigh_CD58Low", "EffHigh_CD58High", "EffLow_CD58Low", "EffLow_CD58High"]
    quad_w = np.array([(df["Quadrant"] == q).mean() for q in quads])
    # Dual-axis rule: only EffHigh_CD58Low (Tier 1) -> G (1), rest -> R (0)
    dual_arm = [1, 0, 0, 0]
    # Simple CD58-Low rule: EffHigh_CD58Low & EffLow_CD58Low -> G (1), CD58High -> R (0)
    cd58_arm = [1, 0, 1, 0]
    pct_g_dual = round(100.0 * float(quad_w[0]), 1)
    pct_g_cd58 = round(100.0 * float(quad_w[0] + quad_w[2]), 1)

    rows = []
    for tau_yr, tau_m in [(3.0, 36), (4.0, 48)]:
        for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
            cells = {}
            for qi, qname in enumerate(quads):
                for a in [0, 1]:
                    sub = df[(df["Quadrant"] == qname) & (df["is_gchop"] == a)]
                    cells[(qi, a)] = (sub[tc].values.astype(float), sub[ec].values.astype(int))

            def compute_policy_metrics(cell_data):
                rmst_r = rmst_g = rmst_dual = rmst_c58 = 0.0
                rate_r = rate_g = rate_dual = rate_c58 = 0.0
                for qi in range(4):
                    w = quad_w[qi]
                    r0, s0 = fast_km_rmst_and_rate(*cell_data[(qi, 0)], tau_yr)
                    r1, s1 = fast_km_rmst_and_rate(*cell_data[(qi, 1)], tau_yr)
                    rmst_r += w * r0
                    rmst_g += w * r1
                    rmst_dual += w * (r1 if dual_arm[qi] == 1 else r0)
                    rmst_c58 += w * (r1 if cd58_arm[qi] == 1 else r0)
                    rate_r += w * s0
                    rate_g += w * s1
                    rate_dual += w * (s1 if dual_arm[qi] == 1 else s0)
                    rate_c58 += w * (s1 if cd58_arm[qi] == 1 else s0)
                return (rmst_dual * 12, rmst_r * 12, rmst_g * 12, rmst_c58 * 12,
                        rate_dual * 100, rate_r * 100, rate_g * 100, rate_c58 * 100)

            obs = compute_policy_metrics(cells)
            boot_arr = np.zeros((n_boot, 8), dtype=float)
            for b in range(n_boot):
                b_cells = {}
                for k, (ta, ea) in cells.items():
                    idx = rng.integers(0, len(ta), size=len(ta))
                    b_cells[k] = (ta[idx], ea[idx])
                boot_arr[b] = compute_policy_metrics(b_cells)

            d_rmst_r = boot_arr[:, 0] - boot_arr[:, 1]
            d_rmst_g = boot_arr[:, 0] - boot_arr[:, 2]
            d_rmst_c = boot_arr[:, 0] - boot_arr[:, 3]
            d_rate_r = boot_arr[:, 4] - boot_arr[:, 5]
            d_rate_g = boot_arr[:, 4] - boot_arr[:, 6]
            d_rate_c = boot_arr[:, 4] - boot_arr[:, 7]

            rows.append({
                "Cohort_Set": cohort_lbl,
                "N": len(df),
                "Horizon_Mo": tau_m,
                "Endpoint": ep,
                "N_Boot": n_boot,
                "Pct_GCHOP_DualRule_%": pct_g_dual,
                "Pct_GCHOP_CD58LowRule_%": pct_g_cd58,
                "RMST_FixedRule_mo": round(obs[0], 3),
                "RMST_AllR_mo": round(obs[1], 3),
                "RMST_AllG_mo": round(obs[2], 3),
                "RMST_CD58LowRule_mo": round(obs[3], 3),
                "Delta_RMST_vs_AllR_mo": round(obs[0] - obs[1], 3),
                "Delta_RMST_vs_AllR_CI95_Lo": round(float(np.percentile(d_rmst_r, 2.5)), 3),
                "Delta_RMST_vs_AllR_CI95_Hi": round(float(np.percentile(d_rmst_r, 97.5)), 3),
                "Delta_RMST_vs_AllG_mo": round(obs[0] - obs[2], 3),
                "Delta_RMST_vs_AllG_CI95_Lo": round(float(np.percentile(d_rmst_g, 2.5)), 3),
                "Delta_RMST_vs_AllG_CI95_Hi": round(float(np.percentile(d_rmst_g, 97.5)), 3),
                "Delta_RMST_vs_CD58Low_mo": round(obs[0] - obs[3], 3),
                "Delta_RMST_vs_CD58Low_CI95_Lo": round(float(np.percentile(d_rmst_c, 2.5)), 3),
                "Delta_RMST_vs_CD58Low_CI95_Hi": round(float(np.percentile(d_rmst_c, 97.5)), 3),
                "Rate_FixedRule_%": round(obs[4], 2),
                "Rate_AllR_%": round(obs[5], 2),
                "Rate_AllG_%": round(obs[6], 2),
                "Rate_CD58LowRule_%": round(obs[7], 2),
                "Delta_Rate_vs_AllR_%": round(obs[4] - obs[5], 2),
                "Delta_Rate_vs_AllR_CI95_Lo": round(float(np.percentile(d_rate_r, 2.5)), 2),
                "Delta_Rate_vs_AllR_CI95_Hi": round(float(np.percentile(d_rate_r, 97.5)), 2),
                "Delta_Rate_vs_AllG_%": round(obs[4] - obs[6], 2),
                "Delta_Rate_vs_AllG_CI95_Lo": round(float(np.percentile(d_rate_g, 2.5)), 2),
                "Delta_Rate_vs_AllG_CI95_Hi": round(float(np.percentile(d_rate_g, 97.5)), 2),
                "Delta_Rate_vs_CD58Low_%": round(obs[4] - obs[7], 2),
                "Delta_Rate_vs_CD58Low_CI95_Lo": round(float(np.percentile(d_rate_c, 2.5)), 2),
                "Delta_Rate_vs_CD58Low_CI95_Hi": round(float(np.percentile(d_rate_c, 97.5)), 2),
            })
    return pd.DataFrame(rows)


def compute_tier_table_with_boot(df: pd.DataFrame, cohort_lbl: str, n_boot: int = 3000, seed: int = 2026) -> pd.DataFrame:
    """Per-tier N, events, at-risk counts, adjusted HR, 36m/48m KM rate diff + bootstrap 95% CI, and RMST diff."""
    rng = np.random.default_rng(seed)
    rows = []
    for tau_yr, tau_m in [(3.0, 36), (4.0, 48)]:
        for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
            for grp_col, grp_vals in [
                ("All", ["All"]),
                ("Tier", ["Tier1_GCHOP_Favored", "Tier2_Intermediate", "Tier3_RCHOP_Favored"]),
                ("Tertile", ["T3_GCHOP_Favored", "T2_Intermediate", "T1_RCHOP_Favored"]),
            ]:
                for gv in grp_vals:
                    sub = df if grp_col == "All" else df[df[grp_col] == gv]
                    g = sub[sub["arm"] == "G-CHOP"]
                    r = sub[sub["arm"] == "R-CHOP"]
                    rg, seg, sg, arg = rmst_and_rate_one_arm(g[tc], g[ec], tau=tau_yr)
                    rr, ser, sr, arr = rmst_and_rate_one_arm(r[tc], r[ec], tau=tau_yr)
                    diff_rmst = (rg - rr) * 12.0
                    se_rmst = np.sqrt(seg ** 2 + ser ** 2) * 12.0
                    p_rmst = 2 * (1 - stats.norm.cdf(abs(diff_rmst / max(se_rmst, 1e-12))))
                    p_lr = float(logrank_test(g[tc], r[tc], g[ec], r[ec]).p_value)

                    # Adjusted HR within stratum (consistent covariates)
                    covs = ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"]
                    d_cox = sub[[tc, ec, "is_gchop"] + covs].dropna().copy()
                    valid_c = [c for c in covs if d_cox[c].nunique() > 1]
                    cph = CoxPHFitter(penalizer=0.001).fit(d_cox[[tc, ec, "is_gchop"] + valid_c], tc, ec)
                    hr = float(cph.summary.loc["is_gchop", "exp(coef)"])
                    hr_lo = float(cph.summary.loc["is_gchop", "exp(coef) lower 95%"])
                    hr_hi = float(cph.summary.loc["is_gchop", "exp(coef) upper 95%"])
                    p_cox = float(cph.summary.loc["is_gchop", "p"])

                    # 3,000x bootstrap for absolute survival rate diff and RMST diff
                    tg, eg = g[tc].values.astype(float), g[ec].values.astype(int)
                    tr, er = r[tc].values.astype(float), r[ec].values.astype(int)
                    b_drate = np.zeros(n_boot)
                    b_drmst = np.zeros(n_boot)
                    for b in range(n_boot):
                        ig = rng.integers(0, len(tg), size=len(tg))
                        ir = rng.integers(0, len(tr), size=len(tr))
                        r1b, s1b = fast_km_rmst_and_rate(tg[ig], eg[ig], tau_yr)
                        r0b, s0b = fast_km_rmst_and_rate(tr[ir], er[ir], tau_yr)
                        b_drate[b] = (s1b - s0b) * 100.0
                        b_drmst[b] = (r1b - r0b) * 12.0

                    rows.append({
                        "Cohort_Set": cohort_lbl,
                        "Horizon_Mo": tau_m,
                        "Endpoint": ep,
                        "Stratification": grp_col,
                        "Subgroup": gv,
                        "N_G": len(g), "Ev_G": int(g[ec].sum()), "AtRisk_G": arg,
                        "N_R": len(r), "Ev_R": int(r[ec].sum()), "AtRisk_R": arr,
                        "Adj_HR_G_vs_R": round(hr, 3),
                        "Adj_HR_CI95_Lo": round(hr_lo, 3),
                        "Adj_HR_CI95_Hi": round(hr_hi, 3),
                        "P_Adj_Cox": round(p_cox, 5),
                        "P_LogRank": round(p_lr, 5),
                        "KM_Rate_G_%": round(sg * 100, 1),
                        "KM_Rate_R_%": round(sr * 100, 1),
                        "AbsDiff_Rate_%": round((sg - sr) * 100, 1),
                        "AbsDiff_Rate_CI95_Lo": round(float(np.percentile(b_drate, 2.5)), 1),
                        "AbsDiff_Rate_CI95_Hi": round(float(np.percentile(b_drate, 97.5)), 1),
                        "RMST_G_mo": round(rg * 12, 2),
                        "RMST_R_mo": round(rr * 12, 2),
                        "Diff_G_minus_R_mo": round(diff_rmst, 2),
                        "SE_Greenwood_mo": round(se_rmst, 2),
                        "Delta_RMST_CI95_Lo": round(float(np.percentile(b_drmst, 2.5)), 2),
                        "Delta_RMST_CI95_Hi": round(float(np.percentile(b_drmst, 97.5)), 2),
                        "P_RMST_Greenwood": round(p_rmst, 4),
                    })
    return pd.DataFrame(rows)


def main():
    c125 = pd.read_csv(CLEAN / "GSE125966_clinical.csv", index_col=0)
    e125 = pd.read_pickle(CLEAN / "GSE125966_expr.pkl")

    # =========================================================================
    # 0. OUTCOME-BLIND EXPRESSION QC AUDIT (ALL 553 GEO SAMPLES)
    # =========================================================================
    print("================ 0. GOYA OUTCOME-BLIND EXPRESSION QC AUDIT ================")
    mins = e125.min(axis=0)
    pct_at_min = (e125.eq(mins, axis=1)).mean(axis=0) * 100.0
    iqr_vals = e125.quantile(0.75, axis=0) - e125.quantile(0.25, axis=0)
    med_prof = e125.median(axis=1)
    corr_med = e125.apply(lambda col: col.corr(med_prof), axis=0)
    n_gt0 = (e125 > 0).sum(axis=0)

    qc_df = pd.DataFrame({
        "pct_at_min": pct_at_min.round(3),
        "iqr": iqr_vals.round(4),
        "corr_to_cohort_median": corr_med.round(4),
        "n_genes_gt0": n_gt0,
        "median_log2cpm": e125.median(axis=0).round(4),
    }, index=e125.columns)
    qc_df.index.name = "sample_id"
    # Primary outcome-blind QC rule: exclude degenerate flat profiles (IQR < 1.0 or corr < 0.60 or pct_at_min > 70%)
    qc_df["qc_primary_pass_552"] = (qc_df["iqr"] >= 1.0) & (qc_df["corr_to_cohort_median"] >= 0.60) & (qc_df["pct_at_min"] <= 70.0)
    # Stricter FFPE detection sensitivity rule: additionally require pct_at_min <= 50%
    qc_df["qc_strict_pass_548"] = qc_df["qc_primary_pass_552"] & (qc_df["pct_at_min"] <= 50.0)

    keep552 = qc_df[qc_df["qc_primary_pass_552"]].index
    keep548 = qc_df[qc_df["qc_strict_pass_548"]].index
    excl_primary = sorted(set(e125.columns) - set(keep552))
    excl_strict = sorted(set(e125.columns) - set(keep548))
    print(f"  Total matched GEO samples: {len(qc_df)}")
    print(f"  Primary QC-clean set: N={len(keep552)} (excluded degenerate sample: {excl_primary})")
    print(f"  Strict detection QC set: N={len(keep548)} (excluded: {excl_strict})")

    # Score all three cohorts cleanly FROM RAW GENES (no leakage!)
    df_553 = score_goya_subset(c125, e125, "GOYA_Full553")
    df_552 = score_goya_subset(c125.loc[keep552], e125[keep552], "GOYA_QC552_Primary")
    df_548 = score_goya_subset(c125.loc[keep548], e125[keep548], "GOYA_StrictQC548")

    # Attach 553 scores & arm to QC table for Figure 1 diagnostic plot
    qc_audit = qc_df.join(df_553[["arm", "coo", "ipi_group", "Axis1", "Axis2_CD58", "S_dual", "Tier", "pfs_years", "pfs_event", "os_years", "os_event"]])
    qc_audit.to_csv(TABLES / "ST0_GOYA_sample_QC_audit.csv")

    df_553["qc_primary_pass_552"] = qc_df.loc[df_553.index, "qc_primary_pass_552"]
    df_553["qc_strict_pass_548"] = qc_df.loc[df_553.index, "qc_strict_pass_548"]
    df_553.to_csv(CLEAN / "GSE125966_goya_scored.csv")
    df_552.to_csv(CLEAN / "GSE125966_goya_scored_qc552.csv")

    # =========================================================================
    # 0b. GOYA WHOLE-TRIAL vs RNA-SEQ SUBSET REPRESENTATIVENESS TABLE
    # =========================================================================
    def _subset_summary(d, label):
        c_pfs = CoxPHFitter(penalizer=0.0).fit(d[["pfs_years", "pfs_event", "is_gchop"]], "pfs_years", "pfs_event")
        c_os = CoxPHFitter(penalizer=0.0).fit(d[["os_years", "os_event", "is_gchop"]], "os_years", "os_event")
        known_coo = d["coo"].dropna()
        return {
            "Population": label,
            "N_Total": len(d),
            "N_GCHOP": int((d["arm"] == "G-CHOP").sum()),
            "N_RCHOP": int((d["arm"] == "R-CHOP").sum()),
            "Pct_GCHOP": round(100 * (d["arm"] == "G-CHOP").mean(), 1),
            "IPI_HighInt_High_%": round(100 * (d["ipi_ord"] >= 3).mean(), 1),
            "COO_Known_N": int(len(known_coo)),
            "COO_GCB_of_Known_%": round(100 * (known_coo == "GCB").mean(), 1),
            "COO_ABC_of_Known_%": round(100 * (known_coo == "ABC").mean(), 1),
            "COO_Unclass_of_Known_%": round(100 * (known_coo == "UNCLASSIFIED").mean(), 1),
            "Cycles_6_%": round(100 * (d["cycles"] == 6).mean(), 1),
            "Male_%": round(100 * (d["sex"] == "Male").mean(), 1),
            "Region_WesternEurope_%": round(100 * (d["region"] == "Western Europe").mean(), 1),
            "Region_EasternEurope_%": round(100 * (d["region"] == "Eastern Europe").mean(), 1),
            "Region_Asia_%": round(100 * (d["region"] == "Asia").mean(), 1),
            "Region_NorthAmerica_%": round(100 * (d["region"] == "North America").mean(), 1),
            "Region_Other_%": round(100 * (~d["region"].isin(["Western Europe", "Eastern Europe", "Asia", "North America"])).mean(), 1),
            "ReverseKM_Median_OS_FU_yr": round(reverse_km_median(d["os_years"], d["os_event"]), 2),
            "ReverseKM_Median_PFS_FU_yr": round(reverse_km_median(d["pfs_years"], d["pfs_event"]), 2),
            "PFS_Events": int(d["pfs_event"].sum()),
            "OS_Events": int(d["os_event"].sum()),
            "Overall_PFS_HR_GvsR": f"{c_pfs.summary.loc['is_gchop','exp(coef)']:.2f} ({c_pfs.summary.loc['is_gchop','exp(coef) lower 95%']:.2f}-{c_pfs.summary.loc['is_gchop','exp(coef) upper 95%']:.2f})",
            "Overall_OS_HR_GvsR": f"{c_os.summary.loc['is_gchop','exp(coef)']:.2f} ({c_os.summary.loc['is_gchop','exp(coef) lower 95%']:.2f}-{c_os.summary.loc['is_gchop','exp(coef) upper 95%']:.2f})",
        }

    rep_df = pd.DataFrame([
        {
            "Population": "GOYA Trial Final ITT (Sehn J Hematol Oncol 2020; N=1418 rand / 1414 eff)",
            "N_Total": 1418, "N_GCHOP": 706, "N_RCHOP": 712, "Pct_GCHOP": 49.8,
            "IPI_HighInt_High_%": 44.5, "COO_Known_N": 933,
            "COO_GCB_of_Known_%": 57.9, "COO_ABC_of_Known_%": 26.0, "COO_Unclass_of_Known_%": 16.1,
            "Cycles_6_%": 72.1, "Male_%": 52.8,
            "Region_WesternEurope_%": 30.1, "Region_EasternEurope_%": 13.9,
            "Region_Asia_%": 36.4, "Region_NorthAmerica_%": 15.3, "Region_Other_%": 4.4,
            "ReverseKM_Median_OS_FU_yr": 3.97, "ReverseKM_Median_PFS_FU_yr": 3.97,
            "PFS_Events": 457, "OS_Events": 294,
            "Overall_PFS_HR_GvsR": "0.94 (0.78-1.12)", "Overall_OS_HR_GvsR": "1.02 (0.81-1.29)",
        },
        _subset_summary(df_553, "GSE125966 GEO RNA-Seq Matched (N=553; 39.0% of trial)"),
        _subset_summary(df_552, "GSE125966 Primary QC-Clean Set (N=552; excl. GSM3586962)"),
        _subset_summary(df_552.dropna(subset=["coo"]), "GSE125966 QC-Clean Complete COO (N=538)"),
    ])
    rep_df.to_csv(TABLES / "ST0_GOYA_trial_vs_rnaseq_representativeness.csv", index=False)
    print("\n--- GOYA Trial vs RNA-Seq Subset Representativeness ---")
    print(rep_df[["Population", "N_Total", "Region_WesternEurope_%", "Region_EasternEurope_%", "Region_Asia_%", "PFS_Events", "OS_Events"]].to_string(index=False))

    # Add region dummies for trial-strata adjustment (all 5 regions; Western Europe as reference)
    for d_tmp in [df_552, df_553, df_548]:
        d_tmp["reg_EE"] = (d_tmp["region"] == "Eastern Europe").astype(int)
        d_tmp["reg_Asia"] = (d_tmp["region"] == "Asia").astype(int)
        d_tmp["reg_NA"] = (d_tmp["region"] == "North America").astype(int)
        d_tmp["reg_Other"] = (~d_tmp["region"].isin(["Western Europe", "Eastern Europe", "Asia", "North America"])).astype(int)

    df_537 = df_552.dropna(subset=["coo", "ipi_ord", "cycles"]).copy()
    df_538 = df_553.dropna(subset=["coo", "ipi_ord", "cycles"]).copy()

    # =========================================================================
    # 1. ST1 - ST4: COMPREHENSIVE MULTIVARIABLE STRESS-TEST BATTERY
    # =========================================================================
    print("\n================ ST1 - ST4: MULTIVARIABLE STRESS-TEST BATTERY (PRIMARY N=552 + SENSITIVITIES) ================")
    models_spec = [
        ("M0_Unadjusted_QC552", df_552, "S_dual", [], 0.0, None),
        ("M1_Primary_QC552 (IPI+COO_3cat+Cyc)", df_552, "S_dual", ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"], 0.001, None),
        ("M1_Unpenalized_QC552", df_552, "S_dual", ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"], 0.0, None),
        ("M1b_TrialStrata_QC552 (IPI+Cyc+Region+COO)", df_552, "S_dual", ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles", "reg_EE", "reg_Asia", "reg_NA", "reg_Other"], 0.001, None),
        ("M1b2_Stratified_Reg_IPI_Cyc (QC552)", df_552, "S_dual", ["is_ABC", "is_Unclass", "is_COO_miss"], 0.0, ["region", "ipi_group", "cycles"]),
        ("M1c_TrueCompleteCOO_QC538", df_537, "S_dual", ["ipi_ord", "is_ABC", "is_Unclass", "cycles"], 0.001, None),
        ("M1d_StrictQC_N548 (PctMin<=50%)", df_548, "S_dual", ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"], 0.001, None),
        ("M1e_FullGEO_N553 (Incl_Outlier)", df_553, "S_dual", ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"], 0.001, None),
        ("M1f_FullGEO_TrueCompleteCOO_N538", df_538, "S_dual", ["ipi_ord", "is_ABC", "is_Unclass", "cycles"], 0.001, None),
        ("ST1a_Adj_FCGR2B_x_Tx (QC552)", df_552, "S_dual", ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles", "FCGR2B", "FCGR2B_x_Tx"], 0.001, None),
        ("ST1b_Adj_MacroADCP_Cont_x_Tx (QC552)", df_552, "S_dual", ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles", "Macro_Score", "MacroCont_x_Tx"], 0.001, None),
        ("ST1b2_Adj_MacroADCP_LowTert_x_Tx (QC552)", df_552, "S_dual", ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles", "Macro_Low_Tert", "MacroLow_x_Tx"], 0.001, None),
        ("ST1c_Adj_ALL_Targets (FCGR2B+Macro+PDL1+CD20)", df_552, "S_dual",
         ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles",
          "FCGR2B", "FCGR2B_x_Tx", "Macro_Score", "MacroCont_x_Tx", "CD274", "CD274_x_Tx", "MS4A1", "MS4A1_x_Tx"], 0.001, None),
        ("ST2_Adj_Official_ESTIMATE_ssGSEA_x_Tx (QC552)", df_552, "S_dual",
         ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles", "ESTIMATE_RelPurity_z", "Purity_x_Tx"], 0.001, None),
        ("ST2b_Adj_ESTIMATE_ssGSEA_and_FCGR2B (QC552)", df_552, "S_dual",
         ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles", "ESTIMATE_RelPurity_z", "Purity_x_Tx", "FCGR2B", "FCGR2B_x_Tx"], 0.001, None),
        ("ST3a_Adj_Ennishi104_WeightedScore_x_Tx (QC552)", df_552, "S_dual",
         ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles", "Ennishi104_DHITsig", "DHIT_x_Tx"], 0.001, None),
        ("ST3b_Sub_Ennishi104_WeightedScore_plus_CD58 (QC552)", df_552, "S_dual_Ennishi104_CD58",
         ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"], 0.001, None),
        ("ST3c_Sub_AltPublishedModules_plus_CD58 (QC552)", df_552, "S_dual_AltModules",
         ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"], 0.001, None),
    ]

    st_rows = []
    for mname, d_src, score_col, extra_covs, pen, strata_cols in models_spec:
        for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
            d = d_src.copy()
            d["S"] = d[score_col]
            d["S_x_Tx"] = d["S"] * d["is_gchop"]
            d["FCGR2B_x_Tx"] = d["FCGR2B"] * d["is_gchop"]
            d["MacroCont_x_Tx"] = d["Macro_Score"] * d["is_gchop"]
            d["MacroLow_x_Tx"] = d["Macro_Low_Tert"] * d["is_gchop"]
            d["CD274_x_Tx"] = d["CD274"] * d["is_gchop"]
            d["MS4A1_x_Tx"] = d["MS4A1"] * d["is_gchop"]
            d["Purity_x_Tx"] = d["ESTIMATE_RelPurity_z"] * d["is_gchop"]
            d["DHIT_x_Tx"] = d["Ennishi104_DHITsig"] * d["is_gchop"]
            valid_extra = [c for c in extra_covs if d[c].nunique(dropna=True) > 1]
            cols = [tc, ec, "S", "is_gchop", "S_x_Tx"] + valid_extra + (strata_cols or [])
            d = d[cols].dropna()
            cph = CoxPHFitter(penalizer=pen).fit(d, tc, ec, strata=strata_cols)
            st_rows.append({
                "Model": mname,
                "Endpoint": ep,
                "N": len(d),
                "Events": int(d[ec].sum()),
                "Penalizer": pen,
                "HR_Interaction": round(float(cph.summary.loc["S_x_Tx", "exp(coef)"]), 3),
                "CI95_Low": round(float(cph.summary.loc["S_x_Tx", "exp(coef) lower 95%"]), 3),
                "CI95_High": round(float(cph.summary.loc["S_x_Tx", "exp(coef) upper 95%"]), 3),
                "P_Interaction": float(cph.summary.loc["S_x_Tx", "p"]),
            })
    st_df = pd.DataFrame(st_rows)
    st_df.to_csv(TABLES / "ST1_ST4_GOYA_multivariable_stress_tests.csv", index=False)
    st_df.to_csv(TABLES / "Table2_GOYA_StressTests_Primary.csv", index=False)
    print(st_df.to_string(index=False))

    # =========================================================================
    # 2. FORMAL INTERACTION DIAGNOSTICS (2-df Tier LRT, 3-Way Synergy Test, Joint Axes)
    # =========================================================================
    print("\n================ 2. FORMAL INTERACTION & ADDITIVITY DIAGNOSTICS ================")
    diag_rows = []
    for clbl, d_src in [("QC552_Primary", df_552), ("Full553_Sensitivity", df_553)]:
        covs = ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"]
        for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
            d = d_src[[tc, ec, "Axis1", "Axis2_CD58", "S_dual", "Tier", "is_gchop"] + covs].dropna().copy()
            # (a) Joint additive dual-axis model + nested incremental LRTs beyond CD58*Tx & beyond Axis1*Tx
            d["A1x"] = d["Axis1"] * d["is_gchop"]
            d["A2x"] = d["Axis2_CD58"] * d["is_gchop"]
            c_cd58_only = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "Axis2_CD58", "is_gchop", "A2x"] + covs], tc, ec)
            c_cd58_a1main = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "Axis1", "Axis2_CD58", "is_gchop", "A2x"] + covs], tc, ec)
            c_a1_c58main = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "Axis1", "Axis2_CD58", "is_gchop", "A1x"] + covs], tc, ec)
            c_add = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "Axis1", "Axis2_CD58", "is_gchop", "A1x", "A2x"] + covs], tc, ec)
            lrt_add_a1x = max(2.0 * (c_add.log_likelihood_ - c_cd58_a1main.log_likelihood_), 0.0)
            p_add_a1x_1df = float(1.0 - stats.chi2.cdf(lrt_add_a1x, df=1))
            lrt_add_a1_2df = max(2.0 * (c_add.log_likelihood_ - c_cd58_only.log_likelihood_), 0.0)
            p_add_a1_2df = float(1.0 - stats.chi2.cdf(lrt_add_a1_2df, df=2))
            lrt_add_c58x = max(2.0 * (c_add.log_likelihood_ - c_a1_c58main.log_likelihood_), 0.0)
            p_add_c58x_1df = float(1.0 - stats.chi2.cdf(lrt_add_c58x, df=1))
            # (b) 3-way multiplicative interaction (Axis1 x CD58 x Tx, nested unpenalized LRT)
            d["A1_A2"] = d["Axis1"] * d["Axis2_CD58"]
            d["A1_A2_Tx"] = d["Axis1"] * d["Axis2_CD58"] * d["is_gchop"]
            c_2way = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "Axis1", "Axis2_CD58", "A1_A2", "is_gchop", "A1x", "A2x"] + covs], tc, ec)
            c_3way = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "Axis1", "Axis2_CD58", "A1_A2", "is_gchop", "A1x", "A2x", "A1_A2_Tx"] + covs], tc, ec)
            lrt_3way = 2.0 * (c_3way.log_likelihood_ - c_2way.log_likelihood_)
            p_3way_lrt = float(1.0 - stats.chi2.cdf(max(lrt_3way, 0.0), df=1))
            # (c) 2-df nominal 3-tier x treatment LRT (unpenalized)
            d["T1"] = (d["Tier"] == "Tier1_GCHOP_Favored").astype(int)
            d["T3"] = (d["Tier"] == "Tier3_RCHOP_Favored").astype(int)
            d["T1x"] = d["T1"] * d["is_gchop"]
            d["T3x"] = d["T3"] * d["is_gchop"]
            c_t0 = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "T1", "T3", "is_gchop"] + covs], tc, ec)
            c_t1 = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "T1", "T3", "is_gchop", "T1x", "T3x"] + covs], tc, ec)
            lrt_tier = 2.0 * (c_t1.log_likelihood_ - c_t0.log_likelihood_)
            p_tier_lrt = float(1.0 - stats.chi2.cdf(max(lrt_tier, 0.0), df=2))
            # (d) Linear S_dual unpenalized Wald & LRT
            d["Sx"] = d["S_dual"] * d["is_gchop"]
            c_lin0 = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "S_dual", "is_gchop"] + covs], tc, ec)
            c_lin1 = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "S_dual", "is_gchop", "Sx"] + covs], tc, ec)
            p_lin_lrt = float(1.0 - stats.chi2.cdf(max(2.0 * (c_lin1.log_likelihood_ - c_lin0.log_likelihood_), 0.0), df=1))
            # (e) Unpenalized 3-knot RCS: overall 2-df spline LRT & 1-df nonlinearity LRT
            knots = list(np.percentile(d["S_dual"].values, [10, 50, 90]))
            x0, x1 = rcs_basis(d["S_dual"].values, knots)
            d["rcs0"] = x0; d["rcs1"] = x1
            d["rcs0_tx"] = x0 * d["is_gchop"]; d["rcs1_tx"] = x1 * d["is_gchop"]
            c_r0 = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "is_gchop", "rcs0", "rcs1"] + covs], tc, ec)
            c_r1 = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "is_gchop", "rcs0", "rcs1", "rcs0_tx"] + covs], tc, ec)
            c_r2 = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "is_gchop", "rcs0", "rcs1", "rcs0_tx", "rcs1_tx"] + covs], tc, ec)
            p_rcs_2df_lrt = float(1.0 - stats.chi2.cdf(max(2.0 * (c_r2.log_likelihood_ - c_r0.log_likelihood_), 0.0), df=2))
            p_rcs_nonlin_lrt = float(1.0 - stats.chi2.cdf(max(2.0 * (c_r2.log_likelihood_ - c_r1.log_likelihood_), 0.0), df=1))

            diag_rows.append({
                "Cohort_Set": clbl, "N": len(d), "Events": int(d[ec].sum()), "Endpoint": ep,
                "Joint_Axis1_HR_Int": round(float(c_add.summary.loc["A1x", "exp(coef)"]), 3),
                "Joint_Axis1_P": float(c_add.summary.loc["A1x", "p"]),
                "Joint_CD58_HR_Int": round(float(c_add.summary.loc["A2x", "exp(coef)"]), 3),
                "Joint_CD58_P": float(c_add.summary.loc["A2x", "p"]),
                "Nested_Add_Axis1xTx_1df_Chi2": round(lrt_add_a1x, 3),
                "Nested_Add_Axis1xTx_1df_P": p_add_a1x_1df,
                "Nested_Add_Axis1_Both_2df_P": p_add_a1_2df,
                "Nested_Add_CD58xTx_1df_P": p_add_c58x_1df,
                "ThreeWay_LRT_P": round(p_3way_lrt, 4),
                "ThreeWay_Wald_P": round(float(c_3way.summary.loc["A1_A2_Tx", "p"]), 4),
                "Tier_2df_LRT_Chi2": round(lrt_tier, 3),
                "Tier_2df_LRT_P": p_tier_lrt,
                "Linear_Sdual_HR": round(float(c_lin1.summary.loc["Sx", "exp(coef)"]), 3),
                "Linear_Sdual_Wald_P": float(c_lin1.summary.loc["Sx", "p"]),
                "Linear_Sdual_LRT_P": p_lin_lrt,
                "RCS_Overall_2df_LRT_P": p_rcs_2df_lrt,
                "RCS_Nonlinearity_1df_LRT_P": round(p_rcs_nonlin_lrt, 4),
            })
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(TABLES / "ST4_GOYA_interaction_diagnostics.csv", index=False)
    print(diag_df.to_string(index=False))

    # =========================================================================
    # 3. PROPORTIONAL HAZARDS DIAGNOSTIC (Lifelines Rank-Time Test, Primary N=552 & N=553)
    # =========================================================================
    ph_rows = []
    covs_m1 = ["ipi_ord", "is_ABC", "is_Unclass", "is_COO_miss", "cycles"]
    for clbl, d_src in [("QC552_Primary", df_552), ("Full553_Sensitivity", df_553)]:
        for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
            d = d_src[[tc, ec, "S_dual", "is_gchop"] + covs_m1].dropna().copy()
            d["S_x_Tx"] = d["S_dual"] * d["is_gchop"]
            cph = CoxPHFitter(penalizer=0.001).fit(d, tc, ec)
            ph = proportional_hazard_test(cph, d, time_transform="rank")
            for var in ph.summary.index:
                ph_rows.append({
                    "Cohort_Set": clbl,
                    "Method": "Lifelines_RankTime_PH_Test",
                    "Endpoint": ep,
                    "Variable": var,
                    "Test_Stat": round(float(ph.summary.loc[var, "test_statistic"]), 3),
                    "P_PH_Violation": round(float(ph.summary.loc[var, "p"]), 4),
                })
    ph_df = pd.DataFrame(ph_rows)
    ph_df.to_csv(TABLES / "ST4_proportional_hazards_audit.csv", index=False)

    # =========================================================================
    # 4. PER-TIER OUTCOMES, AT-RISK COUNTS, 36m/48m RMST & ABSOLUTE DIFFERENCES
    # =========================================================================
    print("\n================ 4. PER-TIER OUTCOMES & 36m/48m RMST (3,000x BOOTSTRAP) ================")
    rmst_552 = compute_tier_table_with_boot(df_552, "QC552_Primary", n_boot=3000, seed=2026)
    rmst_553 = compute_tier_table_with_boot(df_553, "Full553_Sensitivity", n_boot=3000, seed=2027)
    rmst_all = pd.concat([rmst_552, rmst_553], ignore_index=True)
    rmst_all.to_csv(TABLES / "ST4_GOYA_RMST_36m_48m.csv", index=False)
    print("--- Primary QC-Clean (N=552) 36-Month Outcomes ---")
    print(rmst_552[(rmst_552["Horizon_Mo"] == 36) & (rmst_552["Stratification"].isin(["All", "Tier"]))][
        ["Endpoint", "Subgroup", "N_G", "Ev_G", "N_R", "Ev_R", "Adj_HR_G_vs_R", "KM_Rate_G_%", "KM_Rate_R_%", "AbsDiff_Rate_%", "Diff_G_minus_R_mo", "Delta_RMST_CI95_Lo", "Delta_RMST_CI95_Hi"]
    ].to_string(index=False))

    # =========================================================================
    # 5. FIXED 3-TIER RULE UTILITY (3,000x JOINT STRATIFIED BOOTSTRAP vs ALL-R & ALL-G)
    # =========================================================================
    print("\n================ 5. FIXED 3-TIER RULE UTILITY (3,000x JOINT BOOTSTRAP) ================")
    pol_552 = eval_fixed_rule_bootstrap(df_552, "QC552_Primary", n_boot=3000, seed=2026)
    pol_553 = eval_fixed_rule_bootstrap(df_553, "Full553_Sensitivity", n_boot=3000, seed=2027)
    pol_all = pd.concat([pol_552, pol_553], ignore_index=True)
    pol_all.to_csv(TABLES / "ST6_GOYA_fixed_rule_utility_boot3000.csv", index=False)
    print(pol_all[pol_all["Horizon_Mo"] == 36][
        ["Cohort_Set", "Endpoint", "RMST_FixedRule_mo", "RMST_AllR_mo", "RMST_AllG_mo",
         "Delta_RMST_vs_AllR_mo", "Delta_RMST_vs_AllR_CI95_Lo", "Delta_RMST_vs_AllR_CI95_Hi",
         "Delta_RMST_vs_AllG_mo", "Delta_RMST_vs_AllG_CI95_Lo", "Delta_RMST_vs_AllG_CI95_Hi"]
    ].to_string(index=False))

    # =========================================================================
    # 6. CONSISTENT 1,000x BOOTSTRAP OF PRIMARY M1 MODEL (PARALLEL)
    # =========================================================================
    print("\n================ 6. 1,000x BOOTSTRAP OF PRIMARY M1 MODEL (N=552 & N=553) ================")
    n_workers = max(1, min(8, (os.cpu_count() or 4) - 1))
    boot_draws_all = []
    boot_sum_rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for clbl, d_src, seed_b in [("QC552_Primary", df_552, 2026), ("Full553_Sensitivity", df_553, 2027)]:
            for ep_i, (ep, tc, ec) in enumerate([("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]):
                d = d_src[[tc, ec, "S_dual", "is_gchop"] + covs_m1].dropna().copy()
                d["S_x_Tx"] = d["S_dual"] * d["is_gchop"]
                n_obs = len(d)
                all_ids = list(range(1, 1001))
                chunks = [all_ids[i::n_workers] for i in range(n_workers)]
                tasks = [(d, tc, ec, covs_m1, ch, seed_b * 100 + ep_i * 10 + ci) for ci, ch in enumerate(chunks)]
                hrs_pairs = []
                n_fail = 0
                for out_p, nf in ex.map(_run_boot_chunk, tasks):
                    hrs_pairs.extend(out_p)
                    n_fail += nf
                hrs_pairs.sort(key=lambda x: x[0])
                for draw_id, hr_b in hrs_pairs:
                    boot_draws_all.append({"Cohort_Set": clbl, "Endpoint": ep, "Draw": draw_id, "HR_Interaction": round(hr_b, 5)})
                hrs = np.array([x[1] for x in hrs_pairs])
                boot_sum_rows.append({
                    "Cohort_Set": clbl, "Endpoint": ep, "N": n_obs,
                    "N_Boot_Requested": 1000, "N_Boot_Converged": len(hrs), "N_Boot_Failed": n_fail,
                    "Median_HR": round(float(np.median(hrs)), 3),
                    "CI95_Lo": round(float(np.percentile(hrs, 2.5)), 3),
                    "CI95_Hi": round(float(np.percentile(hrs, 97.5)), 3),
                    "Pct_HR_lt_1": round(float(100 * np.mean(hrs < 1.0)), 1),
                })
                print(f"  [BOOT {clbl} {ep}] converged={len(hrs)}/1000 (fail={n_fail}), median HR={np.median(hrs):.3f} "
                      f"(95% CI {np.percentile(hrs,2.5):.3f}-{np.percentile(hrs,97.5):.3f}), HR<1: {100*np.mean(hrs<1):.1f}%")
    pd.DataFrame(boot_draws_all).to_csv(TABLES / "ST6_GOYA_bootstrap_1000draws.csv", index=False)
    pd.DataFrame(boot_sum_rows).to_csv(TABLES / "ST6_GOYA_bootstrap_summary.csv", index=False)

    # =========================================================================
    # 7. ST5: CLINICAL SUBGROUP FOREST (CONSISTENT M1 COVARIATES, PRIMARY N=552)
    # =========================================================================
    print("\n================ 7. ST5: SUBGROUP CONSISTENCY FOREST (PRIMARY N=552) ================")
    df_552["IPI_Bin"] = np.where(df_552["ipi_ord"] <= 2, "Low/Low-Int", "High-Int/High")
    df_552["Cycles_Str"] = df_552["cycles"].map({6.0: "6_Cycles", 8.0: "8_Cycles"})
    sub_specs = [
        ("Overall", df_552, "All (QC-clean N=552)"),
        ("COO", df_552[df_552["coo"] == "GCB"], "GCB"),
        ("COO", df_552[df_552["coo"] == "ABC"], "ABC"),
        ("COO", df_552[df_552["coo"] == "UNCLASSIFIED"], "Unclassified"),
        ("IPI", df_552[df_552["IPI_Bin"] == "Low/Low-Int"], "Low / Low-Int"),
        ("IPI", df_552[df_552["IPI_Bin"] == "High-Int/High"], "High-Int / High"),
        ("Sex", df_552[df_552["sex"] == "Male"], "Male"),
        ("Sex", df_552[df_552["sex"] == "Female"], "Female"),
        ("Cycles", df_552[df_552["Cycles_Str"] == "6_Cycles"], "6 Cycles"),
        ("Cycles", df_552[df_552["Cycles_Str"] == "8_Cycles"], "8 Cycles"),
    ]
    for reg in ["Western Europe", "Eastern Europe", "Asia", "North America"]:
        sub_specs.append(("Region", df_552[df_552["region"] == reg], reg))

    sub_rows = []
    for cat, dsub, lbl in sub_specs:
        for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
            covs = []
            if cat != "IPI": covs.append("ipi_ord")
            if cat != "COO": covs.extend(["is_ABC", "is_Unclass", "is_COO_miss"])
            if cat != "Cycles": covs.append("cycles")
            d = dsub[[tc, ec, "S_dual", "is_gchop"] + covs].dropna().copy()
            if len(d) < 40 or d[ec].sum() < 10:
                continue
            d["S_x_Tx"] = d["S_dual"] * d["is_gchop"]
            valid_c = [c for c in covs if d[c].nunique() > 1]
            cph = CoxPHFitter(penalizer=0.001).fit(d[[tc, ec, "S_dual", "is_gchop", "S_x_Tx"] + valid_c], tc, ec)
            sub_rows.append({
                "Subgroup_Cat": cat, "Subgroup": lbl, "Endpoint": ep,
                "N": len(d), "Events": int(d[ec].sum()),
                "HR_Interaction": round(float(cph.summary.loc["S_x_Tx", "exp(coef)"]), 3),
                "CI95_Low": round(float(cph.summary.loc["S_x_Tx", "exp(coef) lower 95%"]), 3),
                "CI95_High": round(float(cph.summary.loc["S_x_Tx", "exp(coef) upper 95%"]), 3),
                "P_Interaction": round(float(cph.summary.loc["S_x_Tx", "p"]), 4),
            })
    pd.DataFrame(sub_rows).to_csv(TABLES / "ST5_GOYA_subgroup_forest.csv", index=False)

    # 2x2 Quadrant Matrix on Primary N=552
    quad_rows = []
    for q in ["EffHigh_CD58Low", "EffHigh_CD58High", "EffLow_CD58Low", "EffLow_CD58High"]:
        sq = df_552[df_552["Quadrant"] == q]
        for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
            g = sq[sq["arm"] == "G-CHOP"]; r = sq[sq["arm"] == "R-CHOP"]
            km_g = float(KaplanMeierFitter().fit(g[tc], g[ec]).predict(3.0))
            km_r = float(KaplanMeierFitter().fit(r[tc], r[ec]).predict(3.0))
            valid_c = [c for c in covs_m1 if sq[c].nunique() > 1]
            cs = CoxPHFitter(penalizer=0.001).fit(sq[[tc, ec, "is_gchop"] + valid_c].dropna(), tc, ec)
            quad_rows.append({
                "Quadrant": q, "Endpoint": ep,
                "N_G": len(g), "Ev_G": int(g[ec].sum()),
                "N_R": len(r), "Ev_R": int(r[ec].sum()),
                "Rate3yr_G_%": round(km_g * 100, 1),
                "Rate3yr_R_%": round(km_r * 100, 1),
                "AbsDiff_G_minus_R_%": round((km_g - km_r) * 100, 1),
                "Adj_HR_G_vs_R": round(float(cs.summary.loc["is_gchop", "exp(coef)"]), 3),
                "CI95_Lo": round(float(cs.summary.loc["is_gchop", "exp(coef) lower 95%"]), 3),
                "CI95_Hi": round(float(cs.summary.loc["is_gchop", "exp(coef) upper 95%"]), 3),
                "P_Adj": round(float(cs.summary.loc["is_gchop", "p"]), 4),
            })
    pd.DataFrame(quad_rows).to_csv(TABLES / "ST5_GOYA_2x2_quadrant_matrix.csv", index=False)

    # =========================================================================
    # 8. ST6: 1,000x STRATIFIED TREATMENT-ARM PERMUTATION TEST (PARALLEL, TRIAL STRATA & IPI x COO)
    # =========================================================================
    print("\n================ 8. 1,000x STRATIFIED TREATMENT-ARM PERMUTATION TEST ================")
    perm_rows = []
    seed_ctr = 5000
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for clbl, d_src in [("QC552_Primary", df_552), ("Full553_Sensitivity", df_553)]:
            for s_lbl, s_cols in [
                ("TrialStrata_IPI_Cycles_Region", ["ipi_ord", "cycles", "region"]),
                ("IPI_x_COO", ["ipi_ord", "coo"]),
            ]:
                d_p = d_src[["pfs_years", "pfs_event", "os_years", "os_event", "S_dual", "is_gchop"] + covs_m1 + ["region", "coo"]].copy()
                d_p["strata"] = d_p[s_cols].fillna("Missing").astype(str).agg("_".join, axis=1)
                strata_idx = [np.where(d_p["strata"].values == s)[0] for s in d_p["strata"].unique()]
                tx_orig = d_p["is_gchop"].values.copy()
                s_vals = d_p["S_dual"].values

                for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
                    d0 = d_p[[tc, ec, "S_dual", "is_gchop"] + covs_m1].copy()
                    d0["Sx"] = d0["S_dual"] * d0["is_gchop"]
                    c_obs = CoxPHFitter(penalizer=0.001).fit(d0, tc, ec)
                    obs_z = abs(float(c_obs.summary.loc["Sx", "z"]))
                    obs_hr = float(c_obs.summary.loc["Sx", "exp(coef)"])

                    base_c = d_p[[tc, ec, "S_dual"] + covs_m1].copy()
                    per_w = [1000 // n_workers + (1 if i < (1000 % n_workers) else 0) for i in range(n_workers)]
                    tasks = [(base_c, tc, ec, tx_orig, s_vals, strata_idx, nw, seed_ctr + i) for i, nw in enumerate(per_w)]
                    seed_ctr += 20
                    perm_z = []
                    for zs in ex.map(_run_perm_chunk, tasks):
                        perm_z.extend(zs)
                    perm_z = np.array(perm_z)
                    emp_p = (1 + np.sum(perm_z >= obs_z)) / (1 + len(perm_z))
                    perm_rows.append({
                        "Cohort_Set": clbl, "Strata_Definition": s_lbl,
                        "Permuted_Variable": "Treatment_Arm_Within_Strata",
                        "Endpoint": ep, "N": len(d_p),
                        "Observed_HR_Inter": round(obs_hr, 3),
                        "Observed_Abs_Z": round(obs_z, 3),
                        "N_Permutations": len(perm_z),
                        "Resolution_Floor": round(1.0 / (1 + len(perm_z)), 6),
                        "Empirical_Perm_P": round(float(emp_p), 5),
                    })
                    print(f"  [PERM {clbl} | {s_lbl:29s} | {ep}] |z|={obs_z:.3f}, emp P={emp_p:.5f} (B={len(perm_z)})")
    pd.DataFrame(perm_rows).to_csv(TABLES / "ST6_GOYA_permutation_test.csv", index=False)

    # =========================================================================
    # 9. EXPLORATORY 10-FOLD OOF FITTED BINARY RULE (SEPARATELY LABELED!)
    # =========================================================================
    print("\n================ 9. EXPLORATORY 10-FOLD OOF FITTED BINARY RULE (QC552) ================")
    oof_rows = []
    for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
        d = df_552[[tc, ec, "Axis1", "Axis2_CD58", "Tier", "is_gchop"] + covs_m1].dropna().copy()
        strat_key = d["is_gchop"].astype(str) + "_" + d[ec].astype(int).astype(str)
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=2026)
        oof_pred = np.zeros(len(d))
        for tr_i, te_i in skf.split(d, strat_key):
            tr = d.iloc[tr_i].copy(); te = d.iloc[te_i].copy()
            tr["A1x"] = tr["Axis1"] * tr["is_gchop"]
            tr["A2x"] = tr["Axis2_CD58"] * tr["is_gchop"]
            c_tr = CoxPHFitter(penalizer=0.01).fit(
                tr[[tc, ec, "Axis1", "Axis2_CD58", "is_gchop", "A1x", "A2x"] + covs_m1], tc, ec
            )
            oof_pred[te_i] = (float(c_tr.params_["is_gchop"])
                              + float(c_tr.params_["A1x"]) * te["Axis1"].values
                              + float(c_tr.params_["A2x"]) * te["Axis2_CD58"].values)
        d["oof_rec_gchop"] = (oof_pred < 0).astype(int)
        d["fixed_rule_gchop"] = (d["Tier"] == "Tier1_GCHOP_Favored").astype(int)
        d["oof_concordant"] = (d["oof_rec_gchop"] == d["is_gchop"]).astype(int)
        n_diff_fixed = int((d["oof_rec_gchop"] != d["fixed_rule_gchop"]).sum())
        d[["oof_rec_gchop", "fixed_rule_gchop", "oof_concordant", "is_gchop", tc, ec]].to_csv(
            TABLES / f"ST6_OOF_ITR_predictions_{ep}.csv"
        )
        conc = d[d["oof_concordant"] == 1]; disc = d[d["oof_concordant"] == 0]
        p_lr = float(logrank_test(conc[tc], disc[tc], conc[ec], disc[ec]).p_value)
        c_oof = CoxPHFitter(penalizer=0.001).fit(d[[tc, ec, "oof_concordant"] + covs_m1], tc, ec)
        r_c, _, s_c, _ = rmst_and_rate_one_arm(conc[tc], conc[ec], tau=3.0)
        r_d, _, s_d, _ = rmst_and_rate_one_arm(disc[tc], disc[ec], tau=3.0)
        oof_rows.append({
            "Cohort_Set": "QC552_Primary",
            "Rule_Type": "Exploratory_10Fold_OOF_Fitted_Binary_Model",
            "Endpoint": ep,
            "N_Discordant_vs_FixedRule": n_diff_fixed,
            "N_Concordant": len(conc), "Ev_Concordant": int(conc[ec].sum()),
            "N_Discordant": len(disc), "Ev_Discordant": int(disc[ec].sum()),
            "Adj_HR_Conc_vs_Opposite": round(float(c_oof.summary.loc["oof_concordant", "exp(coef)"]), 3),
            "CI95_Lo": round(float(c_oof.summary.loc["oof_concordant", "exp(coef) lower 95%"]), 3),
            "CI95_Hi": round(float(c_oof.summary.loc["oof_concordant", "exp(coef) upper 95%"]), 3),
            "P_Adj_Conc_vs_Opposite": round(float(c_oof.summary.loc["oof_concordant", "p"]), 5),
            "P_LogRank": round(p_lr, 5),
            "Rate3yr_Conc_%": round(s_c * 100, 1),
            "Rate3yr_Opposite_%": round(s_d * 100, 1),
            "RMST36_Conc_mo": round(r_c * 12, 2),
            "RMST36_Opposite_mo": round(r_d * 12, 2),
        })
    pd.DataFrame(oof_rows).to_csv(TABLES / "ST6_GOYA_10fold_OOF_ITR_utility.csv", index=False)

    # =========================================================================
    # 10. CONTINUOUS 3-KNOT UNPENALIZED RCS CURVE (PRIMARY N=552 & SENS N=553)
    # =========================================================================
    rcs_rows = []
    for clbl, d_src in [("QC552_Primary", df_552), ("Full553_Sensitivity", df_553)]:
        knots = list(np.percentile(d_src["S_dual"].values, [10, 50, 90]))
        grid_x = np.linspace(np.percentile(d_src["S_dual"], 3), np.percentile(d_src["S_dual"], 97), 120)
        for ep, tc, ec in [("PFS", "pfs_years", "pfs_event"), ("OS", "os_years", "os_event")]:
            d = d_src[[tc, ec, "S_dual", "is_gchop"] + covs_m1].dropna().copy()
            x0, x1 = rcs_basis(d["S_dual"].values, knots)
            d["rcs0"] = x0; d["rcs1"] = x1
            d["rcs0_tx"] = x0 * d["is_gchop"]; d["rcs1_tx"] = x1 * d["is_gchop"]
            c_r0 = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "is_gchop", "rcs0", "rcs1"] + covs_m1], tc, ec)
            c_r1 = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "is_gchop", "rcs0", "rcs1", "rcs0_tx"] + covs_m1], tc, ec)
            c_r2 = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "is_gchop", "rcs0", "rcs1", "rcs0_tx", "rcs1_tx"] + covs_m1], tc, ec)
            p_2df = float(1.0 - stats.chi2.cdf(max(2.0 * (c_r2.log_likelihood_ - c_r0.log_likelihood_), 0.0), df=2))
            p_nonlin = float(1.0 - stats.chi2.cdf(max(2.0 * (c_r2.log_likelihood_ - c_r1.log_likelihood_), 0.0), df=1))
            d["Sx"] = d["S_dual"] * d["is_gchop"]
            c_lin = CoxPHFitter(penalizer=0.0).fit(d[[tc, ec, "is_gchop", "S_dual", "Sx"] + covs_m1], tc, ec)
            p_lin_wald = float(c_lin.summary.loc["Sx", "p"])

            b_names = ["is_gchop", "rcs0_tx", "rcs1_tx"]
            beta = c_r2.params_[b_names].values
            cov = c_r2.variance_matrix_.loc[b_names, b_names].values
            gx0, gx1 = rcs_basis(grid_x, knots)
            for xi, g0, g1 in zip(grid_x, gx0, gx1):
                v = np.array([1.0, g0, g1])
                loghr = float(v @ beta)
                se = float(np.sqrt(v @ cov @ v))
                rcs_rows.append({
                    "Cohort_Set": clbl, "Endpoint": ep, "S_dual": round(float(xi), 4),
                    "LogHR": round(loghr, 4), "HR": round(float(np.exp(loghr)), 4),
                    "HR_Low95": round(float(np.exp(loghr - 1.96 * se)), 4),
                    "HR_High95": round(float(np.exp(loghr + 1.96 * se)), 4),
                    "P_Linear_Wald": p_lin_wald,
                    "P_Spline_2df_LRT": p_2df,
                    "P_Nonlinearity_1df_LRT": round(p_nonlin, 4),
                })
    pd.DataFrame(rcs_rows).to_csv(TABLES / "ST6_GOYA_RCS_continuous_curve.csv", index=False)
    print("\n[DONE] Audited GOYA QC, ST1-ST6, ESTIMATE ssGSEA, Ennishi 104-gene DHITsig, and Fixed-Rule 3,000x Bootstrap saved.")


if __name__ == "__main__":
    main()
