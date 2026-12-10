"""
10ChapuyPairedGenomicsST8.py
ST8: Audited Paired DNA + RNA Genomic Context:
  Part A — Chapuy et al. (Nat Med 2018; explicitly separating 4 distinct denominators):
    * n=137: 1:1 matched GSE98588 RNA <-> Broad 158-driver matrix (mutations, focal SCNAs, SVs)
    * n=55 : subset of the 137 with WES ABSOLUTE DNA purity & cBioPortal C1-C5 labels
    * n=54 : subset of the 137 with Monti Consensus Cluster Classification (CCC)
    * n=131: separate cBioPortal dlbcl_dfci_2018 WES cohort with assigned C1-C5 cluster
             (kept strictly separate; NEVER used to assign C1-C5 labels to GOYA tiers)
    * Validates EXACT official Yoshihara 2013 ESTIMATE ssGSEA (is_affymetrix=True) vs WES DNA purity (n=55).
    * Reports exact BH FDR q-values for both the 144 original Broad events (>=5 altered & >=5 unaltered)
      and the full 147-row table (144 original + 3 derived composite pathways).
  Part B — TCGA-DLBC (cBioPortal dlbc_tcga_pan_can_atlas_2018, N=48 paired WES + GISTIC CNA + RNA-Seq):
    * Non-silent mutation filtering verified explicitly
    * Reports BOTH mean (SD) and median (IQR), two-sided MW P + bootstrap 95% CI + 1-sided P
    * Explicitly distinguishes No-Del/Mut controls (n=34, incl. 1 CNA=+1) vs Strict Diploid WT (n=33)
    * Formal ordinal CNA dose-response trend test (Spearman rho across CNA in {-2, -1, 0, +1}).
"""
import warnings
warnings.filterwarnings("ignore")

import gzip
import re
from pathlib import Path
import requests
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from importlib import import_module

parse_mod = import_module("02ParseAndClean")
scr_mod = import_module("03AntiCD20InteractionScreen")
ext_mod = import_module("ExternalSignatures")

PROJ = Path(__file__).resolve().parent.parent
RAW = PROJ / "data" / "raw"
CHAPUY_DIR = RAW / "chapuy_cbioportal"
CLEAN = PROJ / "data" / "clean"
TABLES = PROJ / "results" / "tables"

KEY_EVENTS = [
    "CD58", "1p13.1:DEL", "EZH2", "B2M", "CIITA", "SV:CIITA",
    "CREBBP", "KMT2D", "MYD88", "CD79B", "TP53", "BCL2", "SV:BCL2",
    "18q21.33(BCL2):AMP", "SV:BCL6", "SV:MYC", "TNFRSF14", "HLA-A", "HLA-B", "HLA-C",
    "PIM1", "BTG1", "BTG2", "SGK1", "NOTCH2", "SOCS1", "CARD11", "STAT6",
    "GNA13", "MEF2B", "EP300", "ARID1A", "HIST1H1E", "CD70", "FAS", "TMEM30A", "BCL6"
]


def load_ensembl_to_symbol():
    ens_to_sym = {}
    with gzip.open(RAW / "Homo_sapiens.gene_info.gz", "rt", encoding="utf-8", errors="ignore") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        i_tax = hdr.index("#tax_id")
        i_sym = hdr.index("Symbol")
        i_dbx = hdr.index("dbXrefs")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts[i_tax] != "9606":
                continue
            sym = parts[i_sym].strip()
            dbx = parts[i_dbx]
            if "Ensembl:ENSG" in dbx:
                for tok in dbx.split("|"):
                    if tok.startswith("Ensembl:ENSG"):
                        ens_to_sym[tok.split(":", 1)[1].strip()] = sym
    return ens_to_sym


def norm_id(s: str) -> str:
    s = str(s).upper().strip()
    s = s.replace("DLBCL-DFCI_", "").replace("DLBCL_DFCI_", "")
    s = re.sub(r"[^A-Z0-9]+", "_", s).strip("_")
    return s


def fisher_r_ci(r: float, n: int) -> tuple[float, float]:
    z = np.arctanh(np.clip(r, -0.999, 0.999))
    se = 1.0 / np.sqrt(max(n - 3, 1))
    return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))


def boot_diff_ci(a: np.ndarray, b: np.ndarray, fn=np.mean, n_boot: int = 3000, seed: int = 2026) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    obs = float(fn(a) - fn(b))
    diffs = np.array([
        fn(a[rng.integers(0, len(a), len(a))]) - fn(b[rng.integers(0, len(b), len(b))])
        for _ in range(n_boot)
    ])
    return obs, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def run_tcga_cd58_genotype_proof():
    """Audited TCGA-DLBC (n=48) CD58 DNA alteration -> mRNA dosage analysis."""
    print("\n=== PART B: Audited TCGA-DLBC (n=48) CD58 Genotype -> mRNA Analysis ===")
    base = "https://www.cbioportal.org/api"
    study = "dlbc_tcga_pan_can_atlas_2018"
    tcga_csv = CLEAN / "TCGA_DLBC_CD58_genotype_mRNA.csv"
    try:
        samples = pd.DataFrame(requests.get(f"{base}/studies/{study}/samples?pageSize=200", timeout=25).json())
        sids = samples["sampleId"].tolist()
        entrez_map = {965: "CD58", 2146: "EZH2", 567: "B2M", 3122: "HLA-DRA", 4261: "CIITA", 2213: "FCGR2B", 931: "MS4A1"}
        r_rna = requests.post(
            f"{base}/molecular-profiles/{study}_rna_seq_v2_mrna/molecular-data/fetch",
            json={"sampleIds": sids, "entrezGeneIds": list(entrez_map.keys())}, timeout=30
        )
        r_cna = requests.post(
            f"{base}/molecular-profiles/{study}_gistic/molecular-data/fetch",
            json={"sampleIds": sids, "entrezGeneIds": [965, 567, 2146]}, timeout=30
        )
        r_mut = requests.post(
            f"{base}/molecular-profiles/{study}_mutations/mutations/fetch?projection=DETAILED",
            json={"sampleIds": sids, "entrezGeneIds": [965, 567, 2146, 4261]}, timeout=30
        )
        rna_df = pd.DataFrame(r_rna.json())
        rna_df["gene"] = rna_df["entrezGeneId"].map(entrez_map)
        rna_piv = np.log2(rna_df.pivot_table(index="sampleId", columns="gene", values="value", aggfunc="first").clip(lower=0) + 1.0)

        cna_df = pd.DataFrame(r_cna.json())
        cna_df["gene"] = cna_df["entrezGeneId"].map(entrez_map)
        cna_piv = cna_df.pivot_table(index="sampleId", columns="gene", values="value", aggfunc="first").add_prefix("CNA_")

        mut_df = pd.DataFrame(r_mut.json())
        if len(mut_df) > 0:
            # Explicit non-silent filtering audit!
            mut_cd58_all = mut_df[mut_df["entrezGeneId"] == 965]
            print("  TCGA CD58 mutation types:", mut_cd58_all[["sampleId", "mutationType", "proteinChange"]].to_dict("records"))
            mut_nonsil = mut_df[~mut_df["mutationType"].astype(str).str.contains("Silent|Intron|IGR|UTR|RNA", case=False, na=False)]
            mut_cd58 = set(mut_nonsil[mut_nonsil["entrezGeneId"] == 965]["sampleId"])
            mut_b2m = set(mut_nonsil[mut_nonsil["entrezGeneId"] == 567]["sampleId"])
            mut_ezh2 = set(mut_nonsil[mut_nonsil["entrezGeneId"] == 2146]["sampleId"])
        else:
            mut_cd58, mut_b2m, mut_ezh2 = set(), set(), set()

        tcga = rna_piv.join(cna_piv, how="inner")
        tcga["MUT_CD58"] = tcga.index.isin(mut_cd58).astype(int)
        tcga["MUT_B2M"] = tcga.index.isin(mut_b2m).astype(int)
        tcga["MUT_EZH2"] = tcga.index.isin(mut_ezh2).astype(int)
        tcga["CD58_DNA_Loss"] = ((tcga["MUT_CD58"] == 1) | (tcga["CNA_CD58"] <= -1)).astype(int)
        tcga["CD58_Deep_or_Mut"] = ((tcga["MUT_CD58"] == 1) | (tcga["CNA_CD58"] <= -2)).astype(int)
        tcga.to_csv(tcga_csv)
    except Exception as e:
        print(f"  [WARN] Live cBioPortal query failed ({e}); loading cached {tcga_csv.name}")
        tcga = pd.read_csv(tcga_csv, index_col=0)

    # Rigorous summary table with BOTH mean (SD) & median (IQR), 2-sided & 1-sided MW P, and ordinal CNA trend!
    loss = tcga[tcga["CD58_DNA_Loss"] == 1]["CD58"].values
    wt34 = tcga[tcga["CD58_DNA_Loss"] == 0]["CD58"].values  # 33 diploid + 1 CNA=+1
    dip33 = tcga[(tcga["CD58_DNA_Loss"] == 0) & (tcga["CNA_CD58"] == 0)]["CD58"].values  # strict diploid WT

    _, p2_34 = stats.mannwhitneyu(loss, wt34, alternative="two-sided")
    _, p1_34 = stats.mannwhitneyu(loss, wt34, alternative="less")
    md_34, md_lo34, md_hi34 = boot_diff_ci(loss, wt34, np.mean)
    medd_34, medd_lo34, medd_hi34 = boot_diff_ci(loss, wt34, np.median)

    _, p2_33 = stats.mannwhitneyu(loss, dip33, alternative="two-sided")
    _, p1_33 = stats.mannwhitneyu(loss, dip33, alternative="less")
    md_33, md_lo33, md_hi33 = boot_diff_ci(loss, dip33, np.mean)

    # Formal ordinal copy-number trend test (Spearman across CNA in {-2, -1, 0, +1})
    rho_all, p_rho_all = stats.spearmanr(tcga["CNA_CD58"], tcga["CD58"])
    tcga_nomut = tcga[tcga["MUT_CD58"] == 0]
    rho_nomut, p_rho_nomut = stats.spearmanr(tcga_nomut["CNA_CD58"], tcga_nomut["CD58"])

    grp_rows = []
    def _add_grp(label, vals):
        q25, q75 = np.percentile(vals, [25, 75])
        grp_rows.append({
            "Group": label, "N": len(vals),
            "Mean_log2RNA": round(float(np.mean(vals)), 3),
            "SD_log2RNA": round(float(np.std(vals, ddof=1)), 3) if len(vals) > 1 else np.nan,
            "Median_log2RNA": round(float(np.median(vals)), 3),
            "IQR_Low": round(float(q25), 3), "IQR_High": round(float(q75), 3),
        })

    _add_grp("Altered (Non-silent Mut or CNA<=-1)", loss)
    _add_grp("No Del/Mut Control (33 Diploid + 1 CNA=+1)", wt34)
    _add_grp("Strict Diploid WT (CNA=0, No Mut)", dip33)
    _add_grp("Deep Del (CNA=-2) or Non-silent Mut", tcga[tcga["CD58_Deep_or_Mut"] == 1]["CD58"].values)
    _add_grp("Shallow Del Only (CNA=-1, No Mut)", tcga[(tcga["CNA_CD58"] == -1) & (tcga["MUT_CD58"] == 0)]["CD58"].values)
    for c_val in [-2, -1, 0, 1]:
        sv = tcga[tcga["CNA_CD58"] == c_val]["CD58"].values
        if len(sv) > 0:
            _add_grp(f"Ordinal_CNA == {c_val:+d} (All)", sv)

    grp_df = pd.DataFrame(grp_rows)
    tests_df = pd.DataFrame([
        {"Comparison": "Altered (n=14) vs No-Del/Mut (n=34)", "Mean_Diff": round(md_34, 3), "Mean_Diff_CI95": f"{md_lo34:.3f} to {md_hi34:.3f}",
         "Median_Diff": round(medd_34, 3), "Median_Diff_CI95": f"{medd_lo34:.3f} to {medd_hi34:.3f}",
         "P_TwoSided_MW": round(float(p2_34), 5), "P_OneSided_MW": round(float(p1_34), 5)},
        {"Comparison": "Altered (n=14) vs Strict Diploid WT (n=33)", "Mean_Diff": round(md_33, 3), "Mean_Diff_CI95": f"{md_lo33:.3f} to {md_hi33:.3f}",
         "Median_Diff": round(float(np.median(loss) - np.median(dip33)), 3), "Median_Diff_CI95": "",
         "P_TwoSided_MW": round(float(p2_33), 5), "P_OneSided_MW": round(float(p1_33), 5)},
        {"Comparison": "Ordinal CNA Dose-Response (All n=48, Spearman rho)", "Mean_Diff": round(float(rho_all), 3), "Mean_Diff_CI95": "",
         "Median_Diff": np.nan, "Median_Diff_CI95": "", "P_TwoSided_MW": round(float(p_rho_all), 5), "P_OneSided_MW": np.nan},
        {"Comparison": "Ordinal CNA Dose-Response (Non-mutated n=45, Spearman rho)", "Mean_Diff": round(float(rho_nomut), 3), "Mean_Diff_CI95": "",
         "Median_Diff": np.nan, "Median_Diff_CI95": "", "P_TwoSided_MW": round(float(p_rho_nomut), 5), "P_OneSided_MW": np.nan},
    ])
    grp_df.to_csv(TABLES / "ST8_TCGA_CD58_groups.csv", index=False)
    tests_df.to_csv(TABLES / "ST8_TCGA_CD58_tests.csv", index=False)
    print(grp_df.to_string(index=False))
    print(tests_df.to_string(index=False))


def main():
    print("=== PART A: Audited Chapuy 2018 Paired DNA + RNA (Explicit Denominators: 137 / 55 / 54 / 131) ===")
    ens_to_sym = load_ensembl_to_symbol()
    meta_geo, raw_expr = parse_mod.parse_series_matrix(RAW / "GSE98588_series_matrix.txt.gz", read_expr=True)
    probe_to_sym = {pid: ens_to_sym[str(pid).replace("_at", "").strip()]
                    for pid in raw_expr.index if str(pid).replace("_at", "").strip() in ens_to_sym}
    expr_geo = parse_mod.collapse_probes_to_genes(raw_expr, probe_to_sym, ensure_log2=True)
    meta_geo["norm_id"] = meta_geo["sample_title"].map(norm_id)

    broad = pd.read_csv(CHAPUY_DIR / "DLBCL_significant_event_matrix.txt", sep="\t", index_col=0)
    broad_norm_cols = {norm_id(c): c for c in broad.columns}
    meta_geo["broad_col"] = meta_geo["norm_id"].map(broad_norm_cols)

    cs_long = pd.read_csv(CHAPUY_DIR / "clinical_sample_long.csv")
    cp_long = pd.read_csv(CHAPUY_DIR / "clinical_patient_long.csv")
    ids_df = pd.read_csv(CHAPUY_DIR / "samples.csv")[["sampleId", "patientId"]].drop_duplicates()
    cs = cs_long.pivot_table(index="sampleId", columns="clinicalAttributeId", values="value", aggfunc="first")
    cp = cp_long.pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
    cbio = ids_df.merge(cs, on="sampleId", how="left").merge(cp, on="patientId", how="left")
    cbio["norm_id"] = cbio["sampleId"].map(norm_id)

    matched = meta_geo[meta_geo["broad_col"].notna()].copy()
    matched = matched.merge(cbio, on="norm_id", how="left").drop_duplicates("gsm_id").set_index("gsm_id")
    print(f"  1:1 Matched GSE98588 RNA <-> Broad DNA: N={len(matched)} | cBioPortal paired overlap: {matched['sampleId'].notna().sum()}")

    expr_p = expr_geo[matched.index]
    s_ch, _ = scr_mod.score_signatures(expr_p, "Chapuy_GSE98588")
    a1_raw = s_ch[["MHC_II_Presentation", "Complement_Classical", "Macrophage_ADCP", "NK_ADCC_Effector"]].mean(axis=1) - s_ch["DarkZone_MHG_Prolif"]
    matched["Axis1"] = (a1_raw - a1_raw.mean()) / a1_raw.std()
    for col in ["MHC_II_Presentation", "Complement_Classical", "Macrophage_ADCP", "NK_ADCC_Effector", "DarkZone_MHG_Prolif"]:
        matched[col] = s_ch[col]
    matched["EZH2_expr"] = s_ch["GENE_EZH2"] if "GENE_EZH2" in s_ch.columns else np.nan
    matched["FCGR2B"] = s_ch["GENE_FCGR2B"] if "GENE_FCGR2B" in s_ch.columns else np.nan

    # EXACT official Yoshihara 2013 ESTIMATE ssGSEA (is_affymetrix=True!)
    est_ch, est_meta = ext_mod.compute_official_estimate_ssgsea(expr_p, is_affymetrix=True)
    print(f"  Chapuy Official ESTIMATE ssGSEA matched: common={est_meta['n_common_genes']}, "
          f"stromal={est_meta['n_stromal_matched']}/141, immune={est_meta['n_immune_matched']}/141")
    matched = matched.join(est_ch)
    matched["ESTIMATE_Purity_Proxy"] = matched["ESTIMATE_Purity_Affy"]

    ev_raw = broad[matched["broad_col"].tolist()].T
    ev_raw.index = matched.index
    orig_event_names = list(ev_raw.columns)
    ev_bin = (ev_raw > 0).astype(int)
    derived_events = {
        "CD58_Mut_or_1p13Del": ((ev_bin["CD58"] == 1) | (ev_bin["1p13.1:DEL"] == 1)).astype(int),
        "MHCII_Epigenetic_EZH2_CREBBP_CIITA": ((ev_bin["EZH2"] == 1) | (ev_bin["CREBBP"] == 1) | (ev_bin["CIITA"] == 1) | (ev_bin["SV:CIITA"] == 1)).astype(int),
        "MHCI_Loss_B2M_HLA": ((ev_bin["B2M"] == 1) | (ev_bin["HLA-A"] == 1) | (ev_bin["HLA-B"] == 1) | (ev_bin["HLA-C"] == 1)).astype(int),
    }
    for k, v in derived_events.items():
        ev_bin[k] = v

    m1 = matched["Axis1"].median()
    matched["Axis1_Group"] = np.where(matched["Axis1"] >= m1, "Effector_Rich", "Prolif_Desert")
    matched["DNA_CD58_Loss"] = ev_bin["CD58_Mut_or_1p13Del"].values

    # 1. Validate Official ESTIMATE ssGSEA Purity vs Real WES ABSOLUTE DNA Purity (n=55)
    matched["DNA_Purity"] = pd.to_numeric(matched.get("PURITY_ABSOLUTE"), errors="coerce")
    vp = matched[["DNA_Purity", "ESTIMATE_Purity_Affy", "ESTIMATE_RelPurity_z", "ESTIMATE_Score_ssGSEA", "Axis1", "DNA_CD58_Loss"]].dropna()
    r_affy, p_affy = stats.pearsonr(vp["DNA_Purity"], vp["ESTIMATE_Purity_Affy"])
    r_affy_lo, r_affy_hi = fisher_r_ci(r_affy, len(vp))
    rho_affy, prho_affy = stats.spearmanr(vp["DNA_Purity"], vp["ESTIMATE_Purity_Affy"])
    r_z, p_z = stats.pearsonr(vp["DNA_Purity"], vp["ESTIMATE_RelPurity_z"])
    r_a1, p_a1 = stats.pearsonr(vp["DNA_Purity"], vp["Axis1"])
    r_a1_lo, r_a1_hi = fisher_r_ci(r_a1, len(vp))
    _, p_cd58_pur = stats.mannwhitneyu(vp.loc[vp["DNA_CD58_Loss"] == 1, "DNA_Purity"], vp.loc[vp["DNA_CD58_Loss"] == 0, "DNA_Purity"], alternative="two-sided")

    # CD58 DNA loss vs Axis1 in n=137 with exact mean diff + 95% CI!
    a1_loss = matched.loc[matched["DNA_CD58_Loss"] == 1, "Axis1"].values
    a1_wt = matched.loc[matched["DNA_CD58_Loss"] == 0, "Axis1"].values
    d_a1_cd58, d_lo, d_hi = boot_diff_ci(a1_loss, a1_wt, np.mean)
    _, p_a1_cd58 = stats.mannwhitneyu(a1_loss, a1_wt, alternative="two-sided")

    pur_val = pd.DataFrame([
        {"Metric": "WES_ABSOLUTE_Purity vs Official_ESTIMATE_Purity_Affy", "N": len(vp), "Stat": round(r_affy, 3),
         "CI95": f"{r_affy_lo:.3f} to {r_affy_hi:.3f}", "Spearman_rho": round(rho_affy, 3), "P_TwoSided": p_affy,
         "R2_Variance_Explained_%": round(100 * r_affy ** 2, 1)},
        {"Metric": "WES_ABSOLUTE_Purity vs Official_ESTIMATE_RelPurity_z", "N": len(vp), "Stat": round(r_z, 3),
         "CI95": f"{fisher_r_ci(r_z, len(vp))[0]:.3f} to {fisher_r_ci(r_z, len(vp))[1]:.3f}",
         "Spearman_rho": round(rho_affy, 3), "P_TwoSided": p_z, "R2_Variance_Explained_%": round(100 * r_z ** 2, 1)},
        {"Metric": "WES_ABSOLUTE_Purity vs RNA_Axis1", "N": len(vp), "Stat": round(r_a1, 3),
         "CI95": f"{r_a1_lo:.3f} to {r_a1_hi:.3f}", "Spearman_rho": round(float(stats.spearmanr(vp["DNA_Purity"], vp["Axis1"])[0]), 3),
         "P_TwoSided": p_a1, "R2_Variance_Explained_%": round(100 * r_a1 ** 2, 1)},
        {"Metric": "DNA_CD58_Loss vs WES_ABSOLUTE_Purity (MW)", "N": len(vp),
         "Stat": round(float(vp.loc[vp["DNA_CD58_Loss"]==1,"DNA_Purity"].mean() - vp.loc[vp["DNA_CD58_Loss"]==0,"DNA_Purity"].mean()), 3),
         "CI95": "", "Spearman_rho": np.nan, "P_TwoSided": round(float(p_cd58_pur), 4), "R2_Variance_Explained_%": np.nan},
        {"Metric": "DNA_CD58_Loss (n=26) vs RNA_Axis1 (All Paired n=137)", "N": len(matched),
         "Stat": round(d_a1_cd58, 3), "CI95": f"{d_lo:.3f} to {d_hi:.3f}",
         "Spearman_rho": np.nan, "P_TwoSided": round(float(p_a1_cd58), 4), "R2_Variance_Explained_%": np.nan},
    ])
    pur_val.to_csv(TABLES / "ST8_Chapuy_WES_purity_validation.csv", index=False)
    print("\n--- Chapuy WES ABSOLUTE Purity & Official ESTIMATE ssGSEA Validation ---")
    print(pur_val.to_string(index=False))

    # 2. Full 158-Event Broad Scan (explicit filter: >=5 altered & >=5 unaltered -> 144 original + 3 derived = 147)
    all_rows = []
    for ev in ev_bin.columns:
        m = ev_bin[ev].values
        n_alt = int(m.sum())
        n_wt = int(len(m) - n_alt)
        if n_alt < 5 or n_wt < 5:
            continue
        _, p_ev = stats.mannwhitneyu(matched.loc[m == 1, "Axis1"], matched.loc[m == 0, "Axis1"], alternative="two-sided")
        all_rows.append({
            "Event": ev,
            "Event_Source": "Derived_Composite" if ev in derived_events else "Original_Broad_Event",
            "N_Total": len(m), "N_Alt": n_alt, "N_Unaltered": n_wt,
            "Freq_%": round(100 * n_alt / len(m), 1),
            "Delta_Axis1": round(float(matched.loc[m == 1, "Axis1"].mean() - matched.loc[m == 0, "Axis1"].mean()), 3),
            "P_Axis1": p_ev,
        })
    all_df = pd.DataFrame(all_rows).sort_values("P_Axis1").reset_index(drop=True)
    # True BH FDR across all 147 tested rows AND strictly across the 144 original Broad events!
    _, q_147, _, _ = multipletests(all_df["P_Axis1"].values, method="fdr_bh")
    all_df["BH_FDR_All147"] = np.round(q_147, 4)
    all_df["BH_FDR_Orig144"] = np.nan
    orig_mask = all_df["Event_Source"] == "Original_Broad_Event"
    _, q_144, _, _ = multipletests(all_df.loc[orig_mask, "P_Axis1"].values, method="fdr_bh")
    all_df.loc[orig_mask, "BH_FDR_Orig144"] = np.round(q_144, 4)
    all_df["P_Axis1"] = all_df["P_Axis1"].round(5)
    all_df.to_csv(TABLES / "ST8_Chapuy_all158_genomic_events_vs_Axis1.csv", index=False)
    print(f"\n--- Chapuy Broad Event Scan (N=137, filter>=5): {len(all_df)} rows ({orig_mask.sum()} orig + {(~orig_mask).sum()} derived), min BH q={all_df['BH_FDR_All147'].min():.3f} ---")
    print(all_df.head(10).to_string(index=False))

    # Curated key events table (with BH FDR attached)
    q_lookup = all_df.set_index("Event")[["BH_FDR_All147", "BH_FDR_Orig144"]]
    test_events = list(derived_events.keys()) + [e for e in KEY_EVENTS if e in ev_bin.columns]
    rows = []
    eff_hi = matched["Axis1"] >= m1
    for ev in test_events:
        m = ev_bin[ev].values
        n_alt = int(m.sum())
        if n_alt < 4:
            continue
        _, p_a1_e = stats.mannwhitneyu(matched.loc[m == 1, "Axis1"], matched.loc[m == 0, "Axis1"], alternative="two-sided")
        _, p_mh = stats.mannwhitneyu(matched.loc[m == 1, "MHC_II_Presentation"], matched.loc[m == 0, "MHC_II_Presentation"], alternative="two-sided")
        _, p_dz = stats.mannwhitneyu(matched.loc[m == 1, "DarkZone_MHG_Prolif"], matched.loc[m == 0, "DarkZone_MHG_Prolif"], alternative="two-sided")
        _, p_fish = stats.fisher_exact([
            [int(ev_bin.loc[eff_hi, ev].sum()), int((1 - ev_bin.loc[eff_hi, ev]).sum())],
            [int(ev_bin.loc[~eff_hi, ev].sum()), int((1 - ev_bin.loc[~eff_hi, ev]).sum())]
        ])
        rows.append({
            "Event": ev, "N_Alt": n_alt, "Freq_%": round(100 * n_alt / len(matched), 1),
            "Delta_Axis1": round(float(matched.loc[m == 1, "Axis1"].mean() - matched.loc[m == 0, "Axis1"].mean()), 3),
            "P_Axis1": round(float(p_a1_e), 4),
            "BH_FDR_All147": float(q_lookup.loc[ev, "BH_FDR_All147"]) if ev in q_lookup.index else np.nan,
            "Delta_MHCII": round(float(matched.loc[m == 1, "MHC_II_Presentation"].mean() - matched.loc[m == 0, "MHC_II_Presentation"].mean()), 3),
            "P_MHCII": round(float(p_mh), 4),
            "Delta_DarkZone": round(float(matched.loc[m == 1, "DarkZone_MHG_Prolif"].mean() - matched.loc[m == 0, "DarkZone_MHG_Prolif"].mean()), 3),
            "P_DarkZone": round(float(p_dz), 4),
            "EffHigh_%": round(100 * ev_bin.loc[eff_hi, ev].mean(), 1),
            "ProlifDesert_%": round(100 * ev_bin.loc[~eff_hi, ev].mean(), 1),
            "P_Fisher": round(float(p_fish), 4),
        })
    pd.DataFrame(rows).sort_values("P_Axis1").to_csv(TABLES / "ST8_Chapuy_driver_mutations_by_Axis1.csv", index=False)

    # 3. Chapuy C1-C5 (n=55 paired) & Monti CCC (n=54 paired)
    if "CLUSTER" in matched.columns and matched["CLUSTER"].notna().sum() >= 20:
        sub_cl = matched.dropna(subset=["CLUSTER"])
        pd.crosstab(sub_cl["CLUSTER"], sub_cl["Axis1_Group"]).to_csv(TABLES / "ST8_Chapuy_C1_C5_by_Axis1.csv")
    if "CCC" in matched.columns and matched["CCC"].notna().sum() >= 20:
        sub_ccc = matched.dropna(subset=["CCC"])
        pd.crosstab(sub_ccc["CCC"], sub_ccc["Axis1_Group"]).to_csv(TABLES / "ST8_Chapuy_CCC_by_Axis1.csv")

    # Separate cBioPortal C1-C5 WES cohort (n=131 with valid cluster — explicitly saved with denominator!)
    cbio_full = cbio.dropna(subset=["CLUSTER"]).set_index("sampleId")
    cbio_muts = pd.read_csv(CHAPUY_DIR / "mutations.csv")
    nonsil = cbio_muts[~cbio_muts["mutationType"].astype(str).str.contains("Silent", case=False, na=False)]
    cbio_full["MUT_CD58"] = cbio_full.index.isin(set(nonsil[nonsil["hugoGeneSymbol"] == "CD58"]["sampleId"])).astype(int)
    cbio_full["MUT_EZH2"] = cbio_full.index.isin(set(nonsil[nonsil["hugoGeneSymbol"] == "EZH2"]["sampleId"])).astype(int)
    c131_sum = cbio_full.groupby("CLUSTER").agg(
        N_Cluster=("MUT_CD58", "count"),
        CD58_Mut_N=("MUT_CD58", "sum"),
        CD58_Mut_Pct=("MUT_CD58", lambda s: round(100 * s.mean(), 1)),
        EZH2_Mut_N=("MUT_EZH2", "sum"),
        EZH2_Mut_Pct=("MUT_EZH2", lambda s: round(100 * s.mean(), 1)),
    )
    c131_sum.to_csv(TABLES / "ST8_Chapuy_separate_cBioPortal_n131_C1C5.csv")

    keep_ev_cols = [c for c in test_events if c in ev_bin.columns]
    full_ch = pd.concat([matched, ev_bin[keep_ev_cols].add_prefix("ALT_")], axis=1)
    full_ch.to_csv(CLEAN / "Chapuy_paired_DNA_RNA_scored.csv")
    print(f"[SAVED] Chapuy paired (N={len(full_ch)}, WES purity n={len(vp)}, CCC n={matched['CCC'].notna().sum()}, separate cBioPortal C1-C5 n={len(cbio_full)})")

    run_tcga_cd58_genotype_proof()


if __name__ == "__main__":
    main()
