"""
ExternalSignatures.py
Exact Python implementations of externally published benchmark signatures:
  1. ESTIMATE ssGSEA (Yoshihara et al., Nature Communications 2013; matching tidyestimate::estimate_score):
     - Filters expression matrix to official 10,391 ESTIMATE common HGNC genes
     - Per-sample average-rank normalization (10,000 * rank / n_genes)
     - ssGSEA enrichment score (alpha = 0.25) for 141 Stromal & 141 Immune genes
     - ESTIMATE score = Stromal + Immune (higher => lower tumor purity)
     - For Affymetrix platforms: Purity = cos(0.6049872018 + 0.0001467884 * ESTIMATE)
  2. Ennishi 104-Gene DHITsig (Ennishi et al., J Clin Oncol 2019; official weights from ajiangsfu/PRPS):
     - Weighted linear predictor sum_j w_j * z_j across all matched DHITsig genes
       (with HGNC alias resolution e.g. ACPP -> ACP3, LRRC75A-AS1 -> SNHG29)
     - Higher DHITsig = Dark-Zone / MYC / High-Grade proliferation; lower = Light-Zone / Host-rich.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

PROJ = Path(__file__).resolve().parent.parent
EXT_DIR = PROJ / "data" / "external_signatures"

# Verified HGNC alias map for older symbols in published gene lists
KNOWN_HGNC_ALIASES = {
    "ACPP": "ACP3",
    "LRRC75A-AS1": "SNHG29",
    "FYB": "FYB1",
    "H2AFX": "H2AX",
    "HIST1H1E": "H1-4",
}


def _resolve_gene_symbol(g: str, expr_index: set[str]) -> str | None:
    if g in expr_index:
        return g
    alias = KNOWN_HGNC_ALIASES.get(g)
    if alias and alias in expr_index:
        return alias
    return None


def compute_official_estimate_ssgsea(expr_df: pd.DataFrame, is_affymetrix: bool = False) -> tuple[pd.DataFrame, dict]:
    """
    Exact translation of Yoshihara et al. (2013) / tidyestimate::estimate_score().
    Parameters
    ----------
    expr_df : DataFrame (genes x samples), indexed by HGNC gene symbol.
    is_affymetrix : bool, whether to compute Affymetrix purity formula.
    """
    gs_df = pd.read_csv(EXT_DIR / "ESTIMATE_Yoshihara2013_141genes.csv")
    cg_df = pd.read_csv(EXT_DIR / "ESTIMATE_common_genes.csv")

    expr_set = set(expr_df.index)
    common_syms = set(cg_df["hgnc_symbol"].dropna().astype(str).unique())

    # Filter expression matrix to ESTIMATE common genes (plus any signature genes present)
    stromal_genes = [g for g in gs_df["stromal_signature"].dropna().astype(str) if _resolve_gene_symbol(g, expr_set)]
    stromal_mapped = [_resolve_gene_symbol(g, expr_set) for g in stromal_genes]
    immune_genes = [g for g in gs_df["immune_signature"].dropna().astype(str) if _resolve_gene_symbol(g, expr_set)]
    immune_mapped = [_resolve_gene_symbol(g, expr_set) for g in immune_genes]

    keep_genes = [g for g in expr_df.index if (g in common_syms) or (g in stromal_mapped) or (g in immune_mapped)]
    sub = expr_df.loc[keep_genes].copy()
    sub = sub.dropna(how="all")

    n_genes, n_samples = sub.shape
    vals = sub.values.astype(np.float64)
    gene_names = sub.index.values

    # Exact tidyestimate step: apply(2, rank, ties.method = "average") -> 10000 * rank / nrow
    ranked = np.zeros_like(vals)
    for j in range(n_samples):
        col = vals[:, j]
        # Replace any NaN with column min before ranking
        if np.isnan(col).any():
            col = np.where(np.isnan(col), np.nanmin(col), col)
        ranked[:, j] = 10000.0 * rankdata(col, method="average") / n_genes

    def _ssgsea_es(hit_set: set[str]) -> np.ndarray:
        hit_mask_orig = np.array([g in hit_set for g in gene_names], dtype=np.float64)
        es = np.zeros(n_samples, dtype=np.float64)
        n_miss = np.sum(1.0 - hit_mask_orig)
        if np.sum(hit_mask_orig) == 0 or n_miss == 0:
            return es
        for j in range(n_samples):
            order = np.argsort(-ranked[:, j], kind="mergesort")
            ord_r = ranked[order, j] ** 0.25
            h = hit_mask_orig[order]
            no_h = 1.0 - h
            hit_sum = np.sum(ord_r * h)
            hit_reward = np.cumsum((h * ord_r) / hit_sum)
            no_hit_pen = np.cumsum(no_h / n_miss)
            es[j] = float(np.sum(hit_reward - no_hit_pen))
        return es

    es_stromal = _ssgsea_es(set(stromal_mapped))
    es_immune = _ssgsea_es(set(immune_mapped))
    es_total = es_stromal + es_immune

    res = pd.DataFrame({
        "ESTIMATE_Stromal_ssGSEA": es_stromal,
        "ESTIMATE_Immune_ssGSEA": es_immune,
        "ESTIMATE_Score_ssGSEA": es_total,
    }, index=sub.columns)

    # Higher ESTIMATE score = more immune+stromal infiltration = lower tumor purity
    # Standardize inverse ESTIMATE score as relative purity covariate for RNA-seq
    res["ESTIMATE_RelPurity_z"] = -(res["ESTIMATE_Score_ssGSEA"] - res["ESTIMATE_Score_ssGSEA"].mean()) / (res["ESTIMATE_Score_ssGSEA"].std() + 1e-12)
    if is_affymetrix:
        pur = np.cos(0.6049872018 + 0.0001467884 * res["ESTIMATE_Score_ssGSEA"].values)
        res["ESTIMATE_Purity_Affy"] = np.where(pur < 0, np.nan, pur)

    meta = {
        "n_common_genes": int(n_genes),
        "n_stromal_matched": len(set(stromal_mapped)),
        "n_stromal_total": int(gs_df["stromal_signature"].notna().sum()),
        "n_immune_matched": len(set(immune_mapped)),
        "n_immune_total": int(gs_df["immune_signature"].notna().sum()),
    }
    return res, meta


def compute_official_ennishi_dhitsig(expr_df: pd.DataFrame) -> tuple[pd.Series, dict]:
    """
    Exact Ennishi et al. (JCO 2019) 104-gene DHITsig weighted linear predictor
    using official feature weights from ajiangsfu/PRPS (inst/extdata/DHITsig.rda).
    """
    dhit = pd.read_csv(EXT_DIR / "DHITsig_Ennishi2019_104genes.csv")
    expr_set = set(expr_df.index)

    matched_genes = []
    weights = []
    for _, row in dhit.iterrows():
        sym = _resolve_gene_symbol(str(row["Gene"]), expr_set)
        if sym is not None:
            matched_genes.append(sym)
            weights.append(float(row["Weight"]))

    sub = expr_df.loc[matched_genes]
    # Gene-wise standardization across cohort before weighted linear sum
    stds = sub.std(axis=1).replace(0, np.nan)
    z = sub.sub(sub.mean(axis=1), axis=0).div(stds, axis=0)
    valid = z.notna().all(axis=1)
    w_arr = np.array(weights)[valid.values]
    z_valid = z.loc[valid]
    raw_score = pd.Series(w_arr @ z_valid.values, index=expr_df.columns, name="Ennishi104_DHITsig_raw")
    z_score = (raw_score - raw_score.mean()) / (raw_score.std() + 1e-12)
    z_score.name = "Ennishi104_DHITsig"

    meta = {
        "n_matched": int(valid.sum()),
        "n_total": int(len(dhit)),
        "n_pos_weights": int((w_arr > 0).sum()),
        "n_neg_weights": int((w_arr < 0).sum()),
    }
    return z_score, meta
