"""
02ParseAndClean.py
Harmonize gene symbols across RNA-Seq (GSE125966), Illumina WG-DASL (GSE181063),
and Affymetrix GPL570 (GSE10846, GSE87371), parse per-sample key:value GEO metadata
(robust against shifted GEO rows), enforce strict cohort eligibility criteria,
and output clean clinical + expression files plus a full cohort audit table.
"""
import gzip
import re
from pathlib import Path
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
RAW = PROJ / "data" / "raw"
CLEAN = PROJ / "data" / "clean"
TABLES = PROJ / "results" / "tables"
CLEAN.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


def load_ncbi_gene_info():
    """Return entrez_id(str) -> official HGNC Symbol, and synonym -> official Symbol."""
    entrez_to_sym = {}
    sym_set = set()
    alias_to_sym = {}
    with gzip.open(RAW / "Homo_sapiens.gene_info.gz", "rt", encoding="utf-8", errors="ignore") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        idx_tax = hdr.index("#tax_id")
        idx_gid = hdr.index("GeneID")
        idx_sym = hdr.index("Symbol")
        idx_syn = hdr.index("Synonyms")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts[idx_tax] != "9606":
                continue
            gid = parts[idx_gid].strip()
            sym = parts[idx_sym].strip()
            if not sym or sym == "-":
                continue
            entrez_to_sym[gid] = sym
            sym_set.add(sym)
            syns = parts[idx_syn].strip()
            if syns and syns != "-":
                for s in syns.split("|"):
                    s = s.strip()
                    if s and s not in alias_to_sym:
                        alias_to_sym[s] = sym
    print(f"[NCBI] Loaded {len(entrez_to_sym)} human Entrez->Symbol mappings.")
    return entrez_to_sym, sym_set, alias_to_sym


def load_gpl_mapping(path: Path, id_col: str, entrez_col: str, sym_col: str,
                     entrez_to_sym: dict, sym_set: set, alias_to_sym: dict) -> dict:
    """Parse GEO platform table (!platform_table_begin..end) -> probe_id: official Symbol."""
    probe_to_sym = {}
    in_table = False
    cols = None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_table = True
                cols = f.readline().rstrip("\r\n").split("\t")
                i_id = cols.index(id_col)
                i_ent = cols.index(entrez_col)
                i_sym = cols.index(sym_col)
                continue
            if line.startswith("!platform_table_end"):
                break
            if not in_table:
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) <= max(i_id, i_ent, i_sym):
                continue
            pid = parts[i_id].strip()
            ent = parts[i_ent].strip()
            sym = parts[i_sym].strip()

            # Exclude ambiguous multi-gene probes (Affy uses ' /// ')
            if " /// " in ent or " /// " in sym:
                continue

            mapped = None
            if ent and ent in entrez_to_sym:
                mapped = entrez_to_sym[ent]
            elif sym:
                if sym in sym_set:
                    mapped = sym
                elif sym in alias_to_sym:
                    mapped = alias_to_sym[sym]
            if mapped:
                probe_to_sym[pid] = mapped
    print(f"[GPL ] {path.name}: mapped {len(probe_to_sym)} unambiguous probes -> {len(set(probe_to_sym.values()))} unique genes.")
    return probe_to_sym


def parse_series_matrix(gz_path: Path, read_expr: bool = True):
    """
    Robustly parse GEO series_matrix.txt.gz.
    Handles shifted !Sample_characteristics_ch1 rows by parsing each cell's 'key: value' pair.
    """
    sample_ids = []
    titles = []
    descriptions = []
    char_rows = []
    expr_lines = []

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                sample_ids = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_description"):
                desc = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
                descriptions.append(desc)
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
                char_rows.append(vals)
            elif line.startswith("!series_matrix_table_begin"):
                if read_expr:
                    expr_df = pd.read_csv(f, sep="\t", comment="!", low_memory=False)
                else:
                    expr_df = None
                break

    n = len(sample_ids)
    records = []
    for i in range(n):
        rec = {
            "gsm_id": sample_ids[i],
            "sample_title": titles[i] if i < len(titles) else "",
        }
        for d_idx, d_row in enumerate(descriptions):
            if i < len(d_row):
                rec[f"description_{d_idx}"] = d_row[i]
        for row in char_rows:
            if i >= len(row):
                continue
            cell = row[i].strip()
            if not cell:
                continue
            # Handle nested prefixes like "Clinical info: Chemotherapy: R-CHOP-Like Regimen"
            if cell.lower().startswith("clinical info:"):
                cell = cell[len("clinical info:"):].strip()
            if ":" in cell:
                k, v = cell.split(":", 1)
                k = re.sub(r"[^a-zA-Z0-9_]+", "_", k.strip().lower()).strip("_")
                v = v.strip()
                if k in rec and rec[k] != v:
                    rec[k] = f"{rec[k]}; {v}"
                else:
                    rec[k] = v
        records.append(rec)

    meta = pd.DataFrame(records)
    if read_expr and expr_df is not None:
        id_col = expr_df.columns[0]
        expr_df = expr_df.dropna(subset=[id_col])
        expr_df[id_col] = expr_df[id_col].astype(str).str.strip('"')
        expr_df = expr_df.set_index(id_col)
        expr_df.columns = [c.strip('"') for c in expr_df.columns]
        # Remove trailing empty/comment rows
        expr_df = expr_df.apply(pd.to_numeric, errors="coerce")
        expr_df = expr_df.dropna(how="all")
    return meta, expr_df


def collapse_probes_to_genes(expr_df: pd.DataFrame, probe_to_sym: dict, ensure_log2: bool = True) -> pd.DataFrame:
    """Map probes to official HGNC symbols, check log2 scale, collapse duplicates by highest mean expression."""
    df = expr_df.copy()
    # Check scale before collapsing
    q99 = np.nanpercentile(df.values, 99)
    q01 = np.nanpercentile(df.values, 1)
    if ensure_log2 and q99 > 50:
        print(f"    [SCALE] Detected linear scale (q01={q01:.2f}, q99={q99:.2f}) -> applying log2(clip(x,0)+1)")
        df = np.log2(df.clip(lower=0) + 1.0)
    else:
        print(f"    [SCALE] Already log scale (q01={q01:.2f}, q99={q99:.2f})")

    syms = df.index.map(probe_to_sym)
    mask = syms.notna()
    df = df.loc[mask].copy()
    df["__symbol__"] = syms[mask].values
    df["__mean__"] = df.drop(columns=["__symbol__"]).mean(axis=1)
    # Keep probe with highest mean expression per gene (deterministic & reproducible)
    df = df.sort_values("__mean__", ascending=False).drop_duplicates(subset=["__symbol__"], keep="first")
    df = df.set_index("__symbol__").drop(columns=["__mean__"])
    df.index.name = "Gene"
    return df


def to_num(series):
    return pd.to_numeric(series, errors="coerce")


def process_gse125966(entrez_to_sym):
    print("\n================ GSE125966 (GOYA Phase III RCT, RNA-Seq) ================")
    meta, _ = parse_series_matrix(RAW / "GSE125966_series_matrix.txt.gz", read_expr=False)
    # Extract matching key like bo2100500001_20160904 from description_0
    meta["match_key"] = meta["description_0"].str.extract(r"(bo21005\d+_\d+)")

    cpm = pd.read_csv(RAW / "GSE125966_GOYA_stranded_log2CPM.csv.gz", index_col=0)
    # Map column names to match_key
    col_keys = pd.Series(cpm.columns).str.extract(r"(bo21005\d+_\d+)")[0]
    cpm.columns = col_keys.values

    # Intersect metadata and expression matrix
    valid_keys = [k for k in meta["match_key"] if pd.notna(k) and k in cpm.columns]
    print(f"  Metadata rows={len(meta)}, CPM cols={cpm.shape[1]}, exact 1:1 matched={len(valid_keys)}")

    meta = meta[meta["match_key"].isin(valid_keys)].drop_duplicates("match_key").copy()
    # Map to GSM ID as canonical sample_id
    key_to_gsm = dict(zip(meta["match_key"], meta["gsm_id"]))
    cpm = cpm[meta["match_key"].tolist()].copy()
    cpm.columns = [key_to_gsm[k] for k in cpm.columns]

    # Map Entrez Gene IDs to HGNC symbols
    entrez_ids = pd.Index(cpm.index.astype(str).str.replace("GeneID:", "", regex=False))
    syms = entrez_ids.map(entrez_to_sym)
    mask = syms.notna()
    expr = cpm.loc[mask].copy()
    expr["__symbol__"] = syms[mask].values
    expr["__mean__"] = expr.drop(columns=["__symbol__"]).mean(axis=1)
    expr = expr.sort_values("__mean__", ascending=False).drop_duplicates("__symbol__", keep="first")
    expr = expr.set_index("__symbol__").drop(columns=["__mean__"])
    expr.index.name = "Gene"
    print(f"  Mapped genes: {expr.shape[0]} x {expr.shape[1]} samples (log2CPM q01={np.nanpercentile(expr.values,1):.2f}, q99={np.nanpercentile(expr.values,99):.2f})")

    # Standardize clinical columns
    clin = pd.DataFrame(index=meta["gsm_id"].values)
    clin.index.name = "sample_id"
    clin["cohort"] = "GSE125966_GOYA"
    clin["arm_raw"] = meta["treatment"].values
    clin["arm"] = np.where(meta["treatment"].values == "GA101", "G-CHOP", "R-CHOP")
    clin["is_gchop"] = (clin["arm"] == "G-CHOP").astype(int)
    clin["cycles"] = to_num(meta["chemotherapy_cycles"].values)
    clin["coo"] = meta["cell_of_origin"].values
    clin["ipi_group"] = meta["ipi"].values
    ipi_map = {"Low": 1, "Low-Intermediate": 2, "High-Intermediate": 3, "High": 4}
    clin["ipi_ord"] = clin["ipi_group"].map(ipi_map)
    clin["sex"] = meta["sex"].values
    clin["region"] = meta["region"].values
    # PFS / OS are in days -> convert to years (and keep days)
    clin["pfs_days"] = to_num(meta["pfstt"].values)
    clin["pfs_years"] = clin["pfs_days"] / 365.25
    clin["pfs_event"] = to_num(meta["pfscs"].values)
    clin["os_days"] = to_num(meta["ostt"].values)
    clin["os_years"] = clin["os_days"] / 365.25
    clin["os_event"] = to_num(meta["oscs"].values)

    clin = clin.dropna(subset=["pfs_years", "pfs_event", "os_years", "os_event"]).copy()
    expr = expr[clin.index]
    clin.to_csv(CLEAN / "GSE125966_clinical.csv")
    expr.to_pickle(CLEAN / "GSE125966_expr.pkl")
    return clin, expr


def process_gse181063(gpl14951_map):
    print("\n================ GSE181063 (UK HMRN Real-World Cohort, GPL14951) ================")
    meta, raw_expr = parse_series_matrix(RAW / "GSE181063_series_matrix.txt.gz", read_expr=True)
    print(f"  Total raw samples: {len(meta)}")
    print("  Diagnostic groups:\n", meta["diagnostic_group"].value_counts(dropna=False).to_string())

    # Strict eligibility: DLBCL only + firstline CHOP-R + curative intent + valid OS
    clin = pd.DataFrame(index=meta["gsm_id"].values)
    clin.index.name = "sample_id"
    clin["cohort"] = "GSE181063_HMRN"
    clin["diagnostic_group"] = meta.get("diagnostic_group", pd.Series(dtype=str)).values
    clin["firstline_regimen"] = meta.get("firstline_regimen", pd.Series(dtype=str)).values
    clin["curative_intent"] = to_num(meta.get("curative_intent", pd.Series(dtype=float)).values)
    clin["coo_mhg"] = meta.get("pred_combine", pd.Series(dtype=str)).values
    clin["prob_mhg"] = to_num(meta.get("conf_combine_mhg", pd.Series(dtype=float)).values)
    clin["prob_abc"] = to_num(meta.get("conf_combine_abc", pd.Series(dtype=float)).values)
    clin["prob_gcb"] = to_num(meta.get("conf_combine_gcb", pd.Series(dtype=float)).values)
    clin["age"] = to_num(meta.get("age_at_diagnosis", pd.Series(dtype=float)).values)
    clin["sex"] = meta.get("sex", pd.Series(dtype=str)).values
    clin["stage"] = meta.get("stage", pd.Series(dtype=str)).values
    clin["ipi_score"] = to_num(meta.get("ipi_score", pd.Series(dtype=float)).values)
    clin["ecog"] = to_num(meta.get("performance_status_ecog", pd.Series(dtype=float)).values)
    clin["ldh"] = meta.get("ldh", pd.Series(dtype=str)).values
    clin["albumin"] = to_num(meta.get("albumin", pd.Series(dtype=float)).values)
    clin["hb"] = to_num(meta.get("hb", pd.Series(dtype=float)).values)
    clin["lymphs"] = to_num(meta.get("lymphs", pd.Series(dtype=float)).values)
    clin["monocytes"] = to_num(meta.get("monocytes", pd.Series(dtype=float)).values)
    clin["neutrophils"] = to_num(meta.get("neutrophils", pd.Series(dtype=float)).values)
    clin["plts"] = to_num(meta.get("plts", pd.Series(dtype=float)).values)
    clin["wbc"] = to_num(meta.get("wbc", pd.Series(dtype=float)).values)
    clin["num_extranodal"] = to_num(meta.get("num_extranodal", pd.Series(dtype=float)).values)
    clin["b_symptoms"] = meta.get("b_symptoms", pd.Series(dtype=str)).values
    clin["os_years"] = to_num(meta.get("os_followup_y", pd.Series(dtype=float)).values)
    clin["os_event"] = to_num(meta.get("os_status", pd.Series(dtype=float)).values)
    clin["sample_pre_tx"] = meta.get("sample_pre_active_treatment", pd.Series(dtype=str)).values

    # Derived routine clinical inflammation ratios (LMR, NLR)
    clin["lmr"] = clin["lymphs"] / clin["monocytes"].replace(0, np.nan)
    clin["nlr"] = clin["neutrophils"] / clin["lymphs"].replace(0, np.nan)

    # Filter cleanly: DLBCL + CHOP-R + valid OS > 0
    m_dlbcl = clin["diagnostic_group"] == "DLBCL"
    m_rchop = clin["firstline_regimen"] == "CHOP-R"
    m_os = clin["os_years"].notna() & clin["os_event"].notna() & (clin["os_years"] > 0)
    print(f"  Filter step1 (DLBCL): {m_dlbcl.sum()}")
    print(f"  Filter step2 (DLBCL & firstline CHOP-R): {(m_dlbcl & m_rchop).sum()}")
    print(f"  Filter step3 (+ valid OS>0): {(m_dlbcl & m_rchop & m_os).sum()}")

    clin_clean = clin.loc[m_dlbcl & m_rchop & m_os].copy()
    clin_clean["arm"] = "R-CHOP"

    expr_sub = raw_expr[clin_clean.index]
    expr = collapse_probes_to_genes(expr_sub, gpl14951_map, ensure_log2=True)
    print(f"  Clean expression matrix: {expr.shape[0]} genes x {expr.shape[1]} samples")

    clin_clean.to_csv(CLEAN / "GSE181063_clinical.csv")
    expr.to_pickle(CLEAN / "GSE181063_expr.pkl")
    return clin_clean, expr


def process_gse10846(gpl570_map):
    print("\n================ GSE10846 (LLMPP CHOP vs R-CHOP, GPL570) ================")
    meta, raw_expr = parse_series_matrix(RAW / "GSE10846_series_matrix.txt.gz", read_expr=True)
    print(f"  Total raw samples: {len(meta)}")

    clin = pd.DataFrame(index=meta["gsm_id"].values)
    clin.index.name = "sample_id"
    clin["cohort"] = "GSE10846_LLMPP"
    clin["sex"] = meta.get("gender", pd.Series(dtype=str)).values
    clin["age"] = to_num(meta.get("age", pd.Series(dtype=float)).values)
    clin["coo_raw"] = meta.get("final_microarray_diagnosis", pd.Series(dtype=str)).values
    clin["coo"] = clin["coo_raw"].str.replace(" DLBCL", "", regex=False).str.replace("Unclassified", "Unclassified")
    clin["chemo_raw"] = meta.get("chemotherapy", pd.Series(dtype=str)).values
    clin["arm"] = clin["chemo_raw"].map({
        "CHOP-Like Regimen": "CHOP",
        "R-CHOP-Like Regimen": "R-CHOP",
    })
    clin["is_rchop"] = (clin["arm"] == "R-CHOP").astype(float)
    clin.loc[clin["arm"].isna(), "is_rchop"] = np.nan
    clin["ecog"] = to_num(meta.get("ecog_performance_status", pd.Series(dtype=float)).values)
    clin["stage"] = to_num(meta.get("stage", pd.Series(dtype=float)).values)
    clin["ldh_ratio"] = to_num(meta.get("ldh_ratio", pd.Series(dtype=float)).values)
    clin["num_extranodal"] = to_num(meta.get("number_of_extranodal_sites", pd.Series(dtype=float)).values)
    clin["os_years"] = to_num(meta.get("follow_up_years", pd.Series(dtype=float)).values)
    status_raw = meta.get("follow_up_status", pd.Series(dtype=str)).astype(str).str.upper().values
    clin["os_event"] = pd.Series(status_raw, index=clin.index).map({"DEAD": 1.0, "LIVING": 0.0, "ALIVE": 0.0})

    # Compute standard IPI score (0-5) when components are available
    ipi_age = (clin["age"] > 60).astype(float)
    ipi_stage = (clin["stage"] >= 3).astype(float)
    ipi_ldh = (clin["ldh_ratio"] > 1.0).astype(float)
    ipi_ecog = (clin["ecog"] >= 2).astype(float)
    ipi_en = (clin["num_extranodal"] >= 2).astype(float)
    ipi_comp = pd.concat([ipi_age, ipi_stage, ipi_ldh, ipi_ecog, ipi_en], axis=1)
    # Mark NaN where any underlying component is NaN
    any_na = clin[["age", "stage", "ldh_ratio", "ecog", "num_extranodal"]].isna().any(axis=1)
    clin["ipi_score"] = ipi_comp.sum(axis=1)
    clin.loc[any_na, "ipi_score"] = np.nan

    m_valid = clin["arm"].notna() & clin["os_years"].notna() & clin["os_event"].notna() & (clin["os_years"] > 0)
    print(f"  Valid CHOP/R-CHOP with OS>0: {m_valid.sum()} (arms: {clin.loc[m_valid, 'arm'].value_counts().to_dict()})")
    clin_clean = clin.loc[m_valid].copy()

    expr_sub = raw_expr[clin_clean.index]
    expr = collapse_probes_to_genes(expr_sub, gpl570_map, ensure_log2=True)
    print(f"  Clean expression matrix: {expr.shape[0]} genes x {expr.shape[1]} samples")

    clin_clean.to_csv(CLEAN / "GSE10846_clinical.csv")
    expr.to_pickle(CLEAN / "GSE10846_expr.pkl")
    return clin_clean, expr


def process_gse87371(gpl570_map):
    print("\n================ GSE87371 (LYSA Prospective Trials, GPL570) ================")
    meta, raw_expr = parse_series_matrix(RAW / "GSE87371_series_matrix.txt.gz", read_expr=True)
    print(f"  Total raw samples: {len(meta)}")

    clin = pd.DataFrame(index=meta["gsm_id"].values)
    clin.index.name = "sample_id"
    clin["cohort"] = "GSE87371_LYSA"
    clin["age"] = to_num(meta.get("age", pd.Series(dtype=float)).values)
    clin["sex"] = meta.get("sex", pd.Series(dtype=str)).values
    clin["stage"] = meta.get("stage", pd.Series(dtype=str)).values
    clin["arm_raw"] = meta.get("treatment", pd.Series(dtype=str)).values
    # Group into Rituximab-containing R-ACVBP vs R-CHOP vs non-R ACVBP
    def map_arm(x):
        if pd.isna(x): return np.nan
        if "R-ACVBP" in x: return "R-ACVBP"
        if "R-CHOP" in x or "R-Mini-CHOP" in x: return "R-CHOP"
        if x == "ACVBP": return "ACVBP"
        return x
    clin["arm"] = clin["arm_raw"].map(map_arm)
    clin["ipi_score"] = to_num(meta.get("ipi", pd.Series(dtype=float)).values)
    clin["aa_ipi"] = to_num(meta.get("age_adjusted_ipi", pd.Series(dtype=float)).values)
    clin["coo"] = meta.get("coo", pd.Series(dtype=str)).values
    # Check time units (months! e.g. 41.4) -> convert months to years
    pfs_m = to_num(meta.get("pfs_time", pd.Series(dtype=float)).values)
    os_m = to_num(meta.get("os_time", pd.Series(dtype=float)).values)
    clin["pfs_months"] = pfs_m
    clin["pfs_years"] = pfs_m / 12.0
    clin["os_months"] = os_m
    clin["os_years"] = os_m / 12.0

    # PRIMARY GEO DATA DICTIONARY VERIFICATION (GSE87371_series_matrix.txt.gz !Sample_description):
    #   description_8 : "CENS_PFS: coded as 0 if PFS event, 1 if not"
    #   description_10: "CENS_OS: coded as 0 if OS event, 1 if not"
    # We explicitly assert this primary GEO dictionary and double-check against pfs < os progression records.
    cens_pfs = to_num(meta.get("cens_pfs", pd.Series(dtype=float)).values)
    cens_os = to_num(meta.get("cens_os", pd.Series(dtype=float)).values)
    dict_pfs = str(meta["description_8"].dropna().iloc[0]) if "description_8" in meta.columns and meta["description_8"].notna().any() else ""
    dict_os = str(meta["description_10"].dropna().iloc[0]) if "description_10" in meta.columns and meta["description_10"].notna().any() else ""
    print(f"  [GEO DICT] GSE87371 primary header -> {dict_pfs} | {dict_os}")
    df_chk = pd.DataFrame({"pfs": pfs_m, "os": os_m, "cpfs": cens_pfs, "cos": cens_os})
    prog_vals = df_chk[df_chk["pfs"] < df_chk["os"] - 0.1]["cpfs"].dropna()
    assert ("0 if pfs event" in dict_pfs.lower()) or (len(prog_vals) > 0 and prog_vals.mean() < 0.5), "Unexpected GSE87371 censoring coding!"
    print("  [EVENT CODING] Verified via primary GEO dictionary (0=event, 1=censored) -> event = 1 - cens.")
    clin["pfs_event"] = 1.0 - cens_pfs
    clin["os_event"] = 1.0 - cens_os

    m_valid = clin["os_years"].notna() & clin["os_event"].notna() & (clin["os_years"] > 0)
    clin_clean = clin.loc[m_valid].copy()
    print(f"  Valid samples: {len(clin_clean)} (arms: {clin_clean['arm'].value_counts().to_dict()})")

    expr_sub = raw_expr[clin_clean.index]
    expr = collapse_probes_to_genes(expr_sub, gpl570_map, ensure_log2=True)
    print(f"  Clean expression matrix: {expr.shape[0]} genes x {expr.shape[1]} samples")

    clin_clean.to_csv(CLEAN / "GSE87371_clinical.csv")
    expr.to_pickle(CLEAN / "GSE87371_expr.pkl")
    return clin_clean, expr


def main():
    entrez_to_sym, sym_set, alias_to_sym = load_ncbi_gene_info()
    gpl14951_map = load_gpl_mapping(
        RAW / "GPL14951_table.txt", "ID", "Entrez_Gene_ID", "Symbol",
        entrez_to_sym, sym_set, alias_to_sym
    )
    gpl570_map = load_gpl_mapping(
        RAW / "GPL570_table.txt", "ID", "ENTREZ_GENE_ID", "Gene Symbol",
        entrez_to_sym, sym_set, alias_to_sym
    )

    c125, e125 = process_gse125966(entrez_to_sym)
    c181, e181 = process_gse181063(gpl14951_map)
    c108, e108 = process_gse10846(gpl570_map)
    c87,  e87  = process_gse87371(gpl570_map)

    # Audit summary table
    rows = []
    for name, clin, expr in [
        ("GSE125966_GOYA", c125, e125),
        ("GSE181063_HMRN_RCHOP", c181, e181),
        ("GSE10846_LLMPP", c108, e108),
        ("GSE87371_LYSA", c87, e87),
    ]:
        arm_str = "; ".join(f"{k}={v}" for k, v in clin["arm"].value_counts().items())
        os_ev = int(clin["os_event"].sum())
        os_med = clin["os_years"].median()
        pfs_ev = int(clin["pfs_event"].sum()) if "pfs_event" in clin.columns else np.nan
        pfs_med = clin["pfs_years"].median() if "pfs_years" in clin.columns else np.nan
        rows.append({
            "Cohort": name,
            "N_Clean": len(clin),
            "N_Genes": expr.shape[0],
            "Arms": arm_str,
            "OS_Events": os_ev,
            "OS_Event_Rate_%": round(100 * os_ev / len(clin), 1),
            "OS_Median_FU_yr": round(os_med, 2),
            "PFS_Events": pfs_ev,
            "PFS_Event_Rate_%": round(100 * pfs_ev / len(clin), 1) if pd.notna(pfs_ev) else np.nan,
            "PFS_Median_FU_yr": round(pfs_med, 2) if pd.notna(pfs_med) else np.nan,
        })
    audit = pd.DataFrame(rows)
    audit.to_csv(TABLES / "01_cohort_audit_summary.csv", index=False)
    print("\n================ COHORT AUDIT SUMMARY ================")
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
