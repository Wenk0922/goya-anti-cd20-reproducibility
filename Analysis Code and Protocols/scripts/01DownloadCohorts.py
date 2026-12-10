"""
01DownloadCohorts.py
Download all 4 public DLBCL GEO cohorts, exact platform annotation tables (GPL570 & GPL14951),
NCBI Homo_sapiens.gene_info.gz, and official external signature reference datasets
(Yoshihara 2013 ESTIMATE & Ennishi 2019 PRPS 104-gene DHITsig), and record SHA-256 checksums.
"""
import hashlib
import time
from pathlib import Path
import pandas as pd
import requests

PROJ = Path(__file__).resolve().parent.parent
RAW_DIR = PROJ / "data" / "raw"
EXT_DIR = PROJ / "data" / "external_signatures"
RAW_DIR.mkdir(parents=True, exist_ok=True)
EXT_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILES = [
    # 1. GOYA Phase III RCT (GSE125966, n=553 GEO matched, RNA-Seq, G-CHOP vs R-CHOP)
    (
        "GSE125966_series_matrix.txt.gz",
        ["https://ftp.ncbi.nlm.nih.gov/geo/series/GSE125nnn/GSE125966/matrix/GSE125966_series_matrix.txt.gz"],
    ),
    (
        "GSE125966_GOYA_stranded_log2CPM.csv.gz",
        ["https://ftp.ncbi.nlm.nih.gov/geo/series/GSE125nnn/GSE125966/suppl/GSE125966_GOYA_stranded_log2CPM.csv.gz"],
    ),
    # 2. UK HMRN Real-World DLBCL cohort (GSE181063, Illumina WG-DASL v4)
    (
        "GSE181063_series_matrix.txt.gz",
        ["https://ftp.ncbi.nlm.nih.gov/geo/series/GSE181nnn/GSE181063/matrix/GSE181063_series_matrix.txt.gz"],
    ),
    # 3. LLMPP Multicenter DLBCL cohort (GSE10846, Affymetrix GPL570)
    (
        "GSE10846_series_matrix.txt.gz",
        ["https://ftp.ncbi.nlm.nih.gov/geo/series/GSE10nnn/GSE10846/matrix/GSE10846_series_matrix.txt.gz"],
    ),
    # 4. LYSA Prospective Multicenter DLBCL trials (GSE87371, Affymetrix GPL570)
    (
        "GSE87371_series_matrix.txt.gz",
        ["https://ftp.ncbi.nlm.nih.gov/geo/series/GSE87nnn/GSE87371/matrix/GSE87371_series_matrix.txt.gz"],
    ),
    # 5. Platform annotation tables required by 02ParseAndClean.py
    (
        "GPL570_table.txt",
        ["https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL570&targ=self&form=text&view=data"],
    ),
    (
        "GPL14951_table.txt",
        ["https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL14951&targ=self&form=text&view=data"],
    ),
    # 6. Official NCBI Entrez -> HGNC gene info table (required by 02ParseAndClean.py & 10_chapuy)
    (
        "Homo_sapiens.gene_info.gz",
        ["https://ftp.ncbi.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"],
    ),
]

EXT_FILES = [
    (
        "PRPS_DHITsig.rda",
        ["https://raw.githubusercontent.com/ajiangsfu/PRPS/master/inst/extdata/DHITsig.rda"],
    ),
    (
        "PRPS_DHITsigENSG.rda",
        ["https://raw.githubusercontent.com/ajiangsfu/PRPS/master/inst/extdata/DHITsigENSG.rda"],
    ),
    (
        "tidyestimate_gene_sets.rda",
        ["https://raw.githubusercontent.com/kaiaragaki/tidyestimate/main/data/gene_sets.rda"],
    ),
    (
        "tidyestimate_common_genes.rda",
        ["https://raw.githubusercontent.com/kaiaragaki/tidyestimate/main/data/common_genes.rda"],
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(dest: Path, urls: list[str], min_bytes: int = 500) -> bool:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size / 1e6:.2f} MB)")
        return True
    for url in urls:
        print(f"[GET ] {dest.name} <- {url}")
        t0 = time.time()
        try:
            with requests.get(url, stream=True, timeout=240) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                total = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            total += len(chunk)
                tmp.replace(dest)
            dt = time.time() - t0
            print(f"[ OK ] {dest.name}: {total / 1e6:.2f} MB in {dt:.1f}s")
            return True
        except Exception as e:
            print(f"[WARN] Failed {url}: {e}")
    return False


def extract_external_signature_csvs():
    """Convert downloaded official .rda reference files to reproducible CSVs."""
    import rdata
    est_gs_csv = EXT_DIR / "ESTIMATE_Yoshihara2013_141genes.csv"
    est_cg_csv = EXT_DIR / "ESTIMATE_common_genes.csv"
    dhit_csv = EXT_DIR / "DHITsig_Ennishi2019_104genes.csv"

    if not est_gs_csv.exists():
        est_gs = rdata.read_rda(EXT_DIR / "tidyestimate_gene_sets.rda")["gene_sets"]
        est_gs.to_csv(est_gs_csv, index=False)
    if not est_cg_csv.exists():
        est_cg = rdata.read_rda(EXT_DIR / "tidyestimate_common_genes.rda")["common_genes"]
        est_cg[["entrezgene_id", "hgnc_symbol"]].drop_duplicates().to_csv(est_cg_csv, index=False)
    if not dhit_csv.exists():
        dhit = rdata.read_rda(EXT_DIR / "PRPS_DHITsig.rda")["DHITsig"]
        dhit_ensg = rdata.read_rda(EXT_DIR / "PRPS_DHITsigENSG.rda")["DHITsigENSG"]
        pd.DataFrame({
            "Gene": list(dhit.coords["dim_0"].values),
            "Ensembl_ID": list(dhit_ensg.coords["dim_0"].values),
            "Weight": dhit.values.astype(float),
        }).to_csv(dhit_csv, index=False)


if __name__ == "__main__":
    ok_all = True
    manifest = []
    for fname, urls in RAW_FILES:
        dest = RAW_DIR / fname
        ok = download_file(dest, urls, min_bytes=10_000)
        ok_all = ok_all and ok
        if ok:
            manifest.append({"File": f"data/raw/{fname}", "Size_Bytes": dest.stat().st_size, "SHA256": sha256_file(dest), "Source_URL": urls[0]})
    for fname, urls in EXT_FILES:
        dest = EXT_DIR / fname
        ok = download_file(dest, urls, min_bytes=500)
        ok_all = ok_all and ok
        if ok:
            manifest.append({"File": f"data/external_signatures/{fname}", "Size_Bytes": dest.stat().st_size, "SHA256": sha256_file(dest), "Source_URL": urls[0]})

    extract_external_signature_csvs()
    pd.DataFrame(manifest).to_csv(RAW_DIR / "SHA256_manifest_cohorts.csv", index=False)
    print("\nALL DOWNLOADS OK:" if ok_all else "\nSOME DOWNLOADS FAILED")
