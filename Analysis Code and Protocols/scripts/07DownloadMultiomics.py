"""
07DownloadMultiomics.py
Download:
  1. GSE182434 (Stanford DLBCL scRNA-seq, Steen Cancer Cell 2021): cell annotations + raw counts
  2. GSE98588  (DFCI / Chapuy Nat Med 2018 Affymetrix RNA, n=137)
  3. Broad Institute Chapuy et al. (Nat Med 2018) 158-driver matrix (DLBCL_significant_event_matrix.txt)
  4. dlbcl_dfci_2018 (cBioPortal Chapuy Nat Med 2018 WES mutations, SVs, clinical sample/patient tables, n=135)
"""
import hashlib
import time
from pathlib import Path
import requests
import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
CHAPUY_DIR = RAW / "chapuy_cbioportal"
CHAPUY_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(dest: Path, url: str, min_bytes: int = 10_000):
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[SKIP] {dest.name} exists ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"[GET ] {dest.name} <- {url}")
    t0 = time.time()
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        tot = 0
        with open(tmp, "wb") as f:
            for ch in r.iter_content(262144):
                if ch:
                    f.write(ch)
                    tot += len(ch)
        tmp.replace(dest)
    print(f"[ OK ] {dest.name}: {tot / 1e6:.2f} MB in {time.time() - t0:.1f}s")


def download_cbioportal_chapuy():
    base = "https://www.cbioportal.org/api"
    study = "dlbcl_dfci_2018"

    if (CHAPUY_DIR / "clinical_sample_long.csv").exists() and (CHAPUY_DIR / "mutations.csv").exists():
        print("[SKIP] cBioPortal dlbcl_dfci_2018 tables already downloaded.")
        return

    print(f"[API ] Fetching {study} sample clinical data...")
    r = requests.get(f"{base}/studies/{study}/clinical-data?clinicalDataType=SAMPLE&pageSize=100000", timeout=60)
    r.raise_for_status()
    pd.DataFrame(r.json()).to_csv(CHAPUY_DIR / "clinical_sample_long.csv", index=False)

    print(f"[API ] Fetching {study} patient clinical data...")
    r = requests.get(f"{base}/studies/{study}/clinical-data?clinicalDataType=PATIENT&pageSize=100000", timeout=60)
    r.raise_for_status()
    pd.DataFrame(r.json()).to_csv(CHAPUY_DIR / "clinical_patient_long.csv", index=False)

    r = requests.get(f"{base}/studies/{study}/samples?pageSize=10000", timeout=60)
    r.raise_for_status()
    df_ids = pd.DataFrame(r.json())
    df_ids.to_csv(CHAPUY_DIR / "samples.csv", index=False)

    sample_ids = df_ids["sampleId"].tolist()
    print(f"[API ] Fetching {study} mutations ({len(sample_ids)} samples)...")
    r = requests.post(
        f"{base}/molecular-profiles/{study}_mutations/mutations/fetch?projection=DETAILED",
        json={"sampleIds": sample_ids}, timeout=120
    )
    r.raise_for_status()
    rows = []
    for m in r.json():
        gene = m.get("gene", {}) if isinstance(m.get("gene"), dict) else {}
        rows.append({
            "sampleId": m.get("sampleId"),
            "patientId": m.get("patientId"),
            "hugoGeneSymbol": gene.get("hugoGeneSymbol", ""),
            "entrezGeneId": m.get("entrezGeneId"),
            "mutationType": m.get("mutationType"),
            "proteinChange": m.get("proteinChange"),
            "variantType": m.get("variantType"),
            "mutationStatus": m.get("mutationStatus"),
        })
    pd.DataFrame(rows).to_csv(CHAPUY_DIR / "mutations.csv", index=False)


if __name__ == "__main__":
    download_cbioportal_chapuy()
    files = [
        (
            CHAPUY_DIR / "DLBCL_significant_event_matrix.txt",
            "https://raw.githubusercontent.com/broadinstitute/DLBCL_Nat_Med_April_2018/master/consensus_clustering/input_data/DLBCL_significant_event_matrix.txt",
        ),
        (
            RAW / "GSE98588_series_matrix.txt.gz",
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE98nnn/GSE98588/matrix/GSE98588_series_matrix.txt.gz",
        ),
        (
            RAW / "GSE182434_cell_annotation.txt.gz",
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE182nnn/GSE182434/suppl/GSE182434_cell_annotation.txt.gz",
        ),
        (
            RAW / "GSE182434_raw_count_matrix.txt.gz",
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE182nnn/GSE182434/suppl/GSE182434_raw_count_matrix.txt.gz",
        ),
    ]
    manifest = []
    for dest, url in files:
        download_file(dest, url)
        manifest.append({"File": str(dest.relative_to(RAW.parent.parent)), "Size_Bytes": dest.stat().st_size, "SHA256": sha256_file(dest), "Source_URL": url})
    pd.DataFrame(manifest).to_csv(RAW / "SHA256_manifest_multiomics.csv", index=False)
    print("\nALL MULTI-OMIC DOWNLOADS & SHA-256 MANIFEST COMPLETE.")
