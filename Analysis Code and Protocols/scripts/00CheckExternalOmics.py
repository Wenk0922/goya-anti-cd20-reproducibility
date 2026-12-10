import requests

print("=== 1. GSE182434 (DLBCL scRNA-seq, Steen et al. Cancer Cell 2021) ===")
txt = requests.get("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE182434&targ=self&form=text&view=full", timeout=20).text
for line in txt.splitlines():
    if line.startswith(("!Series_title", "!Series_overall_design", "!Series_supplementary_file", "!Series_pubmed_id")):
        print(" ", line[:260])

print("\n=== 2. cBioPortal Public DLBCL / Lymphoma Studies ===")
studies = requests.get("https://www.cbioportal.org/api/studies", timeout=20).json()
for s in studies:
    blob = (s.get("name", "") + " " + s.get("studyId", "")).lower()
    if any(k in blob for k in ["dlbc", "diffuse large", "lymphoma"]):
        sid = s["studyId"]
        n = s.get("allSampleCount")
        name = s.get("name")
        print(f"  {sid:36s} | N={str(n):>5s} | {name}")
