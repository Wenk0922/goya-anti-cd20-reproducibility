# GOYA anti-CD20 biomarker analysis code and derived data

This repository accompanies the exploratory secondary analysis of pretreatment tumor profiles from GOYA (NCT01287741) in diffuse large B-cell lymphoma. Wenke Li, Mo Cheng, Chunli Yang, and Liqun Zou authored the study.

## Repository contents

- [Analysis Data](Analysis%20Data/) contains machine-readable source values and estimates for the main and supplementary analyses. The [GOYA Patient Audit Manifest](Analysis%20Data/GOYA%20Patient%20Audit%20Manifest.csv) covers 553 public GEO samples, of which 552 passed the primary quality-control criteria. It contains GEO sample accessions, treatment arms, follow-up outcomes, and computed quality-control and molecular scores.
- [Analysis Code and Protocols](Analysis%20Code%20and%20Protocols/) contains the Python workflow, dependency specifications, input checksums, study protocol, and amendments. The protocol describes analytical decisions made after initial screening.

## Source data

GOYA expression and clinical annotation are available through [NCBI GEO GSE125966](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE125966). Other GEO cohorts are [GSE181063](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE181063), [GSE10846](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE10846), [GSE87371](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE87371), [GSE182434](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE182434), and [GSE98588](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE98588). The workflow retrieves source data separately. The [cohort](Analysis%20Code%20and%20Protocols/Cohort%20Input%20SHA256.csv) and [multiomics](Analysis%20Code%20and%20Protocols/Multiomics%20Input%20SHA256.csv) input records give source locations and checksums.

## Running the workflow

From the root of a local copy, install the listed dependencies and check the environment.

```sh
python -m pip install -r "Analysis Code and Protocols/requirements.txt"
python "Analysis Code and Protocols/RunAnalysis.py" --verify-env
```

Run the analysis with downloads from the upstream sources.

```sh
python "Analysis Code and Protocols/RunAnalysis.py" --all
```

The workflow regenerates analysis-stage outputs. The deposited CSV files provide the values used for manuscript reporting. The supplied [MIT license](Analysis%20Code%20and%20Protocols/LICENSE) covers the authors' software. Consult the original providers for the terms of upstream data and resources.
