# Protocol Amendment v1.1 & Transparent Audit Log

- **Original Protocol Record**: [`Study Protocol v1.0.md`](Study Protocol v1.0.md) (historical protocol; the distributed copy omits the local workstation path and uses a descriptive heading for section 5)
- **Amendment Date**: 2026-11-25
- **Purpose**: Document the exact discovery-to-lock chronology, code/statistical audit corrections, and REMARK/PATH reporting scope alignment prior to manuscript submission.

---

## 1. Transparent Chronology (Discovery → Formula Lock → Sensitivity Audit)

To eliminate any ambiguity regarding pre-specification versus post-discovery locking:

| Phase | Scripts | Activity & Exact Scope | Outcomes Viewed? |
| :--- | :--- | :--- | :--- |
| **Phase 0: Cohort QC & Positive Controls** | `01`, `02`, `03` | Downloaded 4 GEO cohorts (`GSE125966`, `GSE181063`, `GSE10846`, `GSE87371`), harmonized HGNC symbols, audited IPI/COO positive controls & `GSE87371` GEO dictionary (`CENS_PFS/OS: 0=event, 1=censored`), screened 80 unique curated anti-CD20 candidate axes/genes in GOYA PFS & OS (BH FDR reported across all 80 unique items; min q = 0.164 PFS, 0.155 OS). | **Yes** (exploratory discovery screen in GOYA). |
| **Phase 1: Formula Construction & Locking** | `05`, `06`, `Study Protocol v1.0.md` | Combined two biologically distinct, mutually independent axes from the GOYA screen (`Axis 1`: 4 effector modules minus Dark-Zone proliferation; `Axis 2`: `CD58`) using **zero outcome-fitted regression weights** (strict equal-weight 1:1 sum `S_dual = z(Axis1 - Axis2)`) and cohort-median cutpoints. | **Yes** (formula locked *after* Phase 0 discovery to prevent weight overfitting and standardize all subsequent sensitivity/external analyses — **NOT** outcome-blind pre-registration). |
| **Phase 2: Code & Statistical Audit (v1.1)** | `04`, `08`, `09`, `09b`, `10`, `11`, `14`, `15` | Comprehensive independent-audit corrections listed in Section 2 below; PFS formally designated primary exploratory endpoint and OS designated key supportive endpoint. | Audited & locked for external validation. |

---

## 2. Explicit Protocol Deviations & Audit Corrections (v1.0 → v1.1)

1. **GOYA Outcome-Blind Expression QC (`GSM3586962` Outlier)**:
   - Sample `GSM3586962` exhibited a degenerate flat expression distribution (75.7% of genes stuck at minimum floor, `IQR = 0.000`, `CD58 z = -7.56`, `S_dual = +6.88 SD`, Tier 1 R-CHOP event on day 266).
   - **Amendment**: Adopted outcome-blind expression QC (`IQR >= 1.0`, `corr_to_median >= 0.60`, `pct_at_min <= 70%`) yielding **Primary QC-Clean `N = 552`** (re-standardized from raw genes after exclusion), alongside full sensitivity reporting on `N = 553` (all GEO), `N = 548` (strict `pct_at_min <= 50%`), and `N = 537 / 538` (true complete COO cases, fixing earlier folding of 15 COO-missing cases into non-ABC).
2. **Removal of LLMPP (`GSE10846`) as "Inverse Mirror Validation"**:
   - Audit revealed severe historical era/batch separation between CHOP and R-CHOP in `GSE10846` (`AUC = 0.810` for `-S_dual` separating arms; Tier 1 = 15 R-CHOP vs 84 CHOP; Tier 3 = 87 vs 12; formal 2-df LRT `P = 0.603`, continuous interaction `P = 0.474`).
   - **Amendment**: Removed LLMPP interaction claim from main figures and conclusions; retained LLMPP R-CHOP arm (`n = 232`) solely within the external single-arm *CD58* OS meta-analysis and documented the confounding audit transparently in Supplementary Table S10.
3. **Exact Official ESTIMATE ssGSEA & Ennishi 104-Gene DHITsig**:
   - Replaced custom z-mean purity proxy and 26/33-gene proxy signatures with exact **Yoshihara et al. (2013) ESTIMATE ssGSEA** (141 stromal + 141 immune genes on 10,391 common genes; `tidyestimate::estimate_score` algorithm) and exact **Ennishi et al. (2019) 104-gene DHITsig** weighted linear predictor (`ajiangsfu/PRPS` official weights; 100/104 genes matched in GOYA), while accurately labeling the custom alternative-module test separately.
4. **Fixed 3-Tier Rule Policy Utility (`3,000×` Joint Stratified Bootstrap)**:
   - Corrected mismatch between the manuscript's fixed 3-tier rule and the 10-fold OOF fitted binary model. Primary policy utility now evaluates the **exact fixed 3-tier rule** (`Tier 1 -> G-CHOP`, `Tier 2/3 -> R-CHOP`) directly against **Treat-All R-CHOP** and **Treat-All G-CHOP** with 3,000× joint stratified bootstrap 95% CIs (retaining OOF binary model separately in supplementary analyses).
5. **Exact 4,000-Gene CoxPH Scan (`04DeepSignalProbe.py`)**:
   - Fixed the `lifelines` martingale residual index-sorting bug and upgraded to exact multivariable CoxPH interaction fitting across **all 4,000 variable genes** with true 4,000-gene BH FDR.
6. **Non-Circular Single-Cell Donor Analysis (`09SingleCellAndDeconvolutionST7.py`)**:
   - Eliminated circular `CD58 == 0` ligand-receptor zero-scoring and direct `FCGR3A/2A -> MS4A1` L-R arrows; replaced with donor-level pseudobulk (`n = 4` DLBCL donors + 1 single-donor Tonsil reference), library-depth metrics, leave-one-donor-out calibration, 12-state BH FDR, and explicit distinction between direct synapse pairs and antibody-bridged target-effector transcript co-expression.
7. **Paired Genomics, Meta-Analysis & Reporting Rigor**:
   - Reported explicit Chapuy denominators (`n = 137 / 55 / 54 / 131`) and 144/147-event BH FDR; corrected TCGA-DLBC means vs medians, non-silent mutation filter, `CNA = +1` sample handling, and ordinal CNA dose-response test; added **Leave-GOYA-Out external 3-cohort *CD58* OS meta-analysis (`n = 960`)** plus HKSJ small-K sensitivity; replaced raw median observation time with Schemper-Smith reverse-KM follow-up across all cohorts; reframed conclusions from clinical prescribing rules to **exploratory treatment-effect modification & prospective trial enrichment hypothesis** aligned with REMARK and PATH recommendations.


---

## 3. Round-2 Independent Audit Addendum (v1.2 — 2026-11-26)

1. **Prior Art Citation & Incremental Novelty Beyond *CD58***:
   - Explicitly cited Roche/Genentech International Patent Application `WO2019030260A1` (2019, Example 3.1 & Fig. 9), which previously reported exploratory *CD58* benefit signals for obinutuzumab in GOYA.
   - Added formal nested unpenalized likelihood ratio tests (LRT) in `ST4_GOYA_interaction_diagnostics.csv` proving that adding `Axis 1 × Treatment` on top of `CD58 × Treatment` yields highly significant incremental treatment-effect modification (**1-df LRT: PFS χ² = 11.03, *P* = 0.00090; OS χ² = 11.53, *P* = 0.00068**; 2-df LRT adding Axis 1 main + interaction: PFS *P* = 0.0038, OS *P* = 0.00049).
   - Added baseline-hazard-stratified Cox model `M1b2_Stratified_Reg_IPI_Cyc (QC552)` jointly stratified by GOYA randomization strata (`region × ipi_group × cycles`), strengthening the primary interaction (**PFS HR_int = 0.484 [0.339–0.691], *P* = 6.61×10⁻⁵; OS HR_int = 0.392 [0.252–0.609], *P* = 3.19×10⁻⁵**).
2. **Separation of Continuous Modification from Discrete Policy RMST & Exposure Trade-Off**:
   - Upgraded `eval_fixed_rule_bootstrap()` to an 8-cell (`4 quadrants × 2 arms`) 3,000× joint stratified bootstrap directly comparing the fixed dual-axis rule (`20.1%` treated with G-CHOP) against Treat-All R-CHOP (`0%` G), Treat-All G-CHOP (`100%` G), and a simpler `CD58`-Low-to-G rule (`50.0%` G).
   - Fixed dual-axis vs. `CD58`-Low-to-G 36-month ΔRMST was `−0.34m (−1.55 to +0.89)` for PFS and `−0.17m (−1.27 to +0.91)` for OS (36m OS `86.60% vs. 86.64%`), demonstrating similar overall RMST while reducing G-CHOP exposure by 60% (`20.1% vs. 50.0%`).
   - Rebuilt **Main Figure 3I** as a clean fixed-rule 36-month ΔRMST policy comparison plot and relocated the exploratory 10-fold OOF binary KM curves to **Supplementary Figure S6**.
3. **Hard Denominator & Subgroup Corrections**:
   - **Table S4a**: Corrected GOYA Final ITT values directly against Sehn et al. (*J Hematol Oncol* 2020;13:71, PMC7276080): `PFS_Events = 457` (224 G / 233 R), `OS_Events = 294`, `Western Europe = 30.1%` (426/1,414), `Eastern Europe = 13.9%` (196/1,414), `Asia = 36.4%` (514/1,414), `North America = 15.3%` (216/1,414), `Other = 4.4%` (62/1,414); explicitly disclosed the Asia under-representation (`16.1% vs. 36.4%`) and Eastern/Western Europe over-representation in the GEO RNA-Seq subset.
   - **Figure 2F & Table S6a**: Added previously omitted **Eastern Europe (`n = 122`, PFS HR_int = 0.484, OS HR_int = 0.386)**; dynamically counted only true clinical/geographic subgroups (`13/13 HR < 1`, excluding Overall).
   - **Figure 5C**: Replaced hardcoded TCGA group counts with dynamic counts matching the actual plot definitions (`Deep Del −2: n = 6`, `Shallow Del/Mut: n = 8`, `No Del/Mut: 33 Dip + 1 Gain = 34`; overall `14 vs. 34` two-sided MW *P* = 0.00089 unchanged).
4. **Terminology & Overlap Precision**:
   - Renamed the Ennishi benchmark to `"within-cohort standardized continuous weighted score using published Ennishi 2019 104-gene weights"` (noting the original classifier targeted GCB-DLBCL with class probabilities).
   - Removed `"Zero-Overlap"` from Figure 1A and `"Separate"` from Figure 5F after verifying **53 shared patients** between the Chapuy `n = 137` paired dataset and the `n = 131` cBioPortal C1–C5 dataset.
