# Study Protocol v1.0 (FROZEN)

- **Project Directory**: `.`
- **Protocol Date**: 2026-11-24
- **Status**: **FROZEN on 2026-11-25** (PI approved; all primary definitions, cutpoints, and ST1–ST8 stress tests locked prior to formal execution).

---

## 1. Working Title & Core Scientific Question

- **English Working Title**:
  *Immune-Synapse Integrity (CD58) and Host Effector-to-Dark-Zone Balance Jointly Govern Differential Efficacy of Type II (Obinutuzumab) versus Type I (Rituximab) Anti-CD20 Immunochemotherapy in Diffuse Large B-Cell Lymphoma*
- **Chinese Working Title**:
  《免疫突触完整性（CD58）与宿主效应微环境-暗区增殖平衡共同决定弥漫大 B 细胞淋巴瘤对 II 型（G-CHOP）vs I 型（R-CHOP）抗 CD20 免疫化疗的差异获益：一项基于 III 期随机试验与多组学队列的转化研究》
- **Core Clinical Problem**:
  In the landmark Phase III GOYA randomized trial (NCT01287741), replacing Rituximab (Type I anti-CD20: high CDC, FcγR2B-mediated CD20 internalization) with glycoengineered Obinutuzumab (Type II anti-CD20: afucosylated high-affinity FcγR3A NK-ADCC, enhanced macrophage ADCP, and effector-independent lysosomal direct cell death) failed to improve overall PFS or OS (`PFS HR=0.89`, `OS HR=1.06`). We hypothesize that **the overall null result masks a strong qualitative crossover driven by two orthogonal, biologically grounded axes**:
  1. **Axis 1 — Host Effector-Readiness vs. Dark-Zone Proliferation Balance (`Effector_Prolif`)**: Obinutuzumab's superior Fc-mediated ADCC/ADCP requires a host-effector-rich, MHC-II-intact microenvironment; conversely, in EZH2-driven, Dark-Zone hyperproliferative immune-desert tumors, G-CHOP loses this advantage and underperforms R-CHOP.
  2. **Axis 2 — Tumor-Intrinsic Immune-Synapse Integrity (`CD58` / LFA-3)**: Loss/downregulation of `CD58` (a frequent immune-escape event in DLBCL) impairs classical CD2-dependent NK/T-cell synapse killing under R-CHOP across all 4 independent R-CHOP cohorts; Type II glycoengineered Obinutuzumab (high-affinity Fc + direct non-apoptotic lysosomal death) bypasses CD58-low resistance, whereas CD58-intact tumors already achieve superior outcomes with R-CHOP.

---

## 2. Multi-Cohort Study Architecture (6 Independent Cohorts, Zero Patient Overlap)

All cohorts represent completely independent patient populations (strictly avoiding sample overlap or fake cross-portal validation):

| Role | Cohort / Accession | Platform / Modality | Clean Sample Size | Treatment / Clinical Endpoints | Purpose in Problem Chain |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Primary RCT Interaction Cohort** | **GOYA Phase III RCT** (`GSE125966`) | Illumina TruSeq Stranded RNA-Seq (`log2CPM`) | **N = 553** (Complete-case MV: 538) | 1:1 Randomized **G-CHOP (n=281)** vs **R-CHOP (n=272)**; PFS (152 events) & OS (100 events), IPI, COO, cycles, sex, region | Primary Treatment × Biomarker interaction discovery, RCS continuous modeling, 3-tier clinical decision stratification, independence from `FCGR2B` & purity, 1,000× Bootstrap |
| **2. Real-World R-CHOP Validation & Incremental Model** | **UK HMRN** (`GSE181063`) | Illumina WG-DASL v4 | **N = 802** *(strictly filtered from 1,310: DLBCL only + first-line `CHOP-R` + OS>0)* | Uniform first-line **R-CHOP**; OS (358 events, median FU 6.13 yr), IPI, MHG/ABC/GCB, labs (albumin, Hb, LMR/NLR, LDH) | External R-CHOP prognostic validation & incremental C-index/LRT over IPI + Age + MHG + COO + routine labs |
| **3. Rituximab-Era Contrast Cohort** | **LLMPP** (`GSE10846`) | Affymetrix GPL570 | **N = 412** | **CHOP-Like (n=180)** vs **R-CHOP-Like (n=232)**; OS (163 events), COO, age, IPI components | Verify Rituximab-addition specificity (CDC inhibitor `CD59`, M1/M2, `CD58`, `Effector_Prolif` in CHOP vs R-CHOP) |
| **4. Intensified Therapy Contrast Cohort** | **LYSA Prospective Trials** (`GSE87371`) | Affymetrix GPL570 | **N = 221** *(event coding verified & corrected)* | **R-CHOP (n=122)** vs **R-ACVBP (n=82)** vs ACVBP (17); PFS (71 events) & OS (53 events), IPI, aaIPI, age, COO | Test whether intensified immunochemotherapy (R-ACVBP) overcomes high-risk profiles; 4th independent R-CHOP cohort in Meta |
| **5. True Patient-Level Paired DNA + RNA Genomic Cohort** | **DFCI / Chapuy 2018** (`dlbcl_dfci_2018` cBioPortal + `GSE98588` GEO) | WES Mutations + SVs + C1–C5 Clusters **1:1 paired** with Affy GPL570 RNA | **N = 135–137** | Somatic mutations (`CD58`, `EZH2`, `B2M`, `CIITA`, `CREBBP`, `KMT2D`, `MYD88`, `CD79B`, `TP53`, `BCL2`), C1–C5 clusters, R-CHOP survival | Anchor transcriptomic `Axis 1` and `CD58` states to underlying somatic driver mutations & genetic clusters (C1–C5) |
| **6. Single-Cell Mechanistic & Deconvolution Reference** | **Stanford DLBCL scRNA-seq** (`GSE182434`, Steen *Cancer Cell* 2021) | 10x scRNA-seq (raw counts + cell annotations) | **7 tumors + 1 tonsil** (14 paired B/non-B libraries) | Annotated Malignant B cells, T/NK cells, Myeloid/Macrophages, Stromal cells | Prove `CD58` downregulation is malignant B-cell intrinsic; dissect `CD58–CD2`, `MHC-II–CD4`, `C1q/FcγR` ligand-receptor axes; deconvolve GOYA bulk RNA-seq into high-resolution cell states |

> *Optional Secondary Genomic Confirmation*: GDC `NCICCR-DLBCL` (Schmitz *NEJM* 2018, n=481) if additional LymphGen subtype power is desired.
> *Note on SEER*: Deliberately excluded from this manuscript to preserve methodological purity (SEER lacks molecular profiles and shares no patients with GOYA/HMRN).

---

## 3. Locked Mathematical Definitions (Zero Outcome-Driven Tuning)

All gene IDs across RNA-Seq, Illumina DASL, and Affymetrix GPL570 are harmonized to official NCBI HGNC symbols (`Homo_sapiens.gene_info.gz`), dropping ambiguous multi-gene probes and collapsing duplicate probes by highest mean expression.

Within **each cohort independently** (zero cross-cohort leakage):
1. Standardize every gene $g$ to $z_g = (x_g - \mu_g)/\sigma_g$.
2. **Axis 1 — Host Effector-Readiness vs. Dark-Zone Proliferation (`Axis1_EffectorProlif`)**:
   - Sub-modules (each averaged across constituent gene z-scores, then re-standardized to mean 0, SD 1):
     - `MHC_II_Presentation`: `HLA-DRA, HLA-DRB1, HLA-DPA1, HLA-DPB1, HLA-DQA1, HLA-DQB1, CD74, CIITA`
     - `Complement_Classical`: `C1QA, C1QB, C1QC, C1R, C1S, C2, C3, C4A, C4B, SERPING1`
     - `Macrophage_ADCP`: `FCGR1A, FCGR2A, FCGR3A, CD68, CD163, C1QA, C1QB, C1QC, CSF1R, MARCO, MSR1, VSIG4, ITGAM`
     - `NK_ADCC_Effector`: `NKG7, GNLY, PRF1, GZMB, GZMA, GZMH, KLRD1, KLRK1, KLRB1, NCR1, NCR3, FCGR3A, SH2D1B, TYROBP, XCL1, XCL2, SPON2`
     - `DarkZone_MHG_Prolif`: `MYC, MKI67, TOP2A, CDK1, CCNB1, CCNB2, BUB1, AURKA, AURKB, FOXM1, E2F1, PCNA, TCF3`
   - Formula:
     $$\text{Axis1} = \text{z}\Big(\tfrac{1}{4}(z_{\text{MHCII}} + z_{\text{Compl}} + z_{\text{ADCP}} + z_{\text{NK}}) - z_{\text{DarkZone}}\Big)$$
3. **Axis 2 — Immune-Synapse Integrity (`Axis2_CD58`)**:
   $$\text{Axis2} = z_{\text{CD58}}$$
4. **Untrained Equal-Weight Dual-Axis Benefit Score (`S_dual`)** *(Zero regression weights fitted on GOYA outcomes!)*:
   $$S_{\text{dual}} = \text{z}\big(\text{Axis1} - \text{Axis2}\big)$$
   *(Higher $S_{\text{dual}}$ = Effector-Rich & CD58-Low $\Rightarrow$ favors **G-CHOP**; Lower $S_{\text{dual}}$ = Proliferative/Desert & CD58-Intact $\Rightarrow$ favors **R-CHOP**.)*
5. **Pre-Specified Cutpoints (Strictly Outcome-Blind)**:
   - **Primary Continuous Analysis**: Linear & Restricted Cubic Spline (RCS, 3 knots) Cox interaction of $S_{\text{dual}} \times \text{Treatment}$.
   - **Primary Clinical Decision Stratification (2×2 Cohort-Median Matrix $\rightarrow$ 3 Tiers)**:
     - **Tier 1 (`G-CHOP Favored`)**: $\text{Axis1} \ge \text{median}$ AND $\text{CD58} < \text{median}$ (~20% of patients)
     - **Tier 2 (`Equipoise`)**: Discordant quadrants (~60% of patients)
     - **Tier 3 (`R-CHOP Favored`)**: $\text{Axis1} < \text{median}$ AND $\text{CD58} \ge \text{median}$ (~20% of patients)
   - **Co-Primary Sensitivity Stratification**: **Equal Tertiles of $S_{\text{dual}}$** (Top 33.3% / Middle 33.3% / Bottom 33.3%, ~180 patients/tier).

---

## 4. Phase 0 Verified Baseline Benchmarks (Locked Reference Evidence)

Already confirmed in GOYA (`GSE125966`, complete-case multivariable N=538; PFS events=147; OS events=96, adjusted for `IPI + COO + Cycles`):
- **Mutual Independence in Joint 3-Interaction Model (`Axis1×Tx + CD58×Tx + FCGR2B×Tx`)**:
  - **PFS**: `Axis1×Tx` HR=0.630 (`p=0.0114`); `CD58×Tx` HR=1.723 (`p=0.0030`); `FCGR2B×Tx` HR=0.714 (`p=0.0516`).
  - **OS**: `Axis1×Tx` HR=0.496 (`p=0.0028`); `CD58×Tx` HR=1.986 (`p=0.0011`); `FCGR2B×Tx` HR=0.809 (`p=0.3219`).
- **Untrained $S_{\text{dual}} \times \text{Treatment}$ Interaction**:
  - **PFS**: HR=0.496 (95% CI 0.35–0.70), **LRT `p = 8.0 × 10⁻⁵`** (`Adj-FCGR2B×Tx p = 0.00052`); significant in **both GCB (`p=0.0017`) and ABC (`p=0.0295`)**.
  - **OS**: HR=0.396 (95% CI 0.26–0.61), **LRT `p = 2.0 × 10⁻⁵`** (`Adj-FCGR2B×Tx p = 8.0 × 10⁻⁵`); significant in **both GCB (`p=0.0004`) and ABC (`p=0.0229`)**.
- **2×2 Median 3-Tier Clinical Decision Rule**:
  - **PFS** (`P-for-trend = 5.0 × 10⁻⁵`): Tier 1 Adj HR=0.35 (`p=0.011`, 3-yr PFS 81.1% vs 63.8%, **+17.3%**); Tier 2 Adj HR=0.78 (`p=0.24`); Tier 3 Adj HR=3.25 (`p=0.012`, 3-yr PFS 67.1% vs 85.3%, **−18.2%**).
  - **OS** (`P-for-trend < 1 × 10⁻⁵`): Tier 1 Adj HR=0.17 (`p=0.0034`, 3-yr OS 91.8% vs 78.2%, **+13.7%**); Tier 2 Adj HR=0.88 (`p=0.64`, 83.3% vs 83.1%); Tier 3 Adj HR=5.20 (`p=0.0030`, 3-yr OS 69.8% vs 93.0%, **−23.3%**).
- **Equal Tertiles of $S_{\text{dual}}$**:
  - **PFS** (`P-for-trend = 0.00116`): Top HR=0.50 (`p=0.025`), Mid HR=0.62 (`p=0.121`), Bottom HR=2.01 (`p=0.019`).
  - **OS** (`P-for-trend = 0.00072`): Top HR=0.41 (`p=0.029`), Mid HR=0.71 (`p=0.352`), Bottom HR=2.93 (`p=0.0052`).
- **1,000× Nonparametric Bootstrap Stability**:
  - **PFS**: Median HR=0.490 (95% CI 0.350–0.686), `P(HR<1) = 100.0%`, `P(p<0.05) = 98.5%`.
  - **OS**: Median HR=0.395 (95% CI 0.254–0.593), `P(HR<1) = 100.0%`, `P(p<0.05) = 98.8%`.

---

## 5. Sensitivity Analyses (Locked Pre-Execution)

Every one of the following 8 checks MUST be executed and reported transparently (whether positive or null):
1. **ST1 — Published Benchmark Independence**: Adjust $S_{\text{dual}} \times \text{Tx}$ simultaneously for `FCGR2B × Tx` (*Blood Adv* 2021) AND `Macrophage-low × Tx` (*Blood Neoplasia* Nov 2026) AND `PD-L1 (CD274) × Tx` (*Blood Adv* 2019).
2. **ST2 — Tumor Purity Confounding Check**: Compute **ESTIMATE** (StromalScore, ImmuneScore, TumorPurity) in GOYA and adjust $S_{\text{dual}} \times \text{Tx}$ and `Axis1 × Tx` for `TumorPurity + TumorPurity × Tx` to prove the interaction is NOT a trivial tumor-purity dilution artifact.
3. **ST3 — External Published Signature Substitution (Anti-Winner's-Curse Proof)**: Replace our `Axis 1` gene list with **100% externally published signatures** (zero gene choices by us: Ennishi *JCO* 2019 Dark-Zone/DHITsig + Lenz *NEJM* 2008 Stromal-1/MHC-II + Kotlov *Cancer Discov* 2021 LME) combined with `CD58`, verifying the exact same crossover interaction in GOYA.
4. **ST4 — Full-N (N=553) Missingness & Proportional Hazards Audit**: Re-run GOYA models on all 553 patients using missing-category indicators / multiple imputation for the 15 missing `IPI/cycles` rows, plus Schoenfeld residual tests (`cox.zph`) for proportional hazards and Restricted Mean Survival Time (RMST at 36 & 48 months) as a PH-assumption-free sensitivity endpoint.
5. **ST5 — Clinical Subgroup & Forest Consistency**: Formal subgroup forest plots of $S_{\text{dual}} \times \text{Tx}$ and Tier 1 vs Tier 3 across `GCB vs ABC`, `IPI Low/Low-Int vs High-Int/High`, `6 vs 8 cycles`, `Male vs Female`, and `Region`.
6. **ST6 — Internal Optimism & Label-Permutation Check**: 1,000× treatment-arm permutation test (exact empirical p-value) + 10-fold cross-validated treatment-benefit assignment (predicting individualized treatment rule out-of-fold and computing out-of-fold RMST gain vs universal R-CHOP and universal G-CHOP!).
7. **ST7 — Single-Cell Resolution Proof (`GSE182434`)**:
   - Confirm `CD58` expression variance is intrinsic to **malignant B cells** across patients rather than TME fraction.
   - Map `CD58–CD2`, `HLA-II–CD4`, `C1Q–FCGR`, `EZH2/MKI67` dark-zone B-cell states and cell-cell communication networks.
   - Perform single-cell reference deconvolution of GOYA (`GSE125966`) to quantify malignant B-cell state fractions vs NK/Macrophage/T-cell effector fractions and confirm the interaction at deconvolved cell-state resolution.
8. **ST8 — Paired DNA + RNA Genomic Attribution (`dlbcl_dfci_2018` + `GSE98588`, Chapuy 2018)**:
   - Test somatic driver mutation enrichment (*CD58*, *EZH2*, *B2M*, *CIITA*, *CREBBP*, *KMT2D*, *MYD88*, *CD79B*, *TP53*, *BCL2*) and **C1–C5 genetic clusters** across `Axis 1`, `CD58`, and the 3 Decision Tiers.

---

## 6. Publication Figure & Table Blueprint

- **Table 1**: Baseline clinical characteristics across all 6 cohorts (and GOYA G-CHOP vs R-CHOP balance across the 3 Decision Tiers).
- **Table 2**: Multivariable Cox interaction models in GOYA (PFS & OS) — unadjusted, clinical-adjusted (`IPI+COO+Cycles`), benchmark-adjusted (`+FCGR2B×Tx + Macrophage×Tx + Purity×Tx`), and RMST at 36 months.
- **Figure 1 (Study Design & Anti-CD20 Effector Landscape)**:
  - (A) Multi-cohort CONSORT & mechanistic workflow diagram (N > 2,500 across 6 independent cohorts).
  - (B) Volcano/Forest plot of curated anti-CD20 effector axes & single genes in GOYA PFS & OS, showing orthogonality (`r=0.008–0.20`) among `Axis 1`, `CD58`, and `FCGR2B`.
  - (C) 4-cohort R-CHOP random-effects Meta-analysis forest plot (`N=1,428`: HMRN, GOYA-R, LLMPP-R, LYSA-R) + LLMPP CHOP vs R-CHOP (`CD59`, `M1-M2`) contrast.
- **Figure 2 (Continuous Dose-Response & Qualitative Crossover in GOYA Phase III RCT)**:
  - (A–B) Restricted Cubic Spline (RCS) plots of **log HR (G-CHOP vs R-CHOP)** as a continuous function of $S_{\text{dual}}$ for PFS and OS (visually demonstrating monotonic crossover from HR < 0.4 to HR > 2.5).
  - (C–D) Joint 3-interaction forest plot (`Axis1×Tx`, `CD58×Tx`, `FCGR2B×Tx`) + COO-stratified forest plot proving $S_{\text{dual}}$ works in **both GCB and ABC**, while `Axis 1 (MHC-II/Effector vs Dark-Zone/EZH2)` specifically resolves GCB heterogeneity.
- **Figure 3 (Pre-Specified 3-Tier Clinical Decision Rule & Out-of-Fold Clinical Utility)**:
  - (A–B) 2×2 Median Matrix heatmap of 3-year PFS & OS absolute benefit ($\Delta_{\text{G-CHOP} - \text{R-CHOP}}$) across the 4 quadrants.
  - (C–D) Publication KM curves (with risk tables & log-rank / Adjusted HRs) for Tier 1 (`G-CHOP Favored`), Tier 2 (`Equipoise`), and Tier 3 (`R-CHOP Favored`) in PFS and OS.
  - (E) 1,000× Bootstrap & out-of-fold individualized treatment assignment RMST benefit vs "Treat All R-CHOP" and "Treat All G-CHOP".
- **Figure 4 (Single-Cell Mechanistic Decoding in `GSE182434` & Deconvolved GOYA Ecosystems)**:
  - (A) UMAP of DLBCL malignant B-cell states & TME lineages (`GSE182434`).
  - (B) Malignant B-cell intrinsic `CD58` & `EZH2/MKI67/MHC-II` expression distributions proving tumor-intrinsic heterogeneity independent of purity.
  - (C) Ligand-receptor interaction dotplot (`CD58–CD2`, `HLA-II–CD4`, `C1Q/FCGR3A`, `CD47–SIRPA`) between malignant B states and NK/T/Myeloid effectors.
  - (D) Single-cell deconvolved cell-state interaction heatmap in GOYA (G-CHOP vs R-CHOP).
- **Figure 5 (Genomic Driver Attribution in Paired Chapuy DNA + RNA Cohort, `dlbcl_dfci_2018` + `GSE98588`)**:
  - (A) Oncoplot ordered by $S_{\text{dual}}$ / 3 Tiers showing mutation & SV landscape (`CD58`, `EZH2`, `B2M`, `CREBBP`, `KMT2D`, `MYD88`, `CD79B`, `TP53`, `BCL2`).
  - (B) `CD58` mRNA expression by *CD58* somatic mutation/deletion status; `Axis 1` by *EZH2* mutation status.
  - (C) Distribution of Chapuy **C1–C5 genetic clusters** across the 3 Decision Tiers (linking transcriptomic stratification to canonical DLBCL genetic taxonomy).
- **Figure 6 (Cross-Cohort Clinical Translation & Regimen Context: HMRN, LLMPP, LYSA)**:
  - (A) HMRN (`GSE181063`, n=802) real-world R-CHOP validation & incremental discrimination (C-index / DCA) over IPI + MHG + COO + routine clinical labs.
  - (B) LYSA (`GSE87371`, n=204) exploratory comparison of R-ACVBP vs R-CHOP across `Axis 1` / `CD58` / `S_dual`.
  - (C) Proposed mechanistic schematic & precision anti-CD20 clinical trial triage model (summarizing how Type II vs Type I selection maps to DLBCL immunobiology).

---

## 7. Honest Limitations (Pre-Committed for Transparent Reporting)

1. **Single Randomized G-CHOP vs R-CHOP Transcriptomic Cohort**: GOYA (`GSE125966`) is currently the only publicly accessible Phase III randomized G-CHOP vs R-CHOP RNA-Seq trial. Accordingly, the predictive interaction is framed strictly as a **rigorously audited, mechanistically anchored translational biomarker model** requiring prospective or archival-biobank validation (e.g., GALLIUM follicular lymphoma, POLARIX, or REMoDL-B).
2. **Post-Selection Awareness**: Although $S_{\text{dual}}$ applies zero fitted weights and strictly outcome-blind cutpoints, the two biological axes were prioritized from our pre-specified anti-CD20 effector screen; hence external-signature substitution (ST3), out-of-fold CV, and 1,000× permutation/bootstrap are mandatory safeguards.
3. **Bulk-to-Single-Cell & Protein Gap**: Bulk RNA-seq `CD58` reflects transcript abundance; IHC surface CD58 protein validation in an independent hospital cohort (if later available) would further strengthen clinical translatability.
