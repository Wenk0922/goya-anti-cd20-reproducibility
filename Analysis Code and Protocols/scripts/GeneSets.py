"""
GeneSets.py
Mechanistically anchored anti-CD20 pharmacology effector axes,
DLBCL tumor-intrinsic programs, and canonical TME/benchmark signatures.
All gene symbols are official HGNC symbols.
"""

GENE_SETS = {
    # --- 1. CD20 Target & B-Cell Receptor / Internalization ---
    "CD20_B_Target": [
        "MS4A1", "CD19", "CD79A", "CD79B", "CD22", "CD37", "PAX5", "CD20"
    ],
    "CD20_Single": ["MS4A1"],
    "FCGR2B_Single": ["FCGR2B"],

    # --- 2. CDC (Complement-Dependent Cytotoxicity: Type I Rituximab core) ---
    "CDC_Resistance_mCRP": [
        "CD55", "CD59", "CD46", "CFH", "CFI", "CLU"
    ],
    "Complement_Classical": [
        "C1QA", "C1QB", "C1QC", "C1R", "C1S", "C2", "C3", "C4A", "C4B", "SERPING1"
    ],

    # --- 3. NK-Cell ADCC Axis (Type II Obinutuzumab/GA101 afucosylated Fc strength) ---
    "NK_ADCC_Effector": [
        "NKG7", "GNLY", "PRF1", "GZMB", "GZMA", "GZMH",
        "KLRD1", "KLRK1", "KLRB1", "NCR1", "NCR3",
        "FCGR3A", "SH2D1B", "TYROBP", "XCL1", "XCL2", "SPON2"
    ],
    "NK_Inhibitory_Axis": [
        "KLRC1", "KIR2DL1", "KIR2DL3", "KIR3DL1",
        "HAVCR2", "TIGIT", "PVR", "NECTIN2", "HLA-E"
    ],

    # --- 4. Macrophage ADCP & Phagocytic Checkpoints ---
    "Macrophage_ADCP": [
        "FCGR1A", "FCGR2A", "FCGR3A", "CD68", "CD163",
        "C1QA", "C1QB", "C1QC", "CSF1R", "MARCO", "MSR1", "VSIG4", "ITGAM"
    ],
    "Macrophage_M1_Pro": [
        "CD80", "CD86", "CXCL9", "CXCL10", "IL1B", "TNF",
        "NOS2", "IDO1", "GBP1", "GBP5", "SOCS1", "STAT1"
    ],
    "Macrophage_M2_Suppr": [
        "CD163", "MRC1", "MSR1", "MARCO", "VSIG4", "STAB1",
        "CD209", "TGFB1", "IL10", "CCL18", "MAF", "APOE", "TREM2"
    ],
    "Phagocytic_Checkpoints": [
        "CD47", "SIRPA", "CD24", "SIGLEC10", "LILRB1", "LILRB2", "CD274", "PDCD1LG2"
    ],

    # --- 5. Type II Direct Non-Apoptotic Cell Death (Lysosomal LMP & Actin) ---
    "Lysosomal_LMP_Program": [
        "CTSB", "CTSD", "CTSL", "CTSS", "LAMP1", "LAMP2", "TFEB",
        "ATP6V0D1", "ATP6V1A", "ATP6V1B2", "LAPTM5", "NPC1", "LGMN"
    ],
    "Actin_Homotypic_Adhesion": [
        "ICAM1", "ITGB2", "ITGAL", "RAC1", "RAC2", "RHOA",
        "VAV1", "ARPC2", "LCP1", "CORO1A", "WAS"
    ],
    "Anti_Apoptosis_BCL2": [
        "BCL2", "BCL2L1", "MCL1", "BIRC5", "XIAP", "CFLAR", "BCL2A1"
    ],

    # --- 6. Tumor-Intrinsic DLBCL Biology Programs ---
    "NFkB_BCR_Activation": [
        "NFKB1", "NFKB2", "REL", "RELB", "NFKBIA", "NFKBIE", "TNFAIP3",
        "BCL2A1", "IRF4", "PIM1", "PIM2", "CCND2", "CARD11", "MYD88", "BTK"
    ],
    "DarkZone_MHG_Prolif": [
        "MYC", "MKI67", "TOP2A", "CDK1", "CCNB1", "CCNB2",
        "BUB1", "AURKA", "AURKB", "FOXM1", "E2F1", "PCNA", "TCF3"
    ],
    "GCB_LightZone_Diff": [
        "BCL6", "MME", "LMO2", "MYBL1", "SERPINA9", "GCSAM",
        "AICDA", "S1PR2", "LRMP", "NEK6", "STAG3"
    ],
    "Plasmablastic_UPR_ER": [
        "XBP1", "PRDM1", "IRF4", "SDC1", "MZB1", "DERL3",
        "SSR4", "HSPA5", "HSP90B1", "PDIA4", "SEC61A1", "FKBP11"
    ],

    # --- 7. Immune Microenvironment & Antigen Presentation ---
    "MHC_I_Presentation": [
        "HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "TAPBP", "NLRC5"
    ],
    "MHC_II_Presentation": [
        "HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1",
        "HLA-DQA1", "HLA-DQB1", "CD74", "CIITA"
    ],
    "T_Cell_Effector": [
        "CD3D", "CD3E", "CD3G", "CD8A", "CD8B", "IFNG",
        "CXCL9", "CXCL10", "CXCL11", "STAT1", "TBX21", "GZMK"
    ],
    "T_Cell_Exhaustion": [
        "PDCD1", "CTLA4", "LAG3", "TIGIT", "HAVCR2",
        "TOX", "ENTPD1", "CXCL13", "BATF"
    ],
    "Treg_Suppressive": [
        "FOXP3", "IL2RA", "CTLA4", "TIGIT", "IKZF2", "CCR8", "TNFRSF18", "TNFRSF4"
    ],
    "IFN_Gamma_Response": [
        "IFNG", "STAT1", "IRF1", "CXCL9", "CXCL10", "CXCL11",
        "IDO1", "GBP1", "GBP4", "GBP5", "PSMB8", "PSMB9", "PSMB10"
    ],
    "Type_I_IFN_Antiviral": [
        "ISG15", "MX1", "MX2", "OAS1", "OAS2", "IFIT1", "IFIT2", "IFIT3",
        "IFI44", "IFI44L", "RSAD2", "STAT2", "IRF7", "USP18"
    ],

    # --- 8. Stroma & Lymph Node Architecture (Lenz NEJM 2008 / Kotlov LME) ---
    "Stromal_1_ECM": [
        "FN1", "SPARC", "COL1A1", "COL1A2", "COL3A1", "COL6A1", "COL6A2",
        "COL6A3", "MMP2", "MMP9", "CTSK", "POSTN", "LUM", "DCN", "THBS2", "FAP"
    ],
    "Stromal_2_Angiogenesis": [
        "PECAM1", "VWF", "CDH5", "KDR", "FLT1", "TEK",
        "ANGPT2", "CLDN5", "ESAM", "MCAM", "RGS5", "ENG"
    ],
    "FRC_Lymphoid_Stroma": [
        "CCL19", "CCL21", "PDPN", "CXCL12", "IL7", "TNFSF13B", "LTBR", "VCAM1"
    ],

    # --- 9. Metabolic Subtypes (Monti/Caro OxPhos vs Glycolysis) ---
    "OxPhos_Metabolism": [
        "NDUFA4", "NDUFB8", "SDHB", "UQCRC1", "UQCRC2", "COX5A", "COX6C",
        "ATP5F1A", "ATP5F1B", "ATP5MC1", "VDAC1", "CS", "IDH2", "MDH2", "CPT1A"
    ],
    "Glycolysis_Hypoxia": [
        "SLC2A1", "HK2", "PFKP", "ALDOA", "GAPDH", "PGK1",
        "ENO1", "PKM", "LDHA", "VEGFA", "CA9", "HILPDA", "BNIP3", "ADM"
    ],
}

# Mechanistically derived composite balance indices (computed on standardized z-scores)
COMPOSITE_INDICES = {
    "IDX_CD20_minus_FCGR2B": ("CD20_Single", "FCGR2B_Single"),
    "IDX_NK_ADCC_minus_CDC_Resist": ("NK_ADCC_Effector", "CDC_Resistance_mCRP"),
    "IDX_Lysosomal_minus_BCL2": ("Lysosomal_LMP_Program", "Anti_Apoptosis_BCL2"),
    "IDX_Macrophage_ADCP_minus_DonEatMe": ("Macrophage_ADCP", "Phagocytic_Checkpoints"),
    "IDX_M1_minus_M2": ("Macrophage_M1_Pro", "Macrophage_M2_Suppr"),
    "IDX_Teff_minus_Exhaustion": ("T_Cell_Effector", "T_Cell_Exhaustion"),
    "IDX_Stromal1_minus_Stromal2": ("Stromal_1_ECM", "Stromal_2_Angiogenesis"),
    "IDX_NK_minus_Prolif": ("NK_ADCC_Effector", "DarkZone_MHG_Prolif"),
    "IDX_MHCII_minus_Prolif": ("MHC_II_Presentation", "DarkZone_MHG_Prolif"),
    "IDX_Complement_minus_mCRP": ("Complement_Classical", "CDC_Resistance_mCRP"),
}
