#!/usr/bin/env python3
"""
RunAnalysis.py — Analysis pipeline
==========================================================
Tumor-Intrinsic Immune-Synapse Integrity (CD58) and Host Effector-Readiness vs.
Dark-Zone Proliferation Balance Jointly Govern Differential Efficacy of Type II
(G-CHOP) vs. Type I (R-CHOP) Anti-CD20 Immunochemotherapy in DLBCL.

Usage Examples:
    python RunAnalysis.py --verify-env       # Check Python version & required packages
    python RunAnalysis.py --figures-only     # Build analysis-stage figures and tables
    python RunAnalysis.py --skip-download    # Re-run full analysis + figures from local data/raw/
    python RunAnalysis.py --all              # Run the public-data downloads, analyses and analysis-stage plots
"""
import argparse
import importlib
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"

REQUIRED_PACKAGES = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("statsmodels", "statsmodels"),
    ("lifelines", "lifelines"),
    ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("requests", "requests"),
    ("openpyxl", "openpyxl"),
    ("rdata", "rdata"),
]

DOWNLOAD_STEPS = [
    ("01DownloadCohorts.py", "Download Bulk Clinical Cohorts (GEO: GOYA, HMRN, LLMPP, LYSA)"),
    ("07DownloadMultiomics.py", "Download Multi-Omics & scRNA (GSE182434, Chapuy WES+RNA, TCGA-DLBC)"),
]

ANALYSIS_STEPS = [
    ("02ParseAndClean.py", "Strict Cohort QC, Censoring Audit & Expression Normalization"),
    ("03AntiCD20InteractionScreen.py", "80-Feature Anti-CD20 Interaction Screen & 4-Cohort R-CHOP Meta"),
    ("04DeepSignalProbe.py", "Unbiased Top-4000 Gene Scan & COO-Stratified Mechanistic Probe"),
    ("05IndependenceAndDeepAudit.py", "FCGR2B Independence Audit & Single-Axis Benchmark Check"),
    ("06JointTwoAxisAudit.py", "Locked Untrained Dual-Axis S_dual & Joint 3-Interaction Audit"),
    ("08GOYAStressTestsST1toST6.py", "GOYA Stress-Test Battery (ST1-ST6: Benchmarks, Purity, External Sigs, RMST, Perm, OOF ITR)"),
    ("09SingleCellAndDeconvolutionST7.py", "ST7 Single-Cell Mechanism (GSE182434 Intrinsic, L-R Synapse, t-SNE)"),
    ("09bFastSVRDeconvolutionST7.py", "ST7 CIBERSORT-Style Nu-SVR Deconvolution into GOYA (N=552 QC-Clean)"),
    ("10ChapuyPairedGenomicsST8.py", "ST8 Paired DNA+RNA Anchor (Chapuy N=137 WES+RNA & TCGA-DLBC N=48)"),
    ("11CrossCohortAndTables.py", "Cross-Cohort Translation (LLMPP, HMRN DCA/C-Index, LYSA) & Tables 1A/1B/2"),
]

FIGURE_STEPS = [
    ("14BuildMainFigures.py", "Build six analysis-stage main figures (300 dpi PNG and vector PDF)"),
    ("15BuildSupplementaryPackage.py", "Build Supplementary Figures S1-S6 & Complete 26-Sheet Tables S1-S10 (CSV + Excel)"),
]


def verify_environment() -> bool:
    print("=" * 78)
    print(f"Python Executable : {sys.executable}")
    print(f"Python Version    : {sys.version.split()[0]}")
    print(f"Project Root      : {ROOT}")
    print("=" * 78)
    ok = True
    for mod_name, pip_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK]   {pip_name:<15s} == {ver}")
        except ImportError:
            print(f"  [MISS] {pip_name:<15s} -> install via `pip install {pip_name}`")
            ok = False
    for script_name, _ in DOWNLOAD_STEPS + ANALYSIS_STEPS + FIGURE_STEPS:
        p = SCRIPTS / script_name
        if not p.exists():
            print(f"  [MISS] Script not found: {p}")
            ok = False
    print("=" * 78)
    print("Environment verification:", "PASSED" if ok else "FAILED")
    return ok


def run_step(script_name: str, desc: str) -> None:
    script_path = SCRIPTS / script_name
    print("\n" + "=" * 78)
    print(f"[RUN]  {script_name} — {desc}")
    print("=" * 78)
    t0 = time.time()
    proc = subprocess.run([sys.executable, "-u", str(script_path)], cwd=str(ROOT))
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed ({script_name}, exit={proc.returncode}) after {dt:.1f}s")
    print(f"[DONE] {script_name} completed in {dt:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dual-axis anti-CD20 DLBCL analysis pipeline"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-env", action="store_true", help="Verify Python packages and script paths only.")
    mode.add_argument("--figures-only", action="store_true", help="Regenerate analysis-stage main figures 1-6, supplementary figures S1-S6 and tables S1-S10 from cleaned data and result tables.")
    mode.add_argument("--skip-download", action="store_true", help="Run full analysis & figure pipeline assuming data/raw/ is already downloaded.")
    mode.add_argument("--all", action="store_true", help="Run complete end-to-end pipeline from public GEO/cBioPortal download through the analysis-stage figures.")
    args = parser.parse_args()

    if not verify_environment():
        sys.exit(1)
    if args.verify_env:
        sys.exit(0)

    t_start = time.time()
    steps = []
    if args.all:
        steps = DOWNLOAD_STEPS + ANALYSIS_STEPS + FIGURE_STEPS
    elif args.skip_download:
        steps = ANALYSIS_STEPS + FIGURE_STEPS
    elif args.figures_only:
        steps = FIGURE_STEPS

    for script_name, desc in steps:
        run_step(script_name, desc)

    total = time.time() - t_start
    print("\n" + "#" * 78)
    print(f"PIPELINE COMPLETED SUCCESSFULLY in {total / 60:.2f} min ({total:.1f}s).")
    print(f"  Main Figures        : {ROOT / 'results' / 'figures' / 'main'}")
    print(f"  Supplementary Figs  : {ROOT / 'supplementary' / 'figures'}")
    print(f"  Supplementary Tables: {ROOT / 'supplementary' / 'tables'}")
    print("#" * 78)


if __name__ == "__main__":
    main()
