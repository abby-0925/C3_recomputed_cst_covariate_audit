#!/usr/bin/env python3
"""Run the C3 fixed-nine directional, modality and atlas comparisons with recalculated CST."""
from __future__ import annotations

import argparse
from datetime import datetime
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
PROJECT = Path("/data02/linzhenzong/GB2/Pan-neuro")
STAGES = {
    "directions": "21_compare_fdc_directions_fixed9.py",
    "evidence": "22_fdc_direction_consistency.py",
    "modalities": "19_compare_three_nt_fixed9.py",
    "atlases": "20_compare_atlas_fixed9.py",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("all", *STAGES), default="all")
    p.add_argument("--check-only", action="store_true", help="Check inputs and common sample counts without fitting.")
    p.add_argument("--covariate-report", action="store_true", help="Write pooled reports of completeness and covariate distributions.")
    p.add_argument("--project-dir", type=Path, default=PROJECT, help="Pan-neuro project directory.")
    p.add_argument("--cst-csv", type=Path, help="Clinical CSV containing the recalculated CST percentages.")
    p.add_argument("--cst-id-col", help="ID column override for the recalculated CST CSV.")
    p.add_argument("--clinical-csv1", type=Path)
    p.add_argument("--clinical-csv2", type=Path)
    p.add_argument("--tableone-root", type=Path)
    sas = p.add_mutually_exclusive_group()
    sas.add_argument("--baseline-sas", type=Path)
    sas.add_argument("--no-baseline-sas", action="store_true")
    p.add_argument("--fdc-root", type=Path, help="Directory containing the 4S156, 4S256 and 4S356 FDC inputs.")
    p.add_argument("--sdc-root", type=Path, help="Directory containing the atlas-specific mean SDC matrices.")
    p.add_argument("--lesion-fisher-z", type=Path)
    p.add_argument("--baseline", choices=("original", "both-means"), default="both-means")
    p.add_argument("--atlas-mode", choices=("ABS", "SIGNED"), default="ABS")
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--jobs", type=int, default=4, help="Worker count for the paired patient bootstrap.")
    p.add_argument("--equivalence-ratio", type=float, default=1.10)
    p.add_argument("--out-root", type=Path, help="Parent directory for timestamped results.")
    args = p.parse_args()
    if args.n_bootstrap < 2 or args.jobs < 1:
        p.error("--n-bootstrap must be >= 2 and --jobs must be >= 1.")
    return args


def run_stage(stage, arguments, parent):
    folder = parent / stage
    command = [sys.executable, "-u", str(HERE / STAGES[stage]), "--out-root", str(folder), *arguments]
    print(f"\n=== {stage} ===", flush=True)
    result = subprocess.run(command, check=False)
    manifests = list(folder.glob("*/run_manifest.json"))
    if len(manifests) != 1:
        return dict(returncode=result.returncode or 2, status="manifest_missing_or_ambiguous", path=None)
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    return dict(returncode=result.returncode, status=manifest["status"], path=str(manifests[0].parent))


def collect_covariate_reports(out, stages):
    import pandas as pd
    from c3_covariate_reports import REPORTS

    for name in REPORTS:
        paths = [Path(result["path"]) / name for result in stages.values() if result["path"]]
        tables = [pd.read_csv(path, dtype={"level": "string"}) for path in paths if path.is_file()]
        if tables:
            pd.concat(tables, ignore_index=True).to_csv(out / name, index=False, encoding="utf-8-sig")


def execute(args):
    project = args.project_dir.expanduser().resolve(strict=True)
    clinical = project / "FDC_NT_without_3death"
    fdc = (args.fdc_root or project / "C3/FDC_NT_ABS_POS_NEG").expanduser().resolve()
    sdc = (args.sdc_root or project / "C3/C3_SDC_NT").expanduser().resolve()
    mean_156 = sdc / "4S156/SDC_mean_matrix_4S156.csv"
    out = args.out_root or project / "C3_CV/supplement_TH/results_recomputed_cst_comparisons"
    out = out.expanduser().resolve() / f"{'check' if args.check_only else 'fit'}_{datetime.now():%Y%m%d_%H%M%S_%f}"

    cst_reader = import_module("30_run_c3_cv_recomputed_cst")
    updated = project / "C3" / cst_reader.CST_FILENAMES[1]
    cst, cst_id = cst_reader.cst_input(project, args.cst_csv or (updated if updated.is_file() else None),
                                       args.cst_id_col)
    common = ["--cst-load-csv", str(cst), "--cst-id-col", cst_id, "--baseline", args.baseline,
              "--clinical-csv1", str(args.clinical_csv1 or clinical / "merged_clinical_lesion.csv"),
              "--clinical-csv2", str(args.clinical_csv2 or clinical / "phenotype.csv"),
              "--tableone-root", str(args.tableone_root or project / "tableone_outputs"), "--sas-id-col", "code_n"]
    if args.no_baseline_sas:
        common.append("--no-baseline-sas")
    else:
        common.extend(["--baseline-sas", str(args.baseline_sas or project / "C3_CV/c3_bl_v1y_210714.sas7bdat")])
    if args.check_only:
        common.append("--check-only")
    if args.covariate_report:
        common.append("--covariate-report")
    direction_inputs = ["--fdc-dir", str(fdc / "4S156"), "--sdc-mean-csv", str(mean_156)]
    extra_args = {
        "directions": direction_inputs,
        "evidence": [*direction_inputs, "--n-bootstrap", str(args.n_bootstrap), "--jobs", str(args.jobs),
                     "--equivalence-ratio", str(args.equivalence_ratio)],
        "modalities": ["--sdc-nt-csv", str(sdc / "4S156/SDC_NT_FisherZ_4S156.csv"),
                       "--sdc-mean-csv", str(mean_156)],
        "atlases": ["--fdc-root", str(fdc), "--sdc-root", str(sdc), "--mode", args.atlas_mode],
    }
    if args.lesion_fisher_z:
        extra_args["modalities"].extend(["--lesion-fisher-z", str(args.lesion_fisher_z.expanduser().resolve())])

    out.mkdir(parents=True, exist_ok=False)
    print(f"Results root: {out}", flush=True)
    stages = {}
    manifest = dict(cst_csv=str(cst), cst_id_col=cst_id, cst_sha256=sha256(cst.read_bytes()).hexdigest(),
                    baseline=args.baseline, check_only=args.check_only, covariate_report=args.covariate_report,
                    stages=stages)
    requested = tuple(STAGES) if args.stage == "all" else (args.stage,)
    for stage in requested:
        arguments = [*common, *extra_args[stage]]
        direction = stages.get("directions")
        if stage == "evidence" and not args.check_only and direction and direction["status"] == "complete":
            arguments.extend(["--reference-run", direction["path"]])
        stages[stage] = run_stage(stage, arguments, out)
        (out / "comparison_runs.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.covariate_report:
        collect_covariate_reports(out, stages)
    for stage, result in stages.items():
        print(f"{stage}: {result['status']} | {result['path'] or out / stage}")
    return 2 if any(r["returncode"] for r in stages.values()) else 0


def main():
    args = parse_args()
    try:
        return execute(args)
    except (OSError, ImportError, ValueError, KeyError) as exc:
        print(f"C3 comparisons with recalculated CST: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
