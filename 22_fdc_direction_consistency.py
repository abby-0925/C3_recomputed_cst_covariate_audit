#!/usr/bin/env python3
"""Bootstrap ABS–POS mRS effect equivalence and assess PC1 agreement in C3 4S156."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from functools import partial
from importlib import import_module
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
directions = import_module("21_compare_fdc_directions_fixed9")
core, shared, c3 = directions.core, directions.shared, directions.c3

import numpy as np
import pandas as pd

from c3_covariate_reports import shared_covariate_report
from fdc_direction_bootstrap import run_bootstrap
from fdc_direction_evidence_plot import plot_evidence


MODES = directions.MODES
TAGS = core.TAGS
FEATURES = directions.FEATURES


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    directions.add_direction_input_args(parser)
    shared.add_baseline_args(parser)
    parser.add_argument("--out-root", type=Path,
                        default=Path(__file__).resolve().parent / "results_fdc_direction_consistency")
    parser.add_argument("--reference-run", type=Path, metavar="DIR",
                        help="Check the cohort and point estimates against an existing run from script 21.")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--jobs", type=int, default=4, help="Parallel bootstrap worker processes.")
    parser.add_argument("--seed", type=int, default=5319)
    parser.add_argument("--equivalence-ratio", type=float, default=1.10,
                        help="Upper ABS/POS OR-ratio equivalence bound. Lower bound is its reciprocal.")
    parser.add_argument("--check-only", action="store_true", help="Check inputs and regression samples only.")
    parser.add_argument("--covariate-report", action="store_true", help="Write cohort and per-covariate statistics.")
    args = c3.set_c3_visit_paths(parser.parse_args())
    if args.n_bootstrap < 2 or args.jobs < 1 or args.seed < 0:
        parser.error("Use at least two draws, one or more workers, and a nonnegative seed.")
    if not np.isfinite(args.equivalence_ratio) or args.equivalence_ratio <= 1:
        parser.error("--equivalence-ratio must be finite and greater than 1.")
    return args


def prepared_visits(pca_ids, models, covariates, model):
    visits = {}
    mean_terms = set(covariates) & {"mean_fdc", "mean_sdc"}
    for tag in TAGS:
        frame = models[tag]
        outcome = f"{tag}_mrs"
        if len(frame) < 20 or frame[outcome].nunique() < 2:
            raise ValueError(f"{tag}: insufficient shared cases or mRS levels.")
        y, design, _ = model.build_design(frame, outcome, covariates)
        positions = pca_ids.get_indexer(y.index)
        if not y.index.equals(frame.index) or (positions < 0).any() or not mean_terms <= set(design):
            raise ValueError(f"{tag}: the C3 baseline is incompatible with the shared PCA and regression sample.")
        visits[tag] = (positions, design.to_numpy(dtype=float), y.to_numpy(dtype=int))
    return visits


def reference_models(reference_run, counts, pca_size):
    folder = reference_run.expanduser().resolve()
    data = pd.read_csv(folder / "pc1_mrs_ordinal.csv").set_index(["timepoint", "modality"], verify_integrity=True)
    keys = pd.MultiIndex.from_product([TAGS, MODES], names=data.index.names)
    reference = data.loc[keys]
    same_counts = reference.n_model.eq(counts.set_index("timepoint").n_model.reindex(reference.index, level=0)).all()
    pca = pd.read_csv(folder / "pca_summary.csv").set_index("mode", verify_integrity=True)
    if not (reference.status.eq("ok").all() and same_counts and pca.loc[list(MODES), "n_pca"].eq(pca_size).all()):
        raise ValueError("The reference run has unsuccessful models or different PCA/regression sample counts.")
    return reference


def check_point(point, reference):
    for tag in TAGS:
        for mode in ("ABS", "POS"):
            estimate = point[f"beta_{mode}_{tag}"]
            original = reference.at[(tag, mode), "beta_per_input_unit"]
            if not np.isclose(estimate, original, rtol=0, atol=2e-4):
                raise ValueError(f"{tag}/{mode}: bootstrap point fit ({estimate:.6f}) does not reproduce the "
                                 f"reference log OR ({original:.6f}). Verify the original input paths.")


def bootstrap_interval(values, alpha):
    """Bound the percentile endpoints conservatively when bootstrap draws failed."""
    values = np.asarray(values, dtype=float)
    ordered = np.sort(values[np.isfinite(values)])
    total = len(values)
    valid = len(ordered)
    missing = total - valid
    ranks = (total - 1) * np.array([alpha / 2, 1 - alpha / 2]) - [missing, 0]
    if valid < 2 or ranks[0] < 0 or ranks[1] > valid - 1:
        return np.nan, np.nan, valid
    low, high = np.interp(ranks, np.arange(valid), ordered)
    return float(low), float(high), valid


def summarize(point, draws, visits, pca_size, ratio):
    equivalence, similarity = [], []
    for tag in TAGS:
        fields = [f"beta_{mode}_{tag}" for mode in ("ABS", "POS")]
        estimate = point[fields[0]] - point[fields[1]]
        fitted = draws.reindex(columns=fields)
        low, high, valid = bootstrap_interval(fitted.iloc[:, 0] - fitted.iloc[:, 1], alpha=.10)
        evaluated = np.isfinite([low, high]).all()
        equivalent = bool(evaluated and low > -np.log(ratio) and high < np.log(ratio))
        equivalence.append(dict(timepoint=tag, n_model=len(visits[tag][0]), log_or_difference=estimate,
                                log_ci90_low=low, log_ci90_high=high, or_ratio=np.exp(estimate),
                                ci90_low=np.exp(low), ci90_high=np.exp(high), margin_low=1/ratio,
                                margin_high=ratio, n_bootstrap=len(draws), n_valid=valid,
                                equivalent=equivalent, status="assessed" if evaluated else "interval_unavailable"))

    for left, right in combinations(MODES, 2):
        pair = f"{left}_{right}"
        for metric in ("pearson", "spearman", "cosine"):
            field = f"{metric}_{pair}"
            low, high, valid = bootstrap_interval(draws.reindex(columns=[field])[field], alpha=.05)
            similarity.append(dict(pair=pair, metric=metric, n_pca=pca_size, estimate=point[field],
                                   ci95_low=low, ci95_high=high, n_bootstrap=len(draws), n_valid=valid))
    return pd.DataFrame(equivalence), pd.DataFrame(similarity)


def main():
    args = parse_args()
    out = args.out_root.expanduser().resolve() / f"fdc_consistency_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results: {out}", flush=True)
    audit = dict(status="started", atlas=directions.ATLAS, modalities=MODES, baseline=args.baseline,
                 direction_inputs={}, seed=args.seed, jobs=args.jobs, n_bootstrap=args.n_bootstrap,
                 equivalence_ratio_lower=1/args.equivalence_ratio, equivalence_ratio_upper=args.equivalence_ratio,
                 reference_run=args.reference_run, pca_orientation="original equal-positive anchor",
                 equivalence="Paired patient bootstrap of log OR(ABS) minus log OR(POS). "
                             "A 90% interval must lie strictly inside the user-defined equivalence bounds.")
    try:
        upstream = core.get_upstream()
        model = upstream["06"]
        reference = core.load_inputs(args, upstream)
        data = directions.read_directions(args, reference, audit["direction_inputs"])
        audit["visit_inputs"] = {tag: frame.attrs["audit"] for tag, frame in reference.items()}
        audit["clinical_inputs"] = {key: getattr(args, key) for key in
                                    ("clinical_csv1", "clinical_csv2", "cst_load_csv", "cst_id_col",
                                     "baseline_sas", "sas_id_col")}
        reference, covariates = shared.add_mean_covariates(reference, args, model, audit)
        pca_ids, models, counts, _ = shared.common_sample(reference, data, covariates, modes=MODES)
        audit["n_pca_common"] = len(pca_ids)
        core.write_csv(out / "sample_counts.csv", counts)
        if args.covariate_report:
            shared_covariate_report(out, "evidence", reference, pca_ids, models, covariates, model)
        print(counts.to_string(index=False), flush=True)
        if len(pca_ids) < 2:
            raise ValueError("Fewer than two C3 patients have all nine maps in all three modes.")
        matrices = {mode: data[mode].loc[pca_ids, FEATURES].to_numpy(dtype=float) for mode in MODES}
        for mode, matrix in matrices.items():
            if not np.isfinite(matrix).all() or (np.ptp(matrix, axis=0) == 0).any():
                raise ValueError(f"{mode}: the common PCA sample has missing or constant features.")
        visits = prepared_visits(pca_ids, models, covariates, model)
        validate_point = None
        if args.reference_run:
            validate_point = partial(check_point, reference=reference_models(args.reference_run, counts, len(pca_ids)))
        if args.check_only:
            audit["status"] = "checked"
            return 0

        point, records = run_bootstrap(matrices, visits, n_draws=args.n_bootstrap, jobs=args.jobs,
                                       seed=args.seed, validate_point=validate_point)
        if len(records) != args.n_bootstrap:
            raise RuntimeError("Bootstrap did not account for every requested draw.")
        draws = pd.DataFrame(records)
        core.write_csv(out / "paired_bootstrap_draws.csv", draws)
        loadings = pd.DataFrame({"feature": FEATURES, **point["weights"]})
        core.write_csv(out / "pca_loadings.csv", loadings)
        equivalence, similarity = summarize(point, draws, visits, len(pca_ids), args.equivalence_ratio)
        core.write_csv(out / "abs_pos_equivalence.csv", equivalence)
        core.write_csv(out / "pc1_spatial_agreement.csv", similarity)
        plot_evidence(equivalence, similarity, out, ratio_margin=args.equivalence_ratio)
        evaluated = equivalence.status.eq("assessed").all()
        equivalent = bool(equivalence.equivalent.all()) if evaluated else None
        audit.update(status="complete" if evaluated else "bootstrap_intervals_unavailable",
                     n_successful_draws=int(draws.status.eq("ok").sum()),
                     equivalent_at_all_visits_under_margin=equivalent)
        print(equivalence[["timepoint", "n_model", "or_ratio", "ci90_low", "ci90_high", "equivalent", "status"]]
              .to_string(index=False), flush=True)
        print(similarity[["pair", "metric", "estimate", "ci95_low", "ci95_high"]].to_string(index=False), flush=True)
        return 0 if evaluated else 2
    except c3.DATA_ERRORS as exc:
        audit.update(status="failed", error=str(exc))
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    finally:
        core.write_json(out / "run_manifest.json", audit)


if __name__ == "__main__":
    raise SystemExit(main())
