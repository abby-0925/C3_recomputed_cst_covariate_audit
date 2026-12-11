"""Paired patient bootstrap for the C3 fixed-nine direction analyses."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import warnings

import numpy as np
from scipy.stats import rankdata
from statsmodels.miscmodels.ordinal_model import OrderedModel
from threadpoolctl import threadpool_limits


MODES = ("ABS", "POS", "NEG")
VISITS = ("m3", "m6", "m12")
_STATE = None
_THREAD_LIMIT = None
_FIT_ERRORS = (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError)


def _validated_inputs(matrices, visits):
    if set(matrices) != set(MODES) or set(visits) != set(VISITS):
        raise ValueError("Expected ABS/POS/NEG arrays and m3/m6/m12 visit designs.")
    matrix_arrays = {mode: np.asarray(matrices[mode], dtype=float) for mode in MODES}
    n_patients = len(matrix_arrays["ABS"])
    for mode, values in matrix_arrays.items():
        if (n_patients < 20 or values.shape != (n_patients, 9)
                or not np.isfinite(values).all()):
            raise ValueError(f"{mode}: expected aligned, complete n-by-9 PCA inputs.")
    visit_arrays = {}
    for visit in VISITS:
        positions, baseline, outcome = map(np.asarray, visits[visit])
        if (positions.ndim != 1 or not np.issubdtype(positions.dtype, np.integer)
                or len(positions) < 20 or (positions < 0).any() or (positions >= n_patients).any()
                or len(np.unique(positions)) != len(positions)):
            raise ValueError(f"{visit}: invalid or repeated pooled patient positions.")
        if (baseline.ndim != 2 or baseline.shape[0] != len(positions) or baseline.shape[1] == 0
                or not np.isfinite(baseline).all()):
            raise ValueError(f"{visit}: invalid baseline design.")
        if (outcome.shape != (len(positions),) or not np.isin(outcome, np.arange(7)).all()
                or len(np.unique(outcome)) < 2):
            raise ValueError(f"{visit}: invalid or invariant mRS.")
        visit_arrays[visit] = (positions, baseline.astype(float, copy=False), outcome.astype(int, copy=False))
    return matrix_arrays, visit_arrays


def _fit_axes(matrices, sampled):
    """Refit standardized PCA under the original equal-positive sign anchor."""
    weights, scores = {}, {}
    for mode, matrix in matrices.items():
        observed = matrix[sampled]
        mean, scale = observed.mean(axis=0), observed.std(axis=0, ddof=0)
        if (scale <= 0).any():
            raise ValueError(f"{mode}: invariant input in the PCA resample.")
        standardized = (observed - mean) / scale
        standardized -= standardized.mean(axis=0)
        eigenvalues, eigenvectors = np.linalg.eigh(standardized.T @ standardized)
        if eigenvalues[-1] - eigenvalues[-2] <= 32 * np.finfo(float).eps * eigenvalues[-1]:
            raise ValueError(f"{mode}: tied leading eigenvalues in the PCA resample.")
        weight = eigenvectors[:, -1]
        anchor_cosine = weight.sum() / np.sqrt(len(weight))
        if abs(anchor_cosine) <= 1e-8:
            raise ValueError(f"{mode}: ambiguous equal-positive PCA orientation.")
        weight = weight * np.sign(anchor_cosine)
        projected = ((matrix - mean) / scale) @ weight
        observed_pc = projected[sampled]
        pc_sd = observed_pc.std(ddof=1)
        if not np.isfinite(pc_sd) or pc_sd <= 0:
            raise ValueError(f"{mode}: invalid pooled PCA score SD.")
        weights[mode] = weight
        scores[mode] = (projected - observed_pc.mean()) / pc_sd
    return weights, scores


def _spatial_metrics(weights, scores, sampled):
    pooled = np.column_stack([scores[mode][sampled] for mode in MODES])
    ranked = np.column_stack([rankdata(column) for column in pooled.T])
    pearson, spearman = np.corrcoef(pooled, rowvar=False), np.corrcoef(ranked, rowvar=False)
    metrics = {}
    for i, j in combinations(range(len(MODES)), 2):
        left, right = MODES[i], MODES[j]
        key = f"{left}_{right}"
        metrics[f"pearson_{key}"] = float(pearson[i, j])
        metrics[f"spearman_{key}"] = float(spearman[i, j])
        metrics[f"cosine_{key}"] = float(np.clip(weights[left] @ weights[right], -1.0, 1.0))
    return metrics


def _fit_ordinal(baseline, outcome, scores, start):
    """Fit PC1 with shared covariates and report its coefficient per pooled SD."""
    if len(outcome) < max(20, baseline.shape[1] + 4):
        raise ValueError("Too few ordinal regression observations.")
    sd = scores.std(ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Invariant PC1 in the visit sample.")
    standard_scores = (scores - scores.mean()) / sd
    design = np.column_stack((baseline, standard_scores))
    centered = design - design.mean(axis=0)
    if np.linalg.matrix_rank(centered) != design.shape[1]:
        raise ValueError("Rank-deficient ordinal regression design.")

    model = OrderedModel(outcome, design, distr="logit")
    attempts = (start, None) if start is not None else (None,)
    for initial in attempts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = model.fit(start_params=initial, method="bfgs", maxiter=500,
                            skip_hessian=True, disp=False)
        params = np.asarray(fit.params)
        if fit.mle_retvals.get("converged", False) and np.isfinite(params).all() and np.isfinite(fit.llf):
            return float(params[baseline.shape[1]] / sd), params
    raise ValueError("Ordinal model did not converge to a finite fit.")


def _effects(visits, scores, counts, starts, outcome_levels):
    values, parameters, errors = {}, {}, []
    for visit, (positions, design, outcome) in visits.items():
        rows = np.repeat(np.arange(len(positions)), counts[positions])
        outcomes = outcome[rows]
        observed_levels = np.unique(outcomes)
        if len(observed_levels) < 2:
            errors.append(f"{visit}: fewer than two observed mRS levels in the resample")
            continue
        baseline = design[rows]
        patient_positions = positions[rows]
        for mode in ("ABS", "POS"):
            key = f"beta_{mode}_{visit}"
            # OrderedModel uses observed levels. Changed cutpoints need a fresh start.
            initial = starts.get(key) if np.array_equal(observed_levels, outcome_levels[visit]) else None
            try:
                values[key], parameters[key] = _fit_ordinal(
                    baseline, outcomes, scores[mode][patient_positions], initial
                )
            except _FIT_ERRORS as exc:
                errors.append(f"{mode}/{visit}: {exc}")
    return values, parameters, errors


def _initialize(matrices, visits, starts, outcome_levels):
    global _STATE, _THREAD_LIMIT
    _THREAD_LIMIT = threadpool_limits(limits=1)
    _STATE = (matrices, visits, starts, outcome_levels)


def _draw(task):
    number, seed = task
    matrices, visits, starts, outcome_levels = _STATE
    n = len(matrices["ABS"])
    sampled = np.random.default_rng(seed).integers(n, size=n)
    counts = np.bincount(sampled, minlength=n)
    row = {"draw": number}
    try:
        weights, scores = _fit_axes(matrices, sampled)
        row.update(_spatial_metrics(weights, scores, sampled))
        values, _, errors = _effects(visits, scores, counts, starts, outcome_levels)
        row.update(values)
    except _FIT_ERRORS as exc:
        errors = [str(exc)]
    row.update(status="failed" if errors else "ok", reason=" | ".join(errors))
    return row


def _collect(rows, n_draws):
    results = []
    for i, row in enumerate(rows, 1):
        results.append(row)
        if i % max(1, min(50, n_draws // 10)) == 0 or i == n_draws:
            print(f"Bootstrap {i}/{n_draws} draws complete.", flush=True)
    return results


def run_bootstrap(matrices, visits, *, n_draws, jobs, seed, validate_point=None):
    """Refit all PCA and ABS/POS models on the same resampled patient multiset."""
    if n_draws < 1 or jobs < 1:
        raise ValueError("The bootstrap needs positive draw and worker counts.")
    matrices, visits = _validated_inputs(matrices, visits)
    outcome_levels = {visit: np.unique(outcome) for visit, (_, _, outcome) in visits.items()}
    n = len(matrices["ABS"])
    original = np.arange(n)
    with threadpool_limits(limits=1):
        weights, scores = _fit_axes(matrices, original)
        point = dict(_spatial_metrics(weights, scores, original), weights=weights)
        values, starts, errors = _effects(visits, scores, np.ones(n, dtype=int), {}, outcome_levels)
        if errors:
            raise ValueError("Original matched models failed: " + " | ".join(errors))
        point.update(values)
        if validate_point is not None:
            validate_point(point)
    state = (matrices, visits, starts, outcome_levels)
    tasks = list(enumerate(np.random.SeedSequence(seed).spawn(n_draws), 1))
    if jobs == 1:
        global _STATE
        _STATE = state
        try:
            with threadpool_limits(limits=1):
                draws = _collect(map(_draw, tasks), n_draws)
        finally:
            _STATE = None
    else:
        workers = min(jobs, n_draws)
        with ProcessPoolExecutor(max_workers=workers, initializer=_initialize, initargs=state) as pool:
            draws = _collect(pool.map(_draw, tasks, chunksize=max(1, n_draws // (workers * 32))), n_draws)
    return point, draws
