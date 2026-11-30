"""Convergent validity (Spearman/Pearson), bootstrap CIs, and non-parametric tests (TICKET-05)."""

import itertools
import math

import numpy as np
from scipy import stats

from eu_interests.config import TARGET_COUNTRIES
from eu_interests.schemas import (
    ConvergentValidity,
    CorrelationMetric,
    KruskalWallisMetric,
    KruskalWallisSummary,
    PairwiseMannWhitneyResult,
)


def _safe_float(value: float, fallback: float = 0.0) -> float:
    """Convert numeric scalar to finite Python float."""
    val = float(value)
    return val if math.isfinite(val) else fallback


def compute_correlation_pair(x: np.ndarray, y: np.ndarray) -> CorrelationMetric:
    """Compute Spearman rho and Pearson r with p-values, guarding constant/small inputs."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.shape != y_arr.shape:
        raise ValueError(f"Shape mismatch in correlation: {x_arr.shape} vs {y_arr.shape}")

    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_clean = x_arr[mask]
    y_clean = y_arr[mask]
    n = int(x_clean.size)

    if n < 2 or float(np.std(x_clean)) == 0.0 or float(np.std(y_clean)) == 0.0:
        return CorrelationMetric(
            spearman_rho=0.0,
            spearman_p=1.0,
            pearson_r=0.0,
            pearson_p=1.0,
            n=n,
        )

    sp_res = stats.spearmanr(x_clean, y_clean)
    pe_res = stats.pearsonr(x_clean, y_clean)
    return CorrelationMetric(
        spearman_rho=_safe_float(sp_res.statistic, 0.0),
        spearman_p=min(1.0, max(0.0, _safe_float(sp_res.pvalue, 1.0))),
        pearson_r=_safe_float(pe_res.statistic, 0.0),
        pearson_p=min(1.0, max(0.0, _safe_float(pe_res.pvalue, 1.0))),
        n=n,
    )


def compute_convergent_validity(
    axis_x: np.ndarray,
    llm_reg: np.ndarray,
    axis_y: np.ndarray,
    llm_fed: np.ndarray,
) -> ConvergentValidity:
    """Compute convergent validity correlations for Axis X and Axis Y against LLM scores."""
    return ConvergentValidity(
        axis_x_vs_llm_reg=compute_correlation_pair(axis_x, llm_reg),
        axis_y_vs_llm_fed=compute_correlation_pair(axis_y, llm_fed),
    )


def bootstrap_mean_ci(
    values: np.ndarray | list[float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute sample mean and 95% percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if n == 1 or n_resamples < 1:
        return mean_val, mean_val, mean_val

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(arr[indices], axis=1)
    ci_low, ci_high = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (
        _safe_float(mean_val, 0.0),
        _safe_float(float(ci_low), mean_val),
        _safe_float(float(ci_high), mean_val),
    )


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down correction to a list of raw p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda item: float(item[1]))
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, raw_p) in enumerate(indexed):
        p_val = min(1.0, max(0.0, _safe_float(raw_p, 1.0)))
        candidate = min(1.0, (m - rank) * p_val)
        running_max = max(running_max, candidate)
        adjusted[orig_idx] = running_max
    return adjusted


def _kruskal_for_groups(groups: list[np.ndarray]) -> KruskalWallisMetric:
    """Compute Kruskal-Wallis H-test across non-empty groups with constant-input guard."""
    non_empty = [g[np.isfinite(g)] for g in groups if np.isfinite(g).any()]
    if len(non_empty) < 2:
        return KruskalWallisMetric(h_stat=0.0, p_value=1.0)
    combined = np.concatenate(non_empty)
    if float(np.std(combined)) == 0.0:
        return KruskalWallisMetric(h_stat=0.0, p_value=1.0)
    try:
        res = stats.kruskal(*non_empty)
    except ValueError:
        return KruskalWallisMetric(h_stat=0.0, p_value=1.0)
    return KruskalWallisMetric(
        h_stat=max(0.0, _safe_float(res.statistic, 0.0)),
        p_value=min(1.0, max(0.0, _safe_float(res.pvalue, 1.0))),
    )


def compute_kruskal_wallis_by_country(
    countries: list[str],
    axis_x: np.ndarray,
    axis_y: np.ndarray,
    *,
    target_countries: tuple[str, ...] = TARGET_COUNTRIES,
) -> KruskalWallisSummary:
    """Run omnibus Kruskal-Wallis tests across the 5 target countries for Axis X and Axis Y."""
    country_arr = np.asarray(countries, dtype=object)
    x_arr = np.asarray(axis_x, dtype=np.float64)
    y_arr = np.asarray(axis_y, dtype=np.float64)

    x_groups = [x_arr[country_arr == code] for code in target_countries]
    y_groups = [y_arr[country_arr == code] for code in target_countries]
    return KruskalWallisSummary(
        axis_x_by_country=_kruskal_for_groups(x_groups),
        axis_y_by_country=_kruskal_for_groups(y_groups),
    )


def compute_pairwise_mann_whitney(
    countries: list[str],
    axis_x: np.ndarray,
    axis_y: np.ndarray,
    *,
    target_countries: tuple[str, ...] = TARGET_COUNTRIES,
) -> list[PairwiseMannWhitneyResult]:
    """Run all 10 pairwise Mann-Whitney U tests per axis with Holm-Bonferroni correction."""
    country_arr = np.asarray(countries, dtype=object)
    x_arr = np.asarray(axis_x, dtype=np.float64)
    y_arr = np.asarray(axis_y, dtype=np.float64)
    pairs = list(itertools.combinations(target_countries, 2))

    results: list[PairwiseMannWhitneyResult] = []
    for axis_name, values_arr in (("axis_x", x_arr), ("axis_y", y_arr)):
        raw_rows: list[tuple[str, str, float, float]] = []
        for group_a, group_b in pairs:
            vec_a = values_arr[country_arr == group_a]
            vec_b = values_arr[country_arr == group_b]
            vec_a = vec_a[np.isfinite(vec_a)]
            vec_b = vec_b[np.isfinite(vec_b)]
            if vec_a.size == 0 or vec_b.size == 0:
                raw_rows.append((group_a, group_b, 0.0, 1.0))
                continue
            res = stats.mannwhitneyu(vec_a, vec_b, alternative="two-sided")
            raw_rows.append(
                (
                    group_a,
                    group_b,
                    max(0.0, _safe_float(res.statistic, 0.0)),
                    min(1.0, max(0.0, _safe_float(res.pvalue, 1.0))),
                )
            )

        corrected_ps = holm_bonferroni([row[3] for row in raw_rows])
        for (group_a, group_b, u_stat, p_raw), p_holm in zip(
            raw_rows, corrected_ps, strict=True
        ):
            results.append(
                PairwiseMannWhitneyResult(
                    axis=axis_name,
                    group_a=group_a,
                    group_b=group_b,
                    u_stat=u_stat,
                    p_raw=p_raw,
                    p_holm=p_holm,
                    significant_05=bool(p_holm < 0.05),
                )
            )
    return results
