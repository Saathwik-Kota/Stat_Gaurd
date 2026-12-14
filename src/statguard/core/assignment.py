"""Deterministic salted SHA-256 experiment bucketing and analytical/bootstrap power planner."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy import optimize, stats

from statguard.schemas import PowerPlanResult, VariantAllocation

DEFAULT_N_BUCKETS = 10_000


def compute_bucket(
    user_id: str | int, experiment_salt: str, n_buckets: int = DEFAULT_N_BUCKETS
) -> int:
    """Map (experiment_salt, user_id) deterministically to a uniform integer in [0, n_buckets).

    Uses the first 8 bytes of ``SHA-256(f"{experiment_salt}:{user_id}")`` modulo ``n_buckets``,
    keeping modulo bias below ``n_buckets / 2^64 < 1e-15``.
    """
    if n_buckets <= 0:
        raise ValueError(f"n_buckets must be positive, got {n_buckets}.")
    key = f"{experiment_salt}:{user_id}".encode()
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], byteorder="big") % n_buckets


def assign_variants(
    user_ids: Iterable[str | int],
    experiment_salt: str,
    variants: Sequence[VariantAllocation] | None = None,
    traffic_allocation: float = 1.0,
    n_buckets: int = DEFAULT_N_BUCKETS,
) -> list[str | None]:
    """Assign each user deterministically to a variant or ``None`` if outside traffic allocation."""
    if not (0.0 < traffic_allocation <= 1.0):
        raise ValueError(f"traffic_allocation must be in (0, 1], got {traffic_allocation}.")

    if variants is None:
        allocs = [
            VariantAllocation(name="control", weight=0.5),
            VariantAllocation(name="treatment", weight=0.5),
        ]
    else:
        allocs = list(variants)
        total_w = sum(v.weight for v in allocs)
        if abs(total_w - 1.0) > 1e-6:
            raise ValueError(f"Variant weights must sum to 1.0, got {total_w:.6f}.")

    active_buckets = traffic_allocation * float(n_buckets)
    cum_thresholds: list[tuple[float, str]] = []
    running = 0.0
    for alloc in allocs:
        running += alloc.weight * active_buckets
        cum_thresholds.append((running, alloc.name))
    # Snap final threshold to avoid floating-point rounding drift at exact boundary.
    cum_thresholds[-1] = (active_buckets, cum_thresholds[-1][1])

    assignments: list[str | None] = []
    for uid in user_ids:
        bucket = float(compute_bucket(uid, experiment_salt, n_buckets=n_buckets))
        if bucket >= active_buckets:
            assignments.append(None)
            continue
        chosen = cum_thresholds[-1][1]
        for threshold, name in cum_thresholds:
            if bucket < threshold:
                chosen = name
                break
        assignments.append(chosen)
    return assignments


def assign_binary_variants(
    user_ids: Iterable[str | int],
    experiment_salt: str,
    treatment_weight: float = 0.5,
    control_name: str = "control",
    treatment_name: str = "treatment",
) -> list[str]:
    """Deterministically assign every user to one of two variants across 100% traffic."""
    if not (0.0 < treatment_weight < 1.0):
        raise ValueError(f"treatment_weight must be in (0, 1), got {treatment_weight}.")
    variants = [
        VariantAllocation(name=treatment_name, weight=treatment_weight),
        VariantAllocation(name=control_name, weight=1.0 - treatment_weight),
    ]
    raw = assign_variants(user_ids, experiment_salt=experiment_salt, variants=variants)
    return [v if v is not None else control_name for v in raw]


def verify_salt_orthogonality(
    user_ids: Sequence[str | int],
    salt_a: str,
    salt_b: str,
    variants_a: Sequence[VariantAllocation] | None = None,
    variants_b: Sequence[VariantAllocation] | None = None,
) -> tuple[float, float]:
    """Test statistical independence of two concurrent experiment salts via Pearson Chi-square.

    Returns ``(chi2_stat, p_value)`` from the contingency table of joint assignments.
    """
    if salt_a == salt_b:
        raise ValueError("Concurrent experiments must use distinct salts.")
    assign_a = assign_variants(user_ids, experiment_salt=salt_a, variants=variants_a)
    assign_b = assign_variants(user_ids, experiment_salt=salt_b, variants=variants_b)

    labels_a = sorted({v for v in assign_a if v is not None})
    labels_b = sorted({v for v in assign_b if v is not None})
    idx_a = {lbl: i for i, lbl in enumerate(labels_a)}
    idx_b = {lbl: j for j, lbl in enumerate(labels_b)}

    table = np.zeros((len(labels_a), len(labels_b)), dtype=np.int64)
    for va, vb in zip(assign_a, assign_b, strict=True):
        if va is not None and vb is not None:
            table[idx_a[va], idx_b[vb]] += 1

    chi2_res = stats.chi2_contingency(table, correction=False)
    return float(chi2_res.statistic), float(chi2_res.pvalue)


def _z_critical(alpha: float, two_sided: bool) -> float:
    tail_alpha = alpha / 2.0 if two_sided else alpha
    return float(stats.norm.ppf(1.0 - tail_alpha))


def _proportion_sample_size(
    p0: float,
    delta: float,
    alpha: float,
    power: float,
    treatment_fraction: float,
    two_sided: bool,
) -> int:
    """Two-proportion normal-approximation sample size with pooled null SE and unpooled alt SE.

    Formula:
        N = ceil((z_{1-a/2} * sqrt(p_bar*(1-p_bar)*(1/r + 1/(1-r)))
                  + z_{1-b} * sqrt(p0*(1-p0)/(1-r) + p1*(1-p1)/r))^2 / delta^2)
    """
    p1 = p0 + delta
    if not (0.0 < p0 < 1.0) or not (0.0 < p1 < 1.0):
        raise ValueError(f"Baseline ({p0}) and target ({p1}) proportions must lie in (0, 1).")
    if abs(delta) < 1e-12:
        raise ValueError("MDE delta must be non-zero.")

    r = treatment_fraction
    p_bar = (1.0 - r) * p0 + r * p1
    z_alpha = _z_critical(alpha, two_sided=two_sided)
    z_beta = float(stats.norm.ppf(power))

    null_term = z_alpha * math.sqrt(p_bar * (1.0 - p_bar) * (1.0 / r + 1.0 / (1.0 - r)))
    alt_term = z_beta * math.sqrt(p0 * (1.0 - p0) / (1.0 - r) + p1 * (1.0 - p1) / r)
    return int(math.ceil(((null_term + alt_term) ** 2) / (delta**2)))


def plan_sample_size(
    metric_type: str = "continuous",
    *,
    baseline_mean: float | None = None,
    baseline_std: float | None = None,
    baseline_rate: float | None = None,
    mde_abs: float | None = None,
    mde_rel: float | None = None,
    alpha: float = 0.05,
    power: float = 0.80,
    treatment_fraction: float = 0.5,
    cuped_rho: float = 0.0,
    two_sided: bool = True,
) -> PowerPlanResult:
    """Compute analytical required sample size, CUPED-adjusted N, and MDE.

    Continuous formula:
        N_raw = ceil((z_{1-a/2} + z_{1-b})^2 * sigma^2 * (1/r + 1/(1-r)) / delta^2)
    CUPED adjustment:
        N_cuped = ceil(N_raw * (1 - rho^2))
    """
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}.")
    if not (0.1 < power < 0.9999):
        raise ValueError(f"power must be in (0.1, 0.9999), got {power}.")
    if not (0.0 < treatment_fraction < 1.0):
        raise ValueError(f"treatment_fraction must be in (0, 1), got {treatment_fraction}.")
    if not (0.0 <= abs(cuped_rho) < 1.0):
        raise ValueError(f"|cuped_rho| must be in [0, 1), got {cuped_rho}.")

    r = treatment_fraction
    alloc_factor = (1.0 / r) + (1.0 / (1.0 - r))

    if metric_type == "continuous":
        if baseline_std is None or baseline_std <= 0.0:
            raise ValueError("Continuous sample size planning requires positive baseline_std.")
        if mde_abs is None:
            if mde_rel is None or baseline_mean is None or abs(baseline_mean) < 1e-12:
                raise ValueError("Provide mde_abs or (mde_rel and non-zero baseline_mean).")
            delta = abs(mde_rel * baseline_mean)
        else:
            delta = abs(mde_abs)
        if delta <= 0.0:
            raise ValueError("MDE must be strictly positive.")

        z_alpha = _z_critical(alpha, two_sided=two_sided)
        z_beta = float(stats.norm.ppf(power))
        n_raw = int(
            math.ceil(((z_alpha + z_beta) ** 2) * (baseline_std**2) * alloc_factor / (delta**2))
        )
        rel_val = (
            delta / abs(baseline_mean) if baseline_mean and abs(baseline_mean) > 1e-12 else None
        )
        resolved_type: Literal["continuous", "proportion"] = "continuous"
    elif metric_type == "proportion":
        if baseline_rate is None or not (0.0 < baseline_rate < 1.0):
            raise ValueError("Proportion planning requires baseline_rate in (0, 1).")
        if mde_abs is None:
            if mde_rel is None:
                raise ValueError("Provide mde_abs or mde_rel for proportion planning.")
            delta = mde_rel * baseline_rate
        else:
            delta = mde_abs
        n_raw = _proportion_sample_size(
            p0=baseline_rate,
            delta=delta,
            alpha=alpha,
            power=power,
            treatment_fraction=r,
            two_sided=two_sided,
        )
        rel_val = abs(delta) / baseline_rate
        delta = abs(delta)
        resolved_type = "proportion"
    else:
        raise ValueError(
            f"Unsupported metric_type '{metric_type}'. Use 'continuous' or 'proportion'."
        )

    vr_factor = 1.0 - (cuped_rho**2)
    n_cuped = max(2, int(math.ceil(n_raw * vr_factor)))
    savings_pct = (1.0 - (n_cuped / n_raw)) * 100.0 if n_raw > 0 else 0.0

    treat_n = max(1, int(round(n_cuped * r)))
    ctrl_n = max(1, n_cuped - treat_n)

    return PowerPlanResult(
        metric_type=resolved_type,
        required_total_n=n_raw,
        control_n=ctrl_n,
        treatment_n=treat_n,
        mde_abs=float(delta),
        mde_rel=float(rel_val) if rel_val is not None else None,
        cuped_rho=float(cuped_rho),
        cuped_adjusted_n=n_cuped,
        sample_savings_pct=float(savings_pct),
        alpha=alpha,
        target_power=power,
    )


def compute_mde(
    total_n: int,
    metric_type: str = "continuous",
    *,
    baseline_std: float | None = None,
    baseline_rate: float | None = None,
    alpha: float = 0.05,
    power: float = 0.80,
    treatment_fraction: float = 0.5,
    cuped_rho: float = 0.0,
    two_sided: bool = True,
) -> tuple[float, float]:
    """Compute raw and CUPED-adjusted absolute Minimum Detectable Effect for fixed total_n."""
    if total_n < 4:
        raise ValueError(f"total_n must be >= 4, got {total_n}.")
    if not (0.0 <= abs(cuped_rho) < 1.0):
        raise ValueError(f"|cuped_rho| must be in [0, 1), got {cuped_rho}.")

    r = treatment_fraction
    alloc_se_mult = math.sqrt((1.0 / (r * total_n)) + (1.0 / ((1.0 - r) * total_n)))
    cuped_scale = math.sqrt(1.0 - cuped_rho**2)

    if metric_type == "continuous":
        if baseline_std is None or baseline_std <= 0.0:
            raise ValueError("Continuous MDE requires positive baseline_std.")
        z_sum = _z_critical(alpha, two_sided=two_sided) + float(stats.norm.ppf(power))
        mde_raw = z_sum * baseline_std * alloc_se_mult
        return float(mde_raw), float(mde_raw * cuped_scale)

    if metric_type == "proportion":
        if baseline_rate is None or not (0.0 < baseline_rate < 1.0):
            raise ValueError("Proportion MDE requires baseline_rate in (0, 1).")
        max_delta = (1.0 - baseline_rate) * 0.999
        low_delta = 1e-6

        def _objective(d: float) -> float:
            req_n = _proportion_sample_size(
                p0=baseline_rate,
                delta=d,
                alpha=alpha,
                power=power,
                treatment_fraction=r,
                two_sided=two_sided,
            )
            return float(req_n - total_n)

        if _objective(max_delta) > 0.0:
            mde_raw = max_delta
        else:
            mde_raw = float(optimize.brentq(_objective, low_delta, max_delta, xtol=1e-7))
        return float(mde_raw), float(mde_raw * cuped_scale)

    raise ValueError(f"Unsupported metric_type '{metric_type}'.")


def estimate_bootstrap_power(
    historical_y: npt.NDArray[np.float64],
    total_n: int,
    mde_abs: float,
    *,
    historical_x: npt.NDArray[np.float64] | None = None,
    treatment_fraction: float = 0.5,
    alpha: float = 0.05,
    n_bootstrap: int = 1000,
    two_sided: bool = True,
    seed: int = 42,
) -> tuple[float, tuple[float, float]]:
    """Estimate statistical power via vectorized non-parametric bootstrap for heavy-tailed metrics.

    Optionally applies pooled-theta CUPED adjustment per bootstrap draw when ``historical_x``
    is provided. Returns ``(empirical_power, (wilson_ci_low, wilson_ci_high))``.
    """
    y_arr = np.asarray(historical_y, dtype=np.float64)
    if y_arr.ndim != 1 or y_arr.size < 20:
        raise ValueError("historical_y must be a 1D array with at least 20 observations.")
    if historical_x is not None:
        x_arr = np.asarray(historical_x, dtype=np.float64)
        if x_arr.shape != y_arr.shape:
            raise ValueError("historical_x must have the same shape as historical_y.")
    else:
        x_arr = None

    n_treat = max(2, int(round(total_n * treatment_fraction)))
    n_ctrl = max(2, total_n - n_treat)
    rng = np.random.default_rng(seed)

    z_crit = _z_critical(alpha, two_sided=two_sided)
    batch_size = min(250, n_bootstrap)
    rejections = 0
    done = 0

    while done < n_bootstrap:
        cur = min(batch_size, n_bootstrap - done)
        idx_c = rng.integers(0, y_arr.size, size=(cur, n_ctrl))
        idx_t = rng.integers(0, y_arr.size, size=(cur, n_treat))

        yc = y_arr[idx_c]
        yt = y_arr[idx_t] + mde_abs

        if x_arr is not None:
            xc = x_arr[idx_c]
            xt = x_arr[idx_t]
            y_pool = np.concatenate([yc, yt], axis=1)
            x_pool = np.concatenate([xc, xt], axis=1)
            x_mean = np.mean(x_pool, axis=1, keepdims=True)
            y_mean = np.mean(y_pool, axis=1, keepdims=True)
            dx = x_pool - x_mean
            dy = y_pool - y_mean
            var_x = np.sum(dx * dx, axis=1)
            cov_xy = np.sum(dx * dy, axis=1)
            theta = np.where(var_x > 1e-12, cov_xy / np.maximum(var_x, 1e-12), 0.0)[:, None]
            yc = yc - theta * (xc - x_mean)
            yt = yt - theta * (xt - x_mean)

        diff = np.mean(yt, axis=1) - np.mean(yc, axis=1)
        se = np.sqrt(np.var(yt, axis=1, ddof=1) / n_treat + np.var(yc, axis=1, ddof=1) / n_ctrl)
        z_stat = np.where(se > 1e-15, diff / np.maximum(se, 1e-15), 0.0)

        rejected = (np.abs(z_stat) >= z_crit) if two_sided else (z_stat >= z_crit)
        rejections += int(np.sum(rejected))
        done += cur

    p_hat = rejections / float(n_bootstrap)
    # 95% Wilson score interval for Monte Carlo power precision.
    z_w = 1.959963984540054
    denom = 1.0 + (z_w**2) / n_bootstrap
    center = (p_hat + (z_w**2) / (2.0 * n_bootstrap)) / denom
    half = (
        z_w * math.sqrt((p_hat * (1.0 - p_hat) + (z_w**2) / (4.0 * n_bootstrap)) / n_bootstrap)
    ) / denom
    ci_low = max(0.0, min(p_hat, float(center - half)))
    ci_high = min(1.0, max(p_hat, float(center + half)))
    return float(p_hat), (ci_low, ci_high)
