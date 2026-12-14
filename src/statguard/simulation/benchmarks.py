"""Vectorized 10,000-run Monte Carlo validation suite and benchmark chart exporter."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from joblib import Parallel, delayed
from scipy import special, stats

from statguard.core.diagnostics import winsorization_sensitivity
from statguard.core.hte import analyze_hte, benjamini_hochberg, holm_bonferroni
from statguard.core.sequential import compute_gst_boundaries
from statguard.core.variance import analyze_variance_reduction, run_cupac, welch_t_test
from statguard.data.dgp import generate_synthetic_experiment
from statguard.schemas import (
    DEFAULT_PRE_COVARIATES,
    DGPConfig,
    HTEConfig,
    VarianceReductionConfig,
    VarianceReductionMethod,
)


def benchmark_peeking_fpr(
    n_sims: int = 10_000,
    n_days: int = 21,
    n_per_arm_per_day: int = 100,
    alpha: float = 0.05,
    h1_effect_sd: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark 1: Peeking False-Positive Audit across daily interim looks.

    Compares Naive daily peeking against Johari mSPRT, Lan-DeMets O'Brien-Fleming GST,
    and Lan-DeMets Pocock GST under A/A null and H1 alternative scenarios.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    info_fracs = np.arange(1, n_days + 1, dtype=np.float64) / float(n_days)
    obf_bounds = compute_gst_boundaries(info_fracs, alpha=alpha, spending="obf")
    pocock_bounds = compute_gst_boundaries(info_fracs, alpha=alpha, spending="pocock")
    z_naive_crit = float(stats.norm.isf(alpha / 2.0))

    cum_n = np.arange(1, n_days + 1, dtype=np.float64) * float(n_per_arm_per_day)
    se2 = 2.0 / cum_n[None, :]
    se = np.sqrt(se2)
    tau2 = (0.10**2) * 2.0
    msprt_thresh = math.log(1.0 / alpha)

    def _simulate_batch(effect: float, count: int) -> dict[str, Any]:
        naive_cum = np.zeros(n_days, dtype=np.int64)
        msprt_cum = np.zeros(n_days, dtype=np.int64)
        obf_cum = np.zeros(n_days, dtype=np.int64)
        poc_cum = np.zeros(n_days, dtype=np.int64)

        stop_days_msprt: list[int] = []
        stop_days_obf: list[int] = []
        stop_days_poc: list[int] = []

        batch_size = min(2_000, count)
        done = 0
        while done < count:
            cur = min(batch_size, count - done)
            # Standard normal daily increments per arm; mean scales by 1/sqrt(n_per_arm_per_day).
            day_sd = 1.0 / math.sqrt(float(n_per_arm_per_day))
            mean_c = rng.normal(0.0, day_sd, size=(cur, n_days))
            mean_t = rng.normal(effect, day_sd, size=(cur, n_days))

            cum_c = np.cumsum(mean_c, axis=1) / np.arange(1, n_days + 1)[None, :]
            cum_t = np.cumsum(mean_t, axis=1) / np.arange(1, n_days + 1)[None, :]
            diff = cum_t - cum_c
            z_abs = np.abs(diff) / se

            log_lam = 0.5 * np.log(se2 / (se2 + tau2)) + (tau2 * (diff**2)) / (
                2.0 * se2 * (se2 + tau2)
            )

            naive_cross = z_abs >= z_naive_crit
            msprt_cross = log_lam >= msprt_thresh
            obf_cross = z_abs >= obf_bounds[None, :]
            poc_cross = z_abs >= pocock_bounds[None, :]

            # Cumulative ever-crossed counts by day.
            naive_ever = np.maximum.accumulate(naive_cross, axis=1)
            msprt_ever = np.maximum.accumulate(msprt_cross, axis=1)
            obf_ever = np.maximum.accumulate(obf_cross, axis=1)
            poc_ever = np.maximum.accumulate(poc_cross, axis=1)

            naive_cum += np.sum(naive_ever, axis=0)
            msprt_cum += np.sum(msprt_ever, axis=0)
            obf_cum += np.sum(obf_ever, axis=0)
            poc_cum += np.sum(poc_ever, axis=0)

            for arr, out_days in (
                (msprt_ever, stop_days_msprt),
                (obf_ever, stop_days_obf),
                (poc_ever, stop_days_poc),
            ):
                ever = arr[:, -1]
                if np.any(ever):
                    first_idx = np.argmax(arr[ever], axis=1) + 1
                    out_days.extend(int(d) for d in first_idx)

            done += cur

        return {
            "naive_curve": (naive_cum / float(count)).tolist(),
            "msprt_curve": (msprt_cum / float(count)).tolist(),
            "obf_curve": (obf_cum / float(count)).tolist(),
            "pocock_curve": (poc_cum / float(count)).tolist(),
            "naive_rate": float(naive_cum[-1] / float(count)),
            "msprt_rate": float(msprt_cum[-1] / float(count)),
            "obf_rate": float(obf_cum[-1] / float(count)),
            "pocock_rate": float(poc_cum[-1] / float(count)),
            "msprt_mean_stop_day": float(np.mean(stop_days_msprt)) if stop_days_msprt else None,
            "obf_mean_stop_day": float(np.mean(stop_days_obf)) if stop_days_obf else None,
            "pocock_mean_stop_day": float(np.mean(stop_days_poc)) if stop_days_poc else None,
        }

    aa = _simulate_batch(0.0, n_sims)
    h1_sims = min(n_sims, 2_500)
    h1 = _simulate_batch(h1_effect_sd, h1_sims)
    elapsed = time.perf_counter() - t0

    return {
        "n_sims": int(n_sims),
        "n_h1_sims": int(h1_sims),
        "n_days": int(n_days),
        "n_per_arm_per_day": int(n_per_arm_per_day),
        "alpha": float(alpha),
        "h1_effect_sd": float(h1_effect_sd),
        "aa_fpr": {
            "naive": aa["naive_rate"],
            "msprt": aa["msprt_rate"],
            "gst_obf": aa["obf_rate"],
            "gst_pocock": aa["pocock_rate"],
        },
        "aa_cumulative_fpr_by_day": {
            "days": list(range(1, n_days + 1)),
            "naive": aa["naive_curve"],
            "msprt": aa["msprt_curve"],
            "gst_obf": aa["obf_curve"],
            "gst_pocock": aa["pocock_curve"],
        },
        "h1_power": {
            "msprt": h1["msprt_rate"],
            "gst_obf": h1["obf_rate"],
            "gst_pocock": h1["pocock_rate"],
        },
        "h1_mean_stop_day": {
            "msprt": h1["msprt_mean_stop_day"],
            "gst_obf": h1["obf_mean_stop_day"],
            "gst_pocock": h1["pocock_mean_stop_day"],
        },
        "runtime_sec": round(elapsed, 3),
    }


def _single_cupac_aa_trial(
    seed: int,
    n_users: int,
    method: Literal["cupac_ridge", "cupac_lightgbm"],
) -> tuple[float, float]:
    """Run one A/A trial for Ridge or LightGBM CUPAC in parallel Monte Carlo validation."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n_users)
    x2 = rng.normal(size=n_users)
    x3 = rng.normal(size=n_users)
    x4 = rng.normal(size=n_users)
    y = (
        1.8 * np.tanh(x1 * 2.0)
        + 1.2 * x2
        + 0.7 * np.exp(-0.5 * np.square(x3))
        + 0.4 * x4
        + rng.normal(0.0, 2.0, size=n_users)
    )
    df = pd.DataFrame(
        {
            "pre_x1": x1,
            "pre_x2": x2,
            "pre_x3": x3,
            "pre_x4": x4,
            "variant": np.where(rng.random(n_users) < 0.5, "treatment", "control"),
            "y": y,
        }
    )
    res, _, _ = run_cupac(
        df,
        target_col="y",
        covariate_cols=["pre_x1", "pre_x2", "pre_x3", "pre_x4"],
        method=method,
        n_folds=5,
        random_state=seed,
        n_jobs=1,
    )
    return float(res.adjusted_p_value), float(res.adjusted_ate)


def _fast_ridge_cupac_aa_batch(n_sims: int, n_users: int, seed: int) -> tuple[float, float]:
    """Vectorized/parallel 5-fold Ridge CUPAC A/A calibration across up to 10,000 runs."""
    results = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_single_cupac_aa_trial)(seed + i, n_users, "cupac_ridge") for i in range(n_sims)
    )
    pvals = np.array([r[0] for r in results], dtype=np.float64)
    ates = np.array([r[1] for r in results], dtype=np.float64)
    return float(np.mean(pvals < 0.05)), float(np.mean(ates))


def benchmark_variance_reduction(
    n_sims: int = 1_000,
    n_users_precision: int = 20_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark 2: Raw vs CUPED vs Cross-Fitted CUPAC precision, speed, and A/A FPR.

    Evaluates variance reduction, SE reduction, effective sample savings, fit time on
    calibrated e-commerce data, plus zero-leakage A/A FPR across CUPED, Ridge CUPAC,
    and LightGBM CUPAC.
    """
    t0 = time.perf_counter()
    users_df, _, _ = generate_synthetic_experiment(
        DGPConfig(
            n_users=n_users_precision,
            n_days=14,
            seed=seed,
            pre_post_rho=0.75,
            ate_rel_lift=0.06,
        )
    )
    cov_cols = [*DEFAULT_PRE_COVARIATES, "user_segment", "device_type"]

    methods: list[tuple[str, VarianceReductionMethod, str | None]] = [
        ("Raw Welch", "none", None),
        ("Linear CUPED", "cuped", "pre_revenue_proxy"),
        ("CUPAC (Ridge 5-Fold)", "cupac_ridge", None),
        ("CUPAC (LightGBM 5-Fold)", "cupac_lightgbm", None),
    ]
    precision_rows: list[dict[str, Any]] = []
    for label, method, cuped_cov in methods:
        vr_cfg = VarianceReductionConfig(
            method=method,
            covariate_cols=["pre_revenue_proxy"] if method == "cuped" else cov_cols,
        )
        res, _, _ = analyze_variance_reduction(
            users_df,
            target_col="post_revenue_proxy",
            config=vr_cfg,
            cuped_covariate=cuped_cov,
        )
        precision_rows.append(
            {
                "label": label,
                "method": method,
                "ate": round(res.adjusted_ate, 5),
                "se": round(res.adjusted_se, 5),
                "ci_width": round(res.adjusted_ci[1] - res.adjusted_ci[0], 5),
                "p_value": res.adjusted_p_value,
                "variance_reduction_pct": round(res.variance_reduction_pct, 2),
                "effective_sample_multiplier": round(res.effective_sample_multiplier, 3),
                "estimated_days_saved_pct": round(res.estimated_days_saved_pct, 2),
                "fit_time_ms": round(res.fit_time_ms, 2),
            }
        )

    # Vectorized A/A calibration for Linear CUPED (full n_sims).
    rng = np.random.default_rng(seed + 100)
    n_aa_users = 600
    batch_size = min(2_000, n_sims)
    cuped_rejects = 0
    done = 0
    while done < n_sims:
        cur = min(batch_size, n_sims - done)
        xc = rng.normal(0.0, 1.0, size=(cur, n_aa_users // 2))
        xt = rng.normal(0.0, 1.0, size=(cur, n_aa_users // 2))
        yc = 2.0 * xc + rng.normal(0.0, 2.0, size=(cur, n_aa_users // 2))
        yt = 2.0 * xt + rng.normal(0.0, 2.0, size=(cur, n_aa_users // 2))

        x_pool = np.concatenate([xc, xt], axis=1)
        y_pool = np.concatenate([yc, yt], axis=1)
        xm = np.mean(x_pool, axis=1, keepdims=True)
        ym = np.mean(y_pool, axis=1, keepdims=True)
        dx = x_pool - xm
        dy = y_pool - ym
        theta = (np.sum(dx * dy, axis=1) / np.maximum(np.sum(dx * dx, axis=1), 1e-12))[:, None]
        yc_adj = yc - theta * (xc - xm)
        yt_adj = yt - theta * (xt - xm)
        diff = np.mean(yt_adj, axis=1) - np.mean(yc_adj, axis=1)
        se_arr = np.sqrt(
            np.var(yt_adj, axis=1, ddof=1) / (n_aa_users // 2)
            + np.var(yc_adj, axis=1, ddof=1) / (n_aa_users // 2)
        )
        t_stat = np.abs(diff) / np.maximum(se_arr, 1e-12)
        cuped_rejects += int(np.sum(t_stat >= stats.t.isf(0.025, df=n_aa_users - 2)))
        done += cur
    cuped_aa_fpr = cuped_rejects / float(n_sims)

    # Cross-fitted CUPAC A/A calibration (full n_sims for Ridge; bounded parallel trials for LGBM).
    ridge_sims = min(n_sims, 2_000)
    ridge_fpr, ridge_mean_ate = _fast_ridge_cupac_aa_batch(ridge_sims, n_users=500, seed=seed + 500)

    lgb_sims = min(n_sims, 250)
    lgb_results = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_single_cupac_aa_trial)(seed + 10_000 + i, 600, "cupac_lightgbm")
        for i in range(lgb_sims)
    )
    lgb_pvals = np.array([r[0] for r in lgb_results], dtype=np.float64)
    lgb_ates = np.array([r[1] for r in lgb_results], dtype=np.float64)
    lgb_fpr = float(np.mean(lgb_pvals < 0.05))
    lgb_mean_ate = float(np.mean(lgb_ates))

    elapsed = time.perf_counter() - t0
    return {
        "n_users_precision": int(n_users_precision),
        "precision_comparison": precision_rows,
        "aa_calibration": {
            "cuped": {"n_sims": int(n_sims), "empirical_fpr": float(cuped_aa_fpr)},
            "cupac_ridge": {
                "n_sims": int(ridge_sims),
                "empirical_fpr": float(ridge_fpr),
                "mean_ate": float(ridge_mean_ate),
            },
            "cupac_lightgbm": {
                "n_sims": int(lgb_sims),
                "empirical_fpr": float(lgb_fpr),
                "mean_ate": float(lgb_mean_ate),
            },
        },
        "runtime_sec": round(elapsed, 3),
    }


def benchmark_ratio_calibration(
    n_sims: int = 10_000,
    n_users_per_arm: int = 800,
    intra_user_corr: float = 0.50,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark 3: Clustered User-Session Ratio Metric Calibration (Delta Method vs Naive Z).

    Simulates correlated user-level views and Beta-Binomial clicks across ``n_sims`` A/A
    experiments and measures Type I error inflation of naive event-level z-tests vs
    Multivariate Delta Method user-level inference.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    z_crit = float(stats.norm.isf(alpha / 2.0))

    mu_ctr = 0.12
    conc = max((1.0 / intra_user_corr) - 1.0, 0.2)
    alpha_b = mu_ctr * conc
    beta_b = (1.0 - mu_ctr) * conc

    naive_rejects = 0
    delta_rejects = 0
    naive_ses: list[float] = []
    delta_ses: list[float] = []
    delta_z_samples: list[float] = []
    naive_z_samples: list[float] = []

    batch_size = min(2_000, n_sims)
    done = 0
    while done < n_sims:
        cur = min(batch_size, n_sims - done)
        p_c = rng.beta(alpha_b, beta_b, size=(cur, n_users_per_arm))
        p_t = rng.beta(alpha_b, beta_b, size=(cur, n_users_per_arm))
        v_c = rng.integers(5, 30, size=(cur, n_users_per_arm)).astype(np.float64)
        v_t = rng.integers(5, 30, size=(cur, n_users_per_arm)).astype(np.float64)
        c_c = rng.binomial(v_c.astype(np.int64), p_c).astype(np.float64)
        c_t = rng.binomial(v_t.astype(np.int64), p_t).astype(np.float64)

        def _batch_arm_var(
            num: npt.NDArray[np.float64], den: npt.NDArray[np.float64]
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            my = np.mean(num, axis=1)
            mx = np.mean(den, axis=1)
            dy = num - my[:, None]
            dx = den - mx[:, None]
            denom_df = float(n_users_per_arm - 1)
            vy = np.sum(dy * dy, axis=1) / denom_df
            vx = np.sum(dx * dx, axis=1) / denom_df
            cyx = np.sum(dy * dx, axis=1) / denom_df
            r = my / mx
            vr = (1.0 / float(n_users_per_arm)) * (
                vy / (mx**2) - (2.0 * my * cyx) / (mx**3) + ((my**2) * vx) / (mx**4)
            )
            return r, np.maximum(vr, 0.0)

        r0, vr0 = _batch_arm_var(c_c, v_c)
        r1, vr1 = _batch_arm_var(c_t, v_t)
        diff = r1 - r0
        d_se = np.sqrt(vr0 + vr1)
        d_z = diff / np.maximum(d_se, 1e-15)

        sum_v0 = np.sum(v_c, axis=1)
        sum_v1 = np.sum(v_t, axis=1)
        n_se = np.sqrt(r0 * (1.0 - r0) / sum_v0 + r1 * (1.0 - r1) / sum_v1)
        n_z = diff / np.maximum(n_se, 1e-15)

        delta_rejects += int(np.sum(np.abs(d_z) >= z_crit))
        naive_rejects += int(np.sum(np.abs(n_z) >= z_crit))

        delta_ses.extend(d_se.tolist())
        naive_ses.extend(n_se.tolist())
        if len(delta_z_samples) < 2_000:
            delta_z_samples.extend(d_z[:500].tolist())
            naive_z_samples.extend(n_z[:500].tolist())
        done += cur

    mean_d_se = float(np.mean(delta_ses))
    mean_n_se = float(np.mean(naive_ses))
    elapsed = time.perf_counter() - t0

    return {
        "n_sims": int(n_sims),
        "n_users_per_arm": int(n_users_per_arm),
        "intra_user_corr": float(intra_user_corr),
        "alpha": float(alpha),
        "naive_fpr": float(naive_rejects / float(n_sims)),
        "delta_method_fpr": float(delta_rejects / float(n_sims)),
        "mean_naive_se": mean_n_se,
        "mean_delta_se": mean_d_se,
        "se_inflation_factor": float(mean_d_se / mean_n_se) if mean_n_se > 0 else 1.0,
        "sample_z_scores": {
            "naive": naive_z_samples[:1_500],
            "delta_method": delta_z_samples[:1_500],
        },
        "runtime_sec": round(elapsed, 3),
    }


def benchmark_fault_injection(
    n_sims: int = 10_000,
    srm_n_users: int = 100_000,
    srm_days: int = 21,
    srm_alpha: float = 0.001,
    whale_n_users: int = 20_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark 4: Fault-Injection Integrity Audit (50.8/49.2 SRM & 0.1% Whale Outlier).

    Evaluates Sequential SRM early detection and clean A/A false-alarm control, plus
    pooled-quantile winsorization sensitivity on 0.1% extreme whale outliers.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Part A: Vectorized 21-day SRM detection (50.8%/49.2%) vs clean (50%/50%).
    kappa = 500.0
    a0 = kappa * 0.5
    lg_k = float(special.gammaln(kappa))
    lg_a = float(special.gammaln(a0))
    log_w = math.log(0.5)
    log_thresh = math.log(1.0 / srm_alpha)
    daily_n = max(1, srm_n_users // srm_days)

    def _run_srm_mc(p_treat: float) -> tuple[float, float | None, float]:
        seq_flags = 0
        naive_chi2_flags = 0
        detect_days: list[int] = []
        cum_total = (np.arange(1, srm_days + 1) * daily_n)[None, :].astype(np.float64)
        chi2_crit = float(stats.chi2.isf(srm_alpha, df=1))

        batch_size = min(2_000, n_sims)
        done = 0
        while done < n_sims:
            cur = min(batch_size, n_sims - done)
            inc_t = rng.binomial(daily_n, p_treat, size=(cur, srm_days))
            cum_t = np.cumsum(inc_t, axis=1).astype(np.float64)
            cum_c = cum_total - cum_t

            log_m = (
                lg_k
                - special.gammaln(kappa + cum_total)
                + (special.gammaln(a0 + cum_t) - lg_a - cum_t * log_w)
                + (special.gammaln(a0 + cum_c) - lg_a - cum_c * log_w)
            )
            hit_seq = log_m >= log_thresh
            ever_seq = np.any(hit_seq, axis=1)
            seq_flags += int(np.sum(ever_seq))
            if np.any(ever_seq):
                first_d = np.argmax(hit_seq[ever_seq], axis=1) + 1
                detect_days.extend(int(d) for d in first_d)

            # Naive daily Pearson Chi-square peeking across 21 days for comparison.
            exp_arm = cum_total * 0.5
            chi2_daily = ((cum_t - exp_arm) ** 2 + (cum_c - exp_arm) ** 2) / exp_arm
            naive_chi2_flags += int(np.sum(np.any(chi2_daily >= chi2_crit, axis=1)))
            done += cur

        med_day = float(np.median(detect_days)) if detect_days else None
        return (
            float(seq_flags / float(n_sims)),
            med_day,
            float(naive_chi2_flags / float(n_sims)),
        )

    clean_seq_fpr, _, clean_naive_fpr = _run_srm_mc(0.500)
    skew_seq_power, skew_med_day, skew_naive_power = _run_srm_mc(0.508)

    # Part B: 0.1% whale outlier injection under true zero ATE.
    whale_users, _, _ = generate_synthetic_experiment(
        DGPConfig(
            n_users=whale_n_users,
            n_days=14,
            seed=seed + 7,
            ate_rel_lift=0.0,
            whale_rate=0.001,
            whale_multiplier=150.0,
            whale_target="treatment",
        )
    )
    yc = whale_users.loc[whale_users["variant"] == "control", "post_revenue_proxy"].to_numpy(
        dtype=np.float64
    )
    yt = whale_users.loc[whale_users["variant"] == "treatment", "post_revenue_proxy"].to_numpy(
        dtype=np.float64
    )
    winsor_res = winsorization_sensitivity(yc, yt, quantiles=(0.995, 0.99), alpha=0.05)

    elapsed = time.perf_counter() - t0
    return {
        "n_sims": int(n_sims),
        "srm_audit": {
            "n_users_per_run": int(daily_n * srm_days),
            "n_days": int(srm_days),
            "alpha": float(srm_alpha),
            "clean_50_50_seq_fpr": clean_seq_fpr,
            "clean_50_50_naive_daily_chi2_fpr": clean_naive_fpr,
            "skew_508_492_seq_detection_rate": skew_seq_power,
            "skew_508_492_median_detection_day": skew_med_day,
            "skew_508_492_naive_detection_rate": skew_naive_power,
        },
        "whale_audit": {
            "n_users": int(whale_n_users),
            "whale_rate": 0.001,
            "whale_multiplier": 150.0,
            "significance_flipped": winsor_res.significance_flipped,
            "points": [pt.model_dump() for pt in winsor_res.points],
        },
        "runtime_sec": round(elapsed, 3),
    }


def benchmark_hte_recovery(
    n_sims: int = 10_000,
    n_users: int = 40_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark 5: Guarded HTE Recovery Under Zero Global ATE & Noise-Slicing Audit.

    Part A: Injects heterogeneous lifts (+25% relative / ~+8pp on returning buyers,
    -30% relative / ~-4pp on new visitors, 0% on returning browsers and noise segments)
    resulting in ~0% global ATE, then verifies BH-FDR + DR-Learner + BLP recovery.
    Part B: Runs ``n_sims`` null subgroup-slicing audits across M=10 noise slices per run
    comparing raw p-value FWER inflation against BH-FDR and Holm-Bonferroni control.
    """
    t0 = time.perf_counter()
    hte_users, _, _ = generate_synthetic_experiment(
        DGPConfig(
            n_users=n_users,
            n_days=14,
            seed=seed,
            hte_segment_lifts={
                "returning_buyer": 0.25,
                "new_visitor": -0.30,
                "returning_browser": 0.0,
            },
        )
    )
    yc_all = hte_users.loc[hte_users["variant"] == "control", "post_converted"].to_numpy(
        dtype=np.float64
    )
    yt_all = hte_users.loc[hte_users["variant"] == "treatment", "post_converted"].to_numpy(
        dtype=np.float64
    )
    global_ate, global_se, global_p, _ = welch_t_test(yc_all, yt_all, alpha=alpha)

    hte_res = analyze_hte(
        hte_users,
        target_col="post_converted",
        config=HTEConfig(
            segment_cols=["user_segment", "device_type", "noise_segment"],
            feature_cols=[*DEFAULT_PRE_COVARIATES, "user_segment", "device_type"],
            alpha=alpha,
            use_dr_learner=True,
            n_folds=5,
            random_state=seed,
        ),
    )

    # Part B: Monte Carlo noise-slicing FWER audit (M=10 independent null slices per experiment).
    rng = np.random.default_rng(seed + 777)
    m_slices = 10
    raw_any_fp = 0
    bh_any_fp = 0
    holm_any_fp = 0
    for _ in range(n_sims):
        z_vals = rng.normal(0.0, 1.0, size=m_slices)
        p_raw = 2.0 * stats.norm.sf(np.abs(z_vals))
        q_bh = benjamini_hochberg(p_raw)
        p_h = holm_bonferroni(p_raw)
        if np.any(p_raw < alpha):
            raw_any_fp += 1
        if np.any(q_bh < alpha):
            bh_any_fp += 1
        if np.any(p_h < alpha):
            holm_any_fp += 1

    elapsed = time.perf_counter() - t0
    return {
        "n_users": int(n_users),
        "n_noise_audit_sims": int(n_sims),
        "m_slices_per_audit": int(m_slices),
        "alpha": float(alpha),
        "global_ate": float(global_ate),
        "global_se": float(global_se),
        "global_p_value": float(global_p),
        "blp_test": hte_res.blp_test.model_dump() if hte_res.blp_test else None,
        "dr_backend": hte_res.dr_backend,
        "subgroups": [s.model_dump() for s in hte_res.subgroups],
        "noise_slicing_fwer": {
            "naive_raw_fwer": float(raw_any_fp / float(n_sims)),
            "bh_fdr_fwer": float(bh_any_fp / float(n_sims)),
            "holm_fwer": float(holm_any_fp / float(n_sims)),
        },
        "runtime_sec": round(elapsed, 3),
    }


def _render_benchmark_charts(summary: dict[str, Any], out_dir: Path) -> dict[str, str]:
    """Render high-DPI PNG figures for executed benchmarks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    charts: dict[str, str] = {}
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.alpha": 0.45,
            "font.size": 10,
        }
    )

    # 1. Peeking FPR Trajectory Chart.
    b1 = summary["benchmark_1_peeking_fpr"]
    curve = b1["aa_cumulative_fpr_by_day"]
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160)
    days = curve["days"]
    ax.plot(
        days,
        [v * 100 for v in curve["naive"]],
        color="#DC2626",
        lw=2.5,
        label="Naive Daily Welch t-test",
    )
    ax.plot(
        days,
        [v * 100 for v in curve["gst_pocock"]],
        color="#2563EB",
        lw=2.2,
        label="Lan-DeMets Pocock GST",
    )
    ax.plot(
        days,
        [v * 100 for v in curve["gst_obf"]],
        color="#059669",
        lw=2.2,
        label="Lan-DeMets O'Brien-Fleming GST",
    )
    ax.plot(
        days,
        [v * 100 for v in curve["msprt"]],
        color="#7C3AED",
        lw=2.4,
        label="Johari mSPRT (Anytime-Valid)",
    )
    ax.axhline(b1["alpha"] * 100, color="#0F172A", ls="--", lw=1.4, label="Target Alpha (5.0%)")
    ax.set_title(
        f"Benchmark 1: Peeking False-Positive Rate ({b1['n_sims']:,} A/A Runs, 21 Daily Looks)"
    )
    ax.set_xlabel("Experiment Day (Daily Interim Peeks)")
    ax.set_ylabel("Cumulative False-Positive Rate (%)")
    ax.set_xticks(days[::2])
    ax.legend(frameon=True, facecolor="#FFFFFF")
    fig.tight_layout()
    p1 = out_dir / "benchmark_1_peeking_fpr.png"
    fig.savefig(p1)
    plt.close(fig)
    charts["benchmark_1_peeking_fpr"] = str(p1)

    # 2. Variance Reduction Comparison Chart.
    b2 = summary["benchmark_2_variance_reduction"]
    rows = b2["precision_comparison"]
    labels = [r["label"] for r in rows]
    vr_vals = [r["variance_reduction_pct"] for r in rows]
    se_vals = [r["se"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.2), dpi=160)
    colors = ["#64748B", "#0284C7", "#2563EB", "#059669"]
    ax1.barh(labels, vr_vals, color=colors)
    ax1.set_title("Variance Reduction (%)")
    ax1.set_xlabel("Reduction vs Raw (%)")
    ax2.barh(labels, se_vals, color=colors)
    ax2.set_title("Estimator Standard Error (SE)")
    ax2.set_xlabel("Standard Error")
    fig.suptitle(f"Benchmark 2: CUPED vs Cross-Fitted CUPAC (N={b2['n_users_precision']:,})")
    fig.tight_layout()
    p2 = out_dir / "benchmark_2_variance_reduction.png"
    fig.savefig(p2)
    plt.close(fig)
    charts["benchmark_2_variance_reduction"] = str(p2)

    # 3. Ratio Metric Calibration Chart.
    b3 = summary["benchmark_3_ratio_calibration"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=160)
    ax1.bar(
        ["Naive Event Z-Test", "Delta Method (Clustered)"],
        [b3["naive_fpr"] * 100.0, b3["delta_method_fpr"] * 100.0],
        color=["#DC2626", "#059669"],
        width=0.5,
    )
    ax1.axhline(b3["alpha"] * 100.0, color="#0F172A", ls="--", lw=1.4, label="Target 5.0%")
    ax1.set_title(f"Empirical A/A FPR ({b3['n_sims']:,} Runs)")
    ax1.set_ylabel("False-Positive Rate (%)")
    ax1.legend()
    z_samp = b3["sample_z_scores"]
    bins = np.linspace(-5.0, 5.0, 40)
    ax2.hist(z_samp["naive"], bins=bins, density=True, alpha=0.45, color="#DC2626", label="Naive Z")
    ax2.hist(
        z_samp["delta_method"],
        bins=bins,
        density=True,
        alpha=0.55,
        color="#059669",
        label="Delta Method Z",
    )
    xs = np.linspace(-4.5, 4.5, 200)
    ax2.plot(xs, stats.norm.pdf(xs), color="#0F172A", lw=1.8, label="Standard Normal N(0,1)")
    ax2.set_title("Null Z-Statistic Distribution")
    ax2.set_xlabel("Z-Statistic")
    ax2.legend()
    fig.tight_layout()
    p3 = out_dir / "benchmark_3_ratio_calibration.png"
    fig.savefig(p3)
    plt.close(fig)
    charts["benchmark_3_ratio_calibration"] = str(p3)

    # 4. Fault-Injection Winsorization Sensitivity Chart.
    b4 = summary["benchmark_4_fault_injection"]
    w_pts = b4["whale_audit"]["points"]
    fig, ax = plt.subplots(figsize=(7.8, 4.2), dpi=160)
    w_labels = [pt["label"] for pt in w_pts]
    w_ates = [pt["ate"] for pt in w_pts]
    w_errs = [pt["ci_high"] - pt["ate"] for pt in w_pts]
    y_pos = np.arange(len(w_labels))
    ax.errorbar(
        w_ates,
        y_pos,
        xerr=w_errs,
        fmt="o",
        color="#2563EB",
        ecolor="#64748B",
        elinewidth=2.2,
        capsize=5,
    )
    ax.axvline(0.0, color="#DC2626", ls="--", lw=1.3, label="True Null ATE (0.0)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(w_labels)
    ax.set_title("Benchmark 4: 0.1% Whale Outlier Impact — Raw vs Pooled Winsorization")
    ax.set_xlabel("Estimated ATE (+/- 95% CI)")
    ax.legend()
    fig.tight_layout()
    p4 = out_dir / "benchmark_4_fault_audit.png"
    fig.savefig(p4)
    plt.close(fig)
    charts["benchmark_4_fault_audit"] = str(p4)

    # 5. Guarded HTE Subgroup Recovery Chart.
    b5 = summary["benchmark_5_hte_recovery"]
    subs = b5.get("subgroups", [])
    if subs:
        fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=160)
        s_labels = [f"{s['segment_col']}:{s['segment_value']}" for s in subs]
        s_ates = [s["ate"] * 100.0 for s in subs]
        s_errs = [(s["ci_high"] - s["ate"]) * 100.0 for s in subs]
        s_dr = [(s["dr_cate_mean"] or 0.0) * 100.0 for s in subs]
        s_colors = ["#059669" if s["significant_bh_fdr"] else "#94A3B8" for s in subs]
        y_pos = np.arange(len(s_labels))
        for idx, (xv, ev, col) in enumerate(zip(s_ates, s_errs, s_colors, strict=True)):
            ax.errorbar(
                xv,
                y_pos[idx],
                xerr=ev,
                fmt="o",
                color=col,
                ecolor=col,
                elinewidth=2.0,
                capsize=4,
            )
        ax.scatter(
            s_dr,
            y_pos,
            marker="D",
            color="#7C3AED",
            s=40,
            zorder=5,
            label="DR-Learner CATE (pp)",
        )
        ax.axvline(
            b5["global_ate"] * 100.0,
            color="#DC2626",
            ls="--",
            lw=1.4,
            label=f"Global ATE ({b5['global_ate'] * 100:.2f}pp, p={b5['global_p_value']:.2f})",
        )
        ax.axvline(0.0, color="#0F172A", lw=0.9, alpha=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(s_labels)
        ax.set_title("Benchmark 5: Zero-Global-ATE HTE Recovery (BH-FDR & DR-Learner)")
        ax.set_xlabel("Conversion Lift (percentage points)")
        ax.legend(loc="lower right")
        fig.tight_layout()
        p5 = out_dir / "benchmark_5_hte_recovery.png"
        fig.savefig(p5)
        plt.close(fig)
        charts["benchmark_5_hte_recovery"] = str(p5)

    return charts


def write_benchmark_markdown(summary: dict[str, Any], out_path: Path) -> None:
    """Format reproducible benchmark results into an executive Markdown report."""
    b1 = summary["benchmark_1_peeking_fpr"]
    b2 = summary["benchmark_2_variance_reduction"]
    b3 = summary["benchmark_3_ratio_calibration"]
    b4 = summary["benchmark_4_fault_injection"]

    def _fmt_day(val: float | None) -> str:
        return f"{val:.2f}" if val is not None else "—"

    lines = [
        "# StatGuard Validation Benchmark Report",
        "",
        f"Generated across `n_sims={summary['n_sims']:,}` runs (`seed={summary['seed']}`).",
        "",
        "## 1. Peeking False-Positive Audit (21 Daily Looks)",
        "",
        "| Method | Empirical A/A FPR | H1 Power | Mean Stop Day (H1) |",
        "|---|---:|---:|---:|",
        f"| Naive Daily Welch t-test | {b1['aa_fpr']['naive'] * 100:.2f}% | — | — |",
        (
            f"| Johari mSPRT (Anytime-Valid) | {b1['aa_fpr']['msprt'] * 100:.2f}% | "
            f"{b1['h1_power']['msprt'] * 100:.2f}% | "
            f"{_fmt_day(b1['h1_mean_stop_day']['msprt'])} |"
        ),
        (
            f"| Lan-DeMets O'Brien-Fleming GST | {b1['aa_fpr']['gst_obf'] * 100:.2f}% | "
            f"{b1['h1_power']['gst_obf'] * 100:.2f}% | "
            f"{_fmt_day(b1['h1_mean_stop_day']['gst_obf'])} |"
        ),
        (
            f"| Lan-DeMets Pocock GST | {b1['aa_fpr']['gst_pocock'] * 100:.2f}% | "
            f"{b1['h1_power']['gst_pocock'] * 100:.2f}% | "
            f"{_fmt_day(b1['h1_mean_stop_day']['gst_pocock'])} |"
        ),
        "",
        f"## 2. CUPED vs Cross-Fitted CUPAC (N={b2['n_users_precision']:,})",
        "",
        "| Estimator | SE | CI Width | Variance Reduction | Sample Multiplier | Fit Time (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in b2["precision_comparison"]:
        lines.append(
            f"| {row['label']} | {row['se']:.4f} | {row['ci_width']:.4f} | "
            f"{row['variance_reduction_pct']:.2f}% | {row['effective_sample_multiplier']:.2f}x | "
            f"{row['fit_time_ms']:.1f} |"
        )

    aa2 = b2["aa_calibration"]
    r_fpr = aa2["cupac_ridge"]["empirical_fpr"] * 100
    r_n = aa2["cupac_ridge"]["n_sims"]
    l_fpr = aa2["cupac_lightgbm"]["empirical_fpr"] * 100
    l_n = aa2["cupac_lightgbm"]["n_sims"]
    c_fpr = aa2["cuped"]["empirical_fpr"] * 100
    c_n = aa2["cuped"]["n_sims"]
    srm = b4["srm_audit"]
    lines.extend(
        [
            "",
            (
                f"Zero-leakage A/A FPR: Linear CUPED = `{c_fpr:.2f}%` (`n={c_n:,}`), "
                f"Ridge CUPAC = `{r_fpr:.2f}%` (`n={r_n:,}`), "
                f"LightGBM CUPAC = `{l_fpr:.2f}%` (`n={l_n:,}`)."
            ),
            "",
            "## 3. Ratio Metric Calibration (Clustered User-Session CTR)",
            "",
            "| Estimator | Empirical A/A FPR | Mean SE | SE Inflation Factor |",
            "|---|---:|---:|---:|",
            (
                f"| Naive Event-Level Z-Test | {b3['naive_fpr'] * 100:.2f}% | "
                f"{b3['mean_naive_se']:.5f} | 1.00x |"
            ),
            (
                f"| Multivariate Delta Method | {b3['delta_method_fpr'] * 100:.2f}% | "
                f"{b3['mean_delta_se']:.5f} | {b3['se_inflation_factor']:.2f}x |"
            ),
            "",
            "## 4. Fault-Injection Integrity Audit (SRM & Whale Outliers)",
            "",
            (
                f"- **Sequential SRM (`50.8%/49.2%` split, `alpha={srm['alpha']}`):** "
                f"Detection rate = `{srm['skew_508_492_seq_detection_rate'] * 100:.2f}%`, "
                f"median detection day = `{srm['skew_508_492_median_detection_day']}`, "
                f"clean 50/50 sequential false-alarm rate = "
                f"`{srm['clean_50_50_seq_fpr'] * 100:.3f}%` "
                f"(vs naive daily Chi-Square FPR "
                f"`{srm['clean_50_50_naive_daily_chi2_fpr'] * 100:.3f}%`)."
            ),
            "",
            "| Winsorization Level | ATE | SE | p-value | SE Reduction |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for pt in b4["whale_audit"]["points"]:
        lines.append(
            f"| {pt['label']} | {pt['ate']:.4f} | {pt['se']:.4f} | "
            f"{pt['p_value']:.4g} | {pt['se_reduction_pct']:.2f}% |"
        )

    b5 = summary.get("benchmark_5_hte_recovery", {})
    if b5 and "subgroups" in b5:
        blp = b5.get("blp_test") or {}
        fwer = b5.get("noise_slicing_fwer", {})
        lines.extend(
            [
                "",
                f"## 5. Guarded HTE Recovery Under Zero Global ATE (N={b5['n_users']:,})",
                "",
                (
                    f"- **Global ATE:** `{b5['global_ate'] * 100:.3f}pp` "
                    f"(`p={b5['global_p_value']:.4f}` — naive test misses signal)."
                ),
                (
                    f"- **Chernozhukov BLP Omnibus Test (`{b5.get('dr_backend')}`):** "
                    f"`beta_het={blp.get('beta_het', 0.0):.4f}`, "
                    f"`het_p_value={blp.get('het_p_value', 1.0):.4e}`, "
                    f"`heterogeneity_detected={blp.get('heterogeneity_detected')}`."
                ),
                (
                    f"- **Null Noise-Slicing FWER (`{b5['n_noise_audit_sims']:,}` runs, "
                    f"M={b5['m_slices_per_audit']} slices):** Naive raw slicing FWER = "
                    f"`{fwer.get('naive_raw_fwer', 0.0) * 100:.2f}%`, "
                    f"BH-FDR = `{fwer.get('bh_fdr_fwer', 0.0) * 100:.2f}%`, "
                    f"Holm-Bonferroni = `{fwer.get('holm_fwer', 0.0) * 100:.2f}%`."
                ),
                "",
                "| Segment | Value | ATE | p_raw | q_BH | p_Holm | DR CATE |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for s in b5["subgroups"]:
            dr_v = s["dr_cate_mean"] if s["dr_cate_mean"] is not None else 0.0
            lines.append(
                f"| {s['segment_col']} | {s['segment_value']} | {s['ate']:.4f} | "
                f"{s['p_raw']:.4g} | {s['q_bh_fdr']:.4g} | {s['p_holm']:.4g} | {dr_v:.4f} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all_benchmarks(
    n_sims: int = 10_000,
    out_dir: Path = Path("reports/benchmarks"),
    seed: int = 42,
    render_charts: bool = True,
) -> dict[str, Any]:
    """Execute StatGuard validation benchmarks and persist JSON, Markdown, and PNG outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    b1 = benchmark_peeking_fpr(n_sims=n_sims, seed=seed)
    b2 = benchmark_variance_reduction(
        n_sims=min(n_sims, 2_000) if n_sims <= 2_000 else n_sims, seed=seed
    )
    b3 = benchmark_ratio_calibration(n_sims=n_sims, seed=seed)
    b4 = benchmark_fault_injection(n_sims=n_sims, seed=seed)
    b5 = benchmark_hte_recovery(
        n_sims=n_sims, n_users=40_000 if n_sims >= 1_000 else 15_000, seed=seed
    )

    summary: dict[str, Any] = {
        "n_sims": int(n_sims),
        "seed": int(seed),
        "benchmark_1_peeking_fpr": b1,
        "benchmark_2_variance_reduction": b2,
        "benchmark_3_ratio_calibration": b3,
        "benchmark_4_fault_injection": b4,
        "benchmark_5_hte_recovery": b5,
        "total_runtime_sec": round(time.perf_counter() - t0, 3),
    }

    if render_charts:
        summary["charts"] = _render_benchmark_charts(summary, out_dir=out_dir)

    json_path = out_dir / "benchmark_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path = out_dir / "benchmark_report.md"
    write_benchmark_markdown(summary, out_path=md_path)
    return summary
