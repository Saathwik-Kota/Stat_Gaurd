"""Tests for fixed/sequential SRM, SMD covariate balance, winsorization, and Delta Method."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import special

from statguard.core.diagnostics import (
    check_covariate_balance,
    check_srm,
    sequential_srm_monitor,
    winsorization_sensitivity,
)
from statguard.core.variance import _arm_ratio_variance, delta_method_ratio_test
from statguard.data.dgp import generate_synthetic_experiment
from statguard.schemas import DGPConfig


def test_fixed_and_sequential_srm_detection_and_calibration() -> None:
    weights = {"control": 0.5, "treatment": 0.5}

    # Fixed SRM passes on balanced counts and fails on 50.8% / 49.2% over 100k users.
    clean_res = check_srm({"control": 50_020, "treatment": 49_980}, weights, alpha=0.001)
    assert clean_res.passed is True
    assert clean_res.p_value > 0.5

    skew_res = check_srm({"control": 49_200, "treatment": 50_800}, weights, alpha=0.001)
    assert skew_res.passed is False
    assert skew_res.p_value < 1e-5

    # Three-arm unequal split verification.
    tri_res = check_srm(
        {"control": 5_010, "treat_a": 2_990, "treat_b": 2_000},
        {"control": 0.5, "treat_a": 0.3, "treat_b": 0.2},
        alpha=0.001,
    )
    assert tri_res.passed is True

    # Sequential SRM catches 50.8%/49.2% split cleanly on 100k user entry stream.
    rng = np.random.default_rng(42)
    n_total = 100_000
    days = rng.integers(0, 21, size=n_total)
    variants_skew = np.where(rng.random(n_total) < 0.508, "treatment", "control")
    df_skew = pd.DataFrame({"first_exposure_day": days, "variant": variants_skew})
    _, seq_passed, first_day = sequential_srm_monitor(df_skew, weights, alpha=0.001)
    assert seq_passed is False
    assert first_day is not None

    # Clean 50/50 sequential SRM passes across all 21 days.
    variants_clean = np.where(rng.random(n_total) < 0.500, "treatment", "control")
    df_clean = pd.DataFrame({"first_exposure_day": days, "variant": variants_clean})
    traj_clean, clean_seq_passed, clean_flag = sequential_srm_monitor(
        df_clean, weights, alpha=0.001
    )
    assert clean_seq_passed is True
    assert clean_flag is None
    assert len(traj_clean) == 21

    # Vectorized Monte Carlo calibration: Ville's inequality bounds A/A false alarms <= 0.002.
    n_runs = 2_000
    n_steps = 21
    batch_n = 500
    kappa = 500.0
    a0 = kappa * 0.5
    lg_k = float(special.gammaln(kappa))
    lg_a = float(special.gammaln(a0))
    log_w = math.log(0.5)

    daily_treat = rng.binomial(batch_n, 0.5, size=(n_runs, n_steps))
    cum_treat = np.cumsum(daily_treat, axis=1).astype(np.float64)
    cum_total = (np.arange(1, n_steps + 1) * batch_n)[None, :].astype(np.float64)
    cum_ctrl = cum_total - cum_treat

    log_m = (
        lg_k
        - special.gammaln(kappa + cum_total)
        + (special.gammaln(a0 + cum_treat) - lg_a - cum_treat * log_w)
        + (special.gammaln(a0 + cum_ctrl) - lg_a - cum_ctrl * log_w)
    )
    false_alarms = int(np.sum(np.max(log_m, axis=1) > math.log(1.0 / 0.001)))
    assert false_alarms / n_runs <= 0.003


def test_covariate_balance_smd_and_flagging() -> None:
    users_df, _, _ = generate_synthetic_experiment(DGPConfig(n_users=4_000, n_days=7, seed=19))
    covs = ["pre_views", "pre_carts", "pre_transactions", "pre_revenue_proxy"]

    bal_clean = check_covariate_balance(users_df, covs, threshold=0.1)
    assert bal_clean.passed is True
    assert bal_clean.max_abs_smd < 0.1

    # Introduce artificial assignment bias on pre_views -> SMD must exceed 0.1 and flag.
    biased_df = users_df.copy()
    biased_df.loc[biased_df["pre_views"] > 8, "variant"] = "treatment"
    bal_biased = check_covariate_balance(biased_df, covs, threshold=0.1)
    assert bal_biased.passed is False
    assert "pre_views" in bal_biased.flagged_covariates
    assert abs(bal_biased.covariate_smds["pre_views"]) > 0.1


def test_winsorization_sensitivity_under_whale_outliers() -> None:
    rng = np.random.default_rng(202)
    yc = rng.exponential(scale=12.0, size=5_000)
    yt = rng.exponential(scale=12.0, size=5_000)
    # Inject 0.16% extreme whales (8 users) solely into treatment under zero true ATE.
    yt[:8] = 5_000.0

    res = winsorization_sensitivity(yc, yt, quantiles=(0.995, 0.99), alpha=0.05)
    raw_pt = res.points[0]
    p99_pt = res.points[-1]
    assert raw_pt.label == "raw"
    assert p99_pt.label == "p99.0"
    assert raw_pt.ate > 6.0
    assert p99_pt.ate < 1.5
    assert p99_pt.se_reduction_pct > 75.0
    assert res.significance_flipped is True


def test_delta_method_ratio_equivalence_and_clustered_calibration() -> None:
    # 1. Exact equivalence between Delta formula and linearized influence score variance.
    rng = np.random.default_rng(55)
    n = 1_000
    den = rng.integers(1, 25, size=n).astype(np.float64)
    p_u = rng.beta(2.0, 18.0, size=n)
    num = rng.binomial(den.astype(np.int64), p_u).astype(np.float64)

    ratio, var_delta = _arm_ratio_variance(num, den)
    lin_score = (num - ratio * den) / float(np.mean(den))
    var_lin = float(np.var(lin_score, ddof=1)) / float(n)
    np.testing.assert_allclose(var_delta, var_lin, rtol=1e-12, atol=1e-14)

    # 2. Positive clustered CTR lift detection.
    den_t = rng.integers(1, 25, size=n).astype(np.float64)
    p_u_t = np.clip(rng.beta(2.0, 18.0, size=n) * 1.25, 0.0, 0.99)
    num_t = rng.binomial(den_t.astype(np.int64), p_u_t).astype(np.float64)
    pos_res = delta_method_ratio_test(num, den, num_t, den_t, alpha=0.05)
    assert pos_res.diff > 0.01
    assert pos_res.delta_p_value < 0.05
    assert pos_res.se_inflation_factor > 1.3

    # 3. A/A Calibration across 500 clustered experiments:
    #    Naive event-level z-test severely over-rejects; Delta Method stays calibrated near 5%.
    n_sims = 500
    n_users = 800
    naive_rejects = 0
    delta_rejects = 0
    for _ in range(n_sims):
        # High intra-user correlation (ICC ~ 0.5 -> alpha + beta = 1.0) across multiple views.
        p_c = rng.beta(0.12, 0.88, size=n_users)
        p_t = rng.beta(0.12, 0.88, size=n_users)
        v_c = rng.integers(5, 30, size=n_users)
        v_t = rng.integers(5, 30, size=n_users)
        c_c = rng.binomial(v_c, p_c).astype(np.float64)
        c_t = rng.binomial(v_t, p_t).astype(np.float64)
        out = delta_method_ratio_test(c_c, v_c.astype(np.float64), c_t, v_t.astype(np.float64))
        if out.naive_p_value < 0.05:
            naive_rejects += 1
        if out.delta_p_value < 0.05:
            delta_rejects += 1

    naive_fpr = naive_rejects / n_sims
    delta_fpr = delta_rejects / n_sims
    assert naive_fpr > 0.25
    assert 0.02 <= delta_fpr <= 0.08
