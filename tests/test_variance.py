"""Tests for pooled-theta CUPED and K-fold cross-fitted CUPAC variance reduction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from statguard.core.variance import (
    analyze_variance_reduction,
    cross_fit_cupac_predictions,
    cuped_adjust_arrays,
    run_cupac,
    run_cuped,
)
from statguard.data.dgp import generate_synthetic_experiment
from statguard.schemas import DEFAULT_PRE_COVARIATES, DGPConfig, VarianceReductionConfig


def test_cuped_pooled_theta_identity_and_guards() -> None:
    rng = np.random.default_rng(42)
    xc = rng.normal(10.0, 3.0, size=1_400)
    xt = rng.normal(10.0, 3.0, size=600)
    yc = 2.5 * xc + rng.normal(0.0, 2.0, size=1_400)
    yt = 2.5 * xt + 1.5 + rng.normal(0.0, 2.0, size=600)

    res, yc_adj, yt_adj = run_cuped(yc, yt, xc, xt, alpha=0.05)

    # Exact pooled theta identity: Cov(Y_pool, X_pool) / Var(X_pool).
    y_pool = np.concatenate([yc, yt])
    x_pool = np.concatenate([xc, xt])
    cov_mat = np.cov(y_pool, x_pool, ddof=1)
    expected_theta = float(cov_mat[0, 1] / cov_mat[1, 1])
    np.testing.assert_allclose(res.theta, expected_theta, rtol=1e-12, atol=1e-12)

    assert res.variance_reduction_pct > 80.0
    assert res.effective_sample_multiplier > 5.0
    assert res.adjusted_se < res.raw_se * 0.45
    assert abs(res.adjusted_ate - 1.5) < 0.25

    # Zero-variance covariate returns theta=0.0 and raw arrays untouched.
    const_c = np.ones(50, dtype=np.float64)
    const_t = np.ones(50, dtype=np.float64)
    yc_z, yt_z, theta_z = cuped_adjust_arrays(yc[:50], yt[:50], const_c, const_t)
    assert theta_z == 0.0
    np.testing.assert_array_equal(yc_z, yc[:50])
    np.testing.assert_array_equal(yt_z, yt[:50])

    # Unequal split (70/30) A/B unbiasedness check across 300 Monte Carlo replications.
    ates: list[float] = []
    for _ in range(300):
        x0 = rng.normal(0.0, 2.0, size=350)
        x1 = rng.normal(0.0, 2.0, size=150)
        y0 = 3.0 * x0 + rng.normal(0.0, 1.5, size=350)
        y1 = 3.0 * x1 + 2.0 + rng.normal(0.0, 1.5, size=150)
        r_mc, _, _ = run_cuped(y0, y1, x0, x1)
        ates.append(r_mc.adjusted_ate)
    mean_ate = float(np.mean(ates))
    se_mean = float(np.std(ates, ddof=1) / np.sqrt(len(ates)))
    assert abs(mean_ate - 2.0) < 3.5 * se_mean


def test_cupac_rejects_leakage_and_resists_noise_overfitting() -> None:
    rng = np.random.default_rng(99)
    n = 1_200
    noise_cols = [f"pre_noise_{i}" for i in range(20)]
    df = pd.DataFrame({col: rng.normal(size=n) for col in noise_cols})
    df["variant"] = np.where(np.arange(n) % 2 == 0, "treatment", "control")
    df["post_outcome"] = rng.normal(10.0, 3.0, size=n)

    # Must reject post_* or variant columns immediately.
    with pytest.raises(ValueError, match="Data leakage guard"):
        run_cupac(df, target_col="post_outcome", covariate_cols=["pre_noise_0", "post_outcome"])

    with pytest.raises(ValueError, match="Data leakage guard"):
        cross_fit_cupac_predictions(
            df[["pre_noise_0", "variant"]],
            df["post_outcome"].to_numpy(dtype=np.float64),
            (df["variant"] == "treatment").to_numpy(dtype=np.bool_),
        )

    # Pure noise covariates under 5-fold cross-fitting must NOT fabricate false variance reduction.
    res_lgb, _, _ = run_cupac(
        df,
        target_col="post_outcome",
        covariate_cols=noise_cols,
        method="cupac_lightgbm",
        n_folds=5,
        random_state=42,
    )
    assert res_lgb.variance_reduction_pct < 3.0

    # Small minority-arm count (< n_folds) clamps folds safely instead of raising ValueError.
    small_mask = np.zeros(24, dtype=np.bool_)
    small_mask[:3] = True
    oof_small = cross_fit_cupac_predictions(
        df[noise_cols[:3]].iloc[:24],
        df["post_outcome"].to_numpy(dtype=np.float64)[:24],
        small_mask,
        method="cupac_ridge",
        n_folds=5,
        random_state=42,
    )
    assert oof_small.shape == (24,)


def test_cupac_beats_cuped_on_nonlinear_dgp() -> None:
    users_df, _, _ = generate_synthetic_experiment(
        DGPConfig(n_users=8_000, n_days=14, seed=42, pre_post_rho=0.75, ate_rel_lift=0.06)
    )
    cov_cols = [*DEFAULT_PRE_COVARIATES, "user_segment", "device_type"]

    res_none, _, _ = analyze_variance_reduction(
        users_df,
        target_col="post_revenue_proxy",
        config=VarianceReductionConfig(method="none"),
    )
    res_cuped, _, _ = analyze_variance_reduction(
        users_df,
        target_col="post_revenue_proxy",
        config=VarianceReductionConfig(method="cuped", covariate_cols=["pre_revenue_proxy"]),
        cuped_covariate="pre_revenue_proxy",
    )
    res_ridge, _, _ = analyze_variance_reduction(
        users_df,
        target_col="post_revenue_proxy",
        config=VarianceReductionConfig(method="cupac_ridge", covariate_cols=cov_cols),
    )
    res_lgb, _, _ = analyze_variance_reduction(
        users_df,
        target_col="post_revenue_proxy",
        config=VarianceReductionConfig(method="cupac_lightgbm", covariate_cols=cov_cols),
    )

    assert res_none.variance_reduction_pct == 0.0
    assert res_cuped.variance_reduction_pct > 15.0
    assert res_ridge.variance_reduction_pct > res_cuped.variance_reduction_pct
    assert res_lgb.variance_reduction_pct > res_cuped.variance_reduction_pct
    assert res_lgb.adjusted_se < res_cuped.adjusted_se
    assert res_lgb.effective_sample_multiplier > 1.35
    assert res_lgb.fit_time_ms > 0.0


def test_cupac_aa_calibration_zero_leakage() -> None:
    rng = np.random.default_rng(314)

    # 1. Ridge CUPAC: 300 A/A trials with nonlinear features.
    n_ridge = 300
    n_users_r = 600
    ridge_pvals: list[float] = []
    ridge_ates: list[float] = []
    cov_cols = ["pre_x1", "pre_x2", "pre_x3", "pre_x4"]

    for i in range(n_ridge):
        x1 = rng.normal(size=n_users_r)
        x2 = rng.normal(size=n_users_r)
        x3 = rng.normal(size=n_users_r)
        x4 = rng.normal(size=n_users_r)
        y = 2.0 * x1 + 1.5 * np.tanh(x2 * 2.0) + 0.8 * x3 + rng.normal(0.0, 2.0, size=n_users_r)
        df = pd.DataFrame(
            {
                "pre_x1": x1,
                "pre_x2": x2,
                "pre_x3": x3,
                "pre_x4": x4,
                "variant": np.where(rng.random(n_users_r) < 0.5, "treatment", "control"),
                "y": y,
            }
        )
        res, _, _ = run_cupac(
            df,
            target_col="y",
            covariate_cols=cov_cols,
            method="cupac_ridge",
            n_folds=5,
            random_state=i,
        )
        ridge_pvals.append(res.adjusted_p_value)
        ridge_ates.append(res.adjusted_ate)

    ridge_fpr = float(np.mean(np.array(ridge_pvals) < 0.05))
    assert 0.02 <= ridge_fpr <= 0.085
    assert abs(float(np.mean(ridge_ates))) < 3.0 * float(
        np.std(ridge_ates, ddof=1) / np.sqrt(n_ridge)
    )

    # 2. LightGBM CUPAC: 80 A/A trials verifying calibrated FPR and zero bias.
    n_lgb = 80
    n_users_l = 800
    lgb_pvals: list[float] = []
    lgb_ates: list[float] = []
    for i in range(n_lgb):
        x1 = rng.normal(size=n_users_l)
        x2 = rng.normal(size=n_users_l)
        x3 = rng.normal(size=n_users_l)
        x4 = rng.normal(size=n_users_l)
        y = 2.5 * np.tanh(x1 * 1.8) + 1.2 * np.square(x2) + rng.normal(0.0, 2.0, size=n_users_l)
        df = pd.DataFrame(
            {
                "pre_x1": x1,
                "pre_x2": x2,
                "pre_x3": x3,
                "pre_x4": x4,
                "variant": np.where(rng.random(n_users_l) < 0.5, "treatment", "control"),
                "y": y,
            }
        )
        res, _, _ = run_cupac(
            df,
            target_col="y",
            covariate_cols=cov_cols,
            method="cupac_lightgbm",
            n_folds=5,
            random_state=i,
        )
        lgb_pvals.append(res.adjusted_p_value)
        lgb_ates.append(res.adjusted_ate)

    lgb_fpr = float(np.mean(np.array(lgb_pvals) < 0.05))
    assert 0.01 <= lgb_fpr <= 0.11
    assert abs(float(np.mean(lgb_ates))) < 3.0 * float(np.std(lgb_ates, ddof=1) / np.sqrt(n_lgb))
