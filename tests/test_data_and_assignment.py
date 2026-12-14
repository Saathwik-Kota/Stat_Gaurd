"""Tests for Pydantic schemas, DuckDB ETL, and calibrated synthetic DGP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from scipy import stats

from statguard.core.assignment import (
    assign_binary_variants,
    assign_variants,
    compute_bucket,
    compute_mde,
    estimate_bootstrap_power,
    plan_sample_size,
    verify_salt_orthogonality,
)
from statguard.data.dgp import generate_synthetic_experiment
from statguard.data.loader import (
    prepare_criteo_panel,
    prepare_data,
    prepare_retailrocket_panel,
)
from statguard.schemas import (
    DGPConfig,
    ExperimentConfig,
    HTEConfig,
    MetricSpec,
    VarianceReductionConfig,
    VariantAllocation,
)


def test_schemas_reject_data_leakage_and_invalid_splits() -> None:
    with pytest.raises(ValidationError, match="Data leakage guard"):
        VarianceReductionConfig(covariate_cols=["pre_views", "post_revenue_proxy"])

    with pytest.raises(ValidationError, match="Data leakage guard"):
        HTEConfig(feature_cols=["pre_views", "variant"])

    with pytest.raises(ValidationError, match="Data leakage guard"):
        MetricSpec(
            name="rev",
            column="post_revenue_proxy",
            cuped_covariate="post_views",
        )

    with pytest.raises(ValidationError, match="numerator_col"):
        MetricSpec(name="ctr", column="ctr", metric_type="ratio")

    with pytest.raises(ValidationError, match="sum to 1.0"):
        ExperimentConfig(
            name="bad_split",
            salt="s1",
            variants=[
                VariantAllocation(name="control", weight=0.4),
                VariantAllocation(name="treatment", weight=0.4),
            ],
            primary_metric=MetricSpec(name="conv", column="post_converted"),
        )


def test_dgp_reconciliation_and_correlation() -> None:
    cfg = DGPConfig(n_users=4_000, n_days=14, seed=123, pre_post_rho=0.72)
    users_df, daily_df, summary = generate_synthetic_experiment(cfg)

    assert summary is None
    assert len(users_df) == 4_000
    assert len(daily_df) >= 4_000
    assert set(users_df["variant"].unique()) == {"control", "treatment"}
    assert (daily_df["exposure_day"] >= 0).all()

    # Exact reconciliation between longitudinal daily_df and user-level totals.
    daily_agg = (
        daily_df.groupby("user_id", as_index=False)[
            ["daily_views", "daily_clicks", "daily_transactions", "daily_revenue"]
        ]
        .sum()
        .sort_values("user_id")
        .reset_index(drop=True)
    )
    users_sorted = users_df.sort_values("user_id").reset_index(drop=True)
    np.testing.assert_array_equal(
        users_sorted["post_views"].to_numpy(), daily_agg["daily_views"].to_numpy()
    )
    np.testing.assert_array_equal(
        users_sorted["post_clicks"].to_numpy(), daily_agg["daily_clicks"].to_numpy()
    )
    np.testing.assert_array_equal(
        users_sorted["post_transactions"].to_numpy(), daily_agg["daily_transactions"].to_numpy()
    )
    np.testing.assert_allclose(
        users_sorted["post_revenue_proxy"].to_numpy(),
        daily_agg["daily_revenue"].to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )

    corr_views = float(users_df["pre_views"].corr(users_df["post_views"]))
    corr_rev = float(users_df["pre_revenue_proxy"].corr(users_df["post_revenue_proxy"]))
    assert corr_views > 0.35
    assert corr_rev > 0.30


def test_dgp_fault_novelty_and_hte_injectors() -> None:
    # Whale injector check.
    whale_cfg = DGPConfig(
        n_users=5_000,
        n_days=7,
        seed=7,
        whale_rate=0.01,
        whale_multiplier=150.0,
        whale_target="treatment",
    )
    whale_users, _, _ = generate_synthetic_experiment(whale_cfg)
    treat_max = float(
        whale_users.loc[whale_users["variant"] == "treatment", "post_revenue_proxy"].max()
    )
    ctrl_median = float(
        whale_users.loc[whale_users["variant"] == "control", "post_revenue_proxy"].median()
    )
    assert treat_max > 5_000.0
    assert treat_max > ctrl_median * 100.0

    # Novelty decay check: Day 0 lift clearly exceeds late exposure-day lift.
    nov_cfg = DGPConfig(
        n_users=8_000,
        n_days=14,
        seed=9,
        staggered_entry=False,
        novelty_initial_delta=1.2,
        novelty_decay_lambda=0.45,
    )
    _, nov_daily, _ = generate_synthetic_experiment(nov_cfg)
    d0 = nov_daily[nov_daily["exposure_day"] == 0]
    d10 = nov_daily[nov_daily["exposure_day"] >= 10]
    lift_d0 = float(
        d0.loc[d0["variant"] == "treatment", "daily_converted"].mean()
        - d0.loc[d0["variant"] == "control", "daily_converted"].mean()
    )
    lift_d10 = float(
        d10.loc[d10["variant"] == "treatment", "daily_converted"].mean()
        - d10.loc[d10["variant"] == "control", "daily_converted"].mean()
    )
    assert lift_d0 > lift_d10 + 0.01

    # HTE injector check: positive lift for returning_buyer, negative for new_visitor.
    hte_cfg = DGPConfig(
        n_users=10_000,
        n_days=10,
        seed=11,
        hte_segment_lifts={
            "returning_buyer": 0.45,
            "new_visitor": -0.35,
            "returning_browser": 0.0,
        },
    )
    hte_users, _, _ = generate_synthetic_experiment(hte_cfg)
    buyers = hte_users[hte_users["user_segment"] == "returning_buyer"]
    new_v = hte_users[hte_users["user_segment"] == "new_visitor"]
    buyer_lift = float(
        buyers.loc[buyers["variant"] == "treatment", "post_converted"].mean()
        - buyers.loc[buyers["variant"] == "control", "post_converted"].mean()
    )
    new_lift = float(
        new_v.loc[new_v["variant"] == "treatment", "post_converted"].mean()
        - new_v.loc[new_v["variant"] == "control", "post_converted"].mean()
    )
    assert buyer_lift > 0.02
    assert new_lift < -0.005


def test_duckdb_retailrocket_etl_prevents_temporal_leakage(tmp_path: Path) -> None:
    # Build synthetic Retailrocket events.csv spanning 10 days (days 0..9).
    day_ms = 86_400_000
    base_ts = 1_700_000_000_000
    rows: list[tuple[int, int, str, int, str]] = []

    # User 101: view only in pre-period (day 1), massive transactions ONLY in post-period (day 7).
    rows.append((base_ts + 1 * day_ms, 101, "view", 10, ""))
    for k in range(5):
        rows.append((base_ts + 7 * day_ms + k * 1000, 101, "transaction", 20 + k, f"tx_{k}"))

    # User 102: transaction in pre-period (day 2), view only in post-period (day 8).
    rows.append((base_ts + 2 * day_ms, 102, "transaction", 30, "tx_pre"))
    rows.append((base_ts + 8 * day_ms, 102, "view", 31, ""))

    # User 103: brand-new visitor appearing only in post-period (day 6 & day 9).
    rows.append((base_ts + 6 * day_ms, 103, "view", 40, ""))
    rows.append((base_ts + 9 * day_ms, 103, "addtocart", 40, ""))

    # Boundary anchor event at day 0 and day 10 to pin min_ts/max_ts cleanly -> split_ts at day 5.
    rows.append((base_ts, 104, "view", 50, ""))
    rows.append((base_ts + 10 * day_ms, 104, "view", 51, ""))

    raw_csv = tmp_path / "raw" / "events.csv"
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rows, columns=["timestamp", "visitorid", "event", "itemid", "transactionid"]
    ).to_csv(raw_csv, index=False)

    out_dir = tmp_path / "processed"
    summary = prepare_retailrocket_panel(raw_csv, out_dir=out_dir, salt="rr_test_v1")
    assert summary.source == "retailrocket"
    assert summary.n_users == 4

    users_df = pd.read_parquet(out_dir / "users.parquet").set_index("user_id")
    daily_df = pd.read_parquet(out_dir / "daily_exposure.parquet")

    # User 101 pre_transactions MUST be 0 (post transactions did NOT leak into pre features).
    assert int(users_df.loc["101", "pre_transactions"]) == 0
    assert int(users_df.loc["101", "pre_views"]) == 1
    assert int(users_df.loc["101", "post_transactions"]) == 5
    assert str(users_df.loc["101", "user_segment"]) == "returning_browser"

    # User 102 pre_transactions MUST be 1 and post_transactions MUST be 0.
    assert int(users_df.loc["102", "pre_transactions"]) == 1
    assert int(users_df.loc["102", "post_transactions"]) == 0
    assert str(users_df.loc["102", "user_segment"]) == "returning_buyer"

    # User 103 has zero pre activity and new_visitor label.
    assert int(users_df.loc["103", "pre_views"]) == 0
    assert str(users_df.loc["103", "user_segment"]) == "new_visitor"

    # Deterministic SHA-256 variant consistency across re-runs.
    out_dir_2 = tmp_path / "processed_2"
    prepare_retailrocket_panel(raw_csv, out_dir=out_dir_2, salt="rr_test_v1")
    users_df_2 = pd.read_parquet(out_dir_2 / "users.parquet").set_index("user_id")
    assert users_df.sort_index()["variant"].equals(users_df_2.sort_index()["variant"])

    # Daily panel reconciliation.
    assert (daily_df["exposure_day"] >= 0).all()
    assert int(daily_df.loc[daily_df["user_id"] == "101", "daily_transactions"].sum()) == 5


def test_criteo_etl_and_prepare_data_fallback(tmp_path: Path) -> None:
    # Fallback synthetic path when events.csv is absent.
    raw_dir = tmp_path / "raw_empty"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "proc_syn"
    summary, message = prepare_data(
        raw_dir=raw_dir,
        out_dir=out_dir,
        dgp_config=DGPConfig(n_users=500, n_days=5, seed=3),
    )
    assert summary.source == "synthetic"
    assert summary.n_users == 500
    assert "events.csv" in message
    assert (out_dir / "users.parquet").exists()
    assert (out_dir / "daily_exposure.parquet").exists()

    # Criteo Uplift ingestion check.
    criteo_csv = tmp_path / "criteo-uplift-sample.csv"
    rng = np.random.default_rng(1)
    n = 200
    criteo_input = pd.DataFrame(
        {
            **{f"f{i}": rng.normal(size=n) for i in range(12)},
            "treatment": rng.integers(0, 2, size=n),
            "conversion": rng.binomial(1, 0.05, size=n),
            "visit": rng.binomial(1, 0.15, size=n),
            "exposure": np.ones(n, dtype=int),
        }
    )
    criteo_input.to_csv(criteo_csv, index=False)
    criteo_summary = prepare_criteo_panel(criteo_csv, out_dir=out_dir, sample_rows=100, seed=42)
    assert criteo_summary.source == "criteo"
    assert criteo_summary.n_users == 100
    criteo_out = pd.read_parquet(out_dir / "criteo_users.parquet")
    assert set(criteo_out["variant"].unique()).issubset({"control", "treatment"})


def test_salted_sha256_uniformity_and_orthogonality() -> None:
    user_ids = [f"u_{i}" for i in range(10_000)]
    buckets = np.array(
        [
            compute_bucket(uid, salt_val)
            for uid, salt_val in zip(user_ids, ["exp_a"] * len(user_ids), strict=True)
        ]
    )
    # Decile chi-square goodness-of-fit check for uniform [0, 10000).
    decile_counts, _ = np.histogram(buckets, bins=np.linspace(0, 10_000, 11))
    chi2_res = stats.chisquare(decile_counts)
    assert float(chi2_res.pvalue) > 0.01

    # Partial traffic allocation (60% active across 30/70 split).
    allocs = [
        VariantAllocation(name="control", weight=0.3),
        VariantAllocation(name="treatment", weight=0.7),
    ]
    assigned = assign_variants(
        user_ids, experiment_salt="exp_partial", variants=allocs, traffic_allocation=0.6
    )
    n_none = sum(1 for v in assigned if v is None)
    n_ctrl = sum(1 for v in assigned if v == "control")
    n_treat = sum(1 for v in assigned if v == "treatment")
    assert abs(n_none / len(user_ids) - 0.40) < 0.02
    assert abs(n_ctrl / (n_ctrl + n_treat) - 0.30) < 0.02

    # Concurrent experiment salt orthogonality.
    _, p_ortho = verify_salt_orthogonality(user_ids, salt_a="exp_alpha_1", salt_b="exp_beta_2")
    assert p_ortho > 0.01

    # Binary assignment determinism.
    b1 = assign_binary_variants(user_ids[:100], experiment_salt="bin_salt", treatment_weight=0.5)
    b2 = assign_binary_variants(user_ids[:100], experiment_salt="bin_salt", treatment_weight=0.5)
    assert b1 == b2


def test_power_planner_mde_cuped_and_bootstrap() -> None:
    # Continuous sample size & inverse MDE consistency.
    plan_cont = plan_sample_size(
        "continuous",
        baseline_mean=20.0,
        baseline_std=40.0,
        mde_rel=0.10,
        alpha=0.05,
        power=0.80,
        cuped_rho=0.60,
    )
    assert plan_cont.required_total_n > 6_000
    expected_cuped_n = int(np.ceil(plan_cont.required_total_n * (1.0 - 0.60**2)))
    assert plan_cont.cuped_adjusted_n == expected_cuped_n
    assert abs(plan_cont.sample_savings_pct - 36.0) < 0.5

    mde_raw, mde_cuped = compute_mde(
        plan_cont.required_total_n,
        "continuous",
        baseline_std=40.0,
        alpha=0.05,
        power=0.80,
        cuped_rho=0.60,
    )
    assert abs(mde_raw - plan_cont.mde_abs) < 0.05
    assert abs(mde_cuped - mde_raw * np.sqrt(1.0 - 0.60**2)) < 1e-6

    # Proportion sample size & inverse MDE consistency.
    plan_prop = plan_sample_size(
        "proportion",
        baseline_rate=0.12,
        mde_abs=0.015,
        alpha=0.05,
        power=0.80,
        cuped_rho=0.50,
    )
    mde_p_raw, _ = compute_mde(
        plan_prop.required_total_n,
        "proportion",
        baseline_rate=0.12,
        alpha=0.05,
        power=0.80,
        cuped_rho=0.50,
    )
    assert abs(mde_p_raw - 0.015) < 5e-4

    # Bootstrap power on heavy-tailed correlated data: CUPED beats raw power at same N.
    rng = np.random.default_rng(101)
    x = rng.normal(10.0, 4.0, size=2_000)
    y = 2.0 * x + rng.exponential(scale=3.0, size=2_000)
    raw_pwr, raw_ci = estimate_bootstrap_power(y, total_n=600, mde_abs=1.2, n_bootstrap=400, seed=7)
    cuped_pwr, cuped_ci = estimate_bootstrap_power(
        y, total_n=600, mde_abs=1.2, historical_x=x, n_bootstrap=400, seed=7
    )
    assert raw_ci[0] <= raw_pwr <= raw_ci[1]
    assert cuped_ci[0] <= cuped_pwr <= cuped_ci[1]
    assert cuped_pwr > raw_pwr + 0.15
