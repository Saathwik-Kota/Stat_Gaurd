"""Tests for Johari mSPRT, Lan-DeMets GST boundaries, sequential replay, and benchmarks."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from statguard.core.sequential import (
    compute_gst_boundaries,
    evaluate_sequential_summary_trajectory,
    msprt_step,
    run_sequential_analysis,
)
from statguard.data.dgp import generate_synthetic_experiment
from statguard.schemas import (
    DEFAULT_PRE_COVARIATES,
    DGPConfig,
    SequentialConfig,
    VarianceReductionConfig,
)
from statguard.simulation.benchmarks import run_all_benchmarks


def test_msprt_step_and_trajectory_invariants() -> None:
    # Extreme diff must not overflow float64 exp().
    log_lam, p_inst, hw = msprt_step(diff=50.0, se2=0.01, tau2=0.04, alpha=0.05)
    assert math.isfinite(log_lam)
    assert 0.0 <= p_inst <= 1e-10
    assert hw > 0.0

    # Trajectory monotonicity, burn-in guard, and CS-vs-p-value logical consistency.
    rng = np.random.default_rng(17)
    days = list(range(1, 16))
    n_seq = [10, 20, *[40 * d for d in range(1, 14)]]
    mc_seq: list[float] = []
    mt_seq: list[float] = []
    vc_seq: list[float] = []
    vt_seq: list[float] = []

    c_sum, t_sum = 0.0, 0.0
    prev_n = 0
    for n in n_seq:
        inc = n - prev_n
        c_sum += float(np.sum(rng.normal(0.0, 1.0, size=inc)))
        t_sum += float(np.sum(rng.normal(0.25, 1.0, size=inc)))
        mc_seq.append(c_sum / n)
        mt_seq.append(t_sum / n)
        vc_seq.append(1.0)
        vt_seq.append(1.0)
        prev_n = n

    res = evaluate_sequential_summary_trajectory(
        calendar_days=days,
        n_ctrl_seq=n_seq,
        n_treat_seq=n_seq,
        mean_ctrl_seq=mc_seq,
        mean_treat_seq=mt_seq,
        var_ctrl_seq=vc_seq,
        var_treat_seq=vt_seq,
        method="msprt",
        alpha=0.05,
        min_sample_per_arm=30,
    )

    # First two steps (< 30 per arm) must not cross and keep always_valid_p == 1.0.
    assert res.trajectory[0].always_valid_p == 1.0
    assert res.trajectory[1].always_valid_p == 1.0
    assert res.trajectory[0].crossed is False

    # Always-valid p-value is monotonically non-increasing.
    av_ps = [s.always_valid_p for s in res.trajectory]
    assert all(av_ps[i] <= av_ps[i - 1] + 1e-15 for i in range(1, len(av_ps)))

    # Crossing matches 0 exclusion from running-intersection CS.
    for step in res.trajectory[2:]:
        zero_excluded = step.cs_low > 0.0 or step.cs_high < 0.0
        assert step.crossed == (step.always_valid_p <= 0.05)
        if step.crossed:
            assert zero_excluded


def test_lan_demets_gst_boundaries_and_fpr_control() -> None:
    fracs = np.linspace(0.1, 1.0, 10)
    obf = compute_gst_boundaries(fracs, alpha=0.05, spending="obf")
    poc = compute_gst_boundaries(fracs, alpha=0.05, spending="pocock")

    # OBF critical values strictly decrease across information fractions.
    assert np.all(np.diff(obf) < 0.0)
    assert obf[0] > 4.0
    assert 1.96 <= obf[-1] <= 2.15

    # Pocock boundaries are nearly constant near ~2.4-2.6.
    assert np.all((poc >= 2.3) & (poc <= 2.8))

    # 2,000-run Monte Carlo check of cumulative Type I error across 10 interim looks.
    rng = np.random.default_rng(123)
    n_sims = 2_000
    n_looks = 10
    n_per_look = 150
    inc_c = rng.normal(0.0, 1.0, size=(n_sims, n_looks, n_per_look))
    inc_t = rng.normal(0.0, 1.0, size=(n_sims, n_looks, n_per_look))
    cum_n = np.arange(1, n_looks + 1) * n_per_look
    mc = np.cumsum(inc_c.mean(axis=2), axis=1) / np.arange(1, n_looks + 1)[None, :]
    mt = np.cumsum(inc_t.mean(axis=2), axis=1) / np.arange(1, n_looks + 1)[None, :]
    z_abs = np.abs(mt - mc) / np.sqrt(2.0 / cum_n[None, :])

    obf_fpr = float(np.mean(np.any(z_abs >= obf[None, :], axis=1)))
    poc_fpr = float(np.mean(np.any(z_abs >= poc[None, :], axis=1)))
    assert 0.03 <= obf_fpr <= 0.07
    assert 0.03 <= poc_fpr <= 0.07


def test_sequential_replay_with_cuped_cupac_and_ratio() -> None:
    users_df, daily_df, _ = generate_synthetic_experiment(
        DGPConfig(n_users=4_000, n_days=14, seed=42, ate_rel_lift=0.14)
    )
    vr_none = VarianceReductionConfig(method="none")
    vr_cuped = VarianceReductionConfig(method="cuped", covariate_cols=["pre_revenue_proxy"])
    vr_cupac = VarianceReductionConfig(
        method="cupac_lightgbm",
        covariate_cols=[*DEFAULT_PRE_COVARIATES, "user_segment"],
        n_folds=3,
    )
    seq_cfg = SequentialConfig(method="msprt", alpha=0.05, use_variance_reduction=True)

    res_raw = run_sequential_analysis(
        users_df,
        daily_df,
        daily_metric_col="daily_revenue",
        seq_config=seq_cfg,
        vr_config=vr_none,
    )
    res_cuped = run_sequential_analysis(
        users_df,
        daily_df,
        daily_metric_col="daily_revenue",
        seq_config=seq_cfg,
        vr_config=vr_cuped,
        cuped_covariate="pre_revenue_proxy",
    )
    res_cupac = run_sequential_analysis(
        users_df,
        daily_df,
        daily_metric_col="daily_revenue",
        seq_config=seq_cfg,
        vr_config=vr_cupac,
    )

    assert len(res_raw.trajectory) == 14
    assert res_cupac.significant is True
    assert res_cupac.direction == "positive"

    se_raw = res_raw.trajectory[-1].raw_se
    se_cuped = res_cuped.trajectory[-1].raw_se
    se_cupac = res_cupac.trajectory[-1].raw_se
    assert se_cupac < se_cuped < se_raw

    # With shared mixing_variance tau^2, instantaneous CS half-width shrinks with SE.
    seq_fixed_tau = SequentialConfig(
        method="msprt", alpha=0.05, mixing_variance=1.0, use_variance_reduction=True
    )
    res_raw_t = run_sequential_analysis(
        users_df,
        daily_df,
        daily_metric_col="daily_revenue",
        seq_config=seq_fixed_tau,
        vr_config=vr_none,
    )
    res_cupac_t = run_sequential_analysis(
        users_df,
        daily_df,
        daily_metric_col="daily_revenue",
        seq_config=seq_fixed_tau,
        vr_config=vr_cupac,
    )
    _, _, w_raw = msprt_step(
        res_raw_t.trajectory[-1].estimate, res_raw_t.trajectory[-1].raw_se ** 2, tau2=1.0
    )
    _, _, w_cupac = msprt_step(
        res_cupac_t.trajectory[-1].estimate, res_cupac_t.trajectory[-1].raw_se ** 2, tau2=1.0
    )
    assert w_cupac < w_raw

    # Ratio metric sequential replay (daily_clicks / daily_views) with strong CTR signal.
    u_ratio, d_ratio, _ = generate_synthetic_experiment(
        DGPConfig(n_users=5_000, n_days=14, seed=99, ate_rel_lift=0.25)
    )
    res_ratio = run_sequential_analysis(
        u_ratio,
        d_ratio,
        daily_metric_col="daily_clicks",
        daily_denominator_col="daily_views",
        seq_config=SequentialConfig(method="gst_obf", alpha=0.05, use_variance_reduction=False),
    )
    assert res_ratio.significant is True
    assert res_ratio.direction == "positive"


def test_benchmarks_fast_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "benchmarks"
    summary = run_all_benchmarks(n_sims=120, out_dir=out_dir, seed=42, render_charts=True)

    assert (out_dir / "benchmark_summary.json").exists()
    assert (out_dir / "benchmark_report.md").exists()
    assert (out_dir / "benchmark_1_peeking_fpr.png").exists()
    assert (out_dir / "benchmark_2_variance_reduction.png").exists()
    assert (out_dir / "benchmark_3_ratio_calibration.png").exists()
    assert (out_dir / "benchmark_4_fault_audit.png").exists()
    assert (out_dir / "benchmark_5_hte_recovery.png").exists()

    b1 = summary["benchmark_1_peeking_fpr"]["aa_fpr"]
    assert b1["naive"] > b1["msprt"]
    assert b1["msprt"] <= 0.08

    b3 = summary["benchmark_3_ratio_calibration"]
    assert b3["naive_fpr"] > b3["delta_method_fpr"]
    assert b3["se_inflation_factor"] > 1.4
