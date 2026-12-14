"""Tests for novelty decay tracking, guarded HTE (BH/Holm/DR-Learner/BLP), and decisions."""

from __future__ import annotations

import numpy as np

from statguard.core.decision import evaluate_guardrails, make_decision, run_experiment_audit
from statguard.core.hte import analyze_hte, benjamini_hochberg, holm_bonferroni
from statguard.core.novelty import analyze_novelty
from statguard.core.variance import welch_t_test
from statguard.data.dgp import generate_synthetic_experiment
from statguard.schemas import (
    DEFAULT_PRE_COVARIATES,
    DGPConfig,
    ExperimentConfig,
    GuardrailSpec,
    HTEConfig,
    MetricSpec,
    NoveltyConfig,
    SequentialConfig,
    SequentialResult,
    SequentialStep,
    SRMResult,
    VarianceReductionConfig,
)


def test_novelty_exponential_decay_detection_and_stabilization() -> None:
    # 1. Active unresolved novelty over 10 days -> detected=True, stabilized=False.
    u_active, d_active, _ = generate_synthetic_experiment(
        DGPConfig(
            n_users=10_000,
            n_days=10,
            seed=42,
            staggered_entry=False,
            ate_rel_lift=0.05,
            novelty_initial_delta=1.2,
            novelty_decay_lambda=0.14,
        )
    )
    nov_active = analyze_novelty(
        u_active,
        d_active,
        daily_metric_col="daily_converted",
        config=NoveltyConfig(min_exposure_days=7, stabilization_threshold_ratio=0.15),
    )
    assert nov_active.novelty_detected is True
    assert nov_active.is_stabilized is False
    assert nov_active.early_lift > nov_active.late_lift

    # 2. Moderately fast-decaying novelty over 21 days -> detected=True, stabilized=True by Day 20.
    u_stab, d_stab, _ = generate_synthetic_experiment(
        DGPConfig(
            n_users=10_000,
            n_days=21,
            seed=7,
            staggered_entry=False,
            ate_rel_lift=0.12,
            novelty_initial_delta=1.5,
            novelty_decay_lambda=0.32,
        )
    )
    nov_stab = analyze_novelty(
        u_stab,
        d_stab,
        daily_metric_col="daily_converted",
        config=NoveltyConfig(min_exposure_days=7, stabilization_threshold_ratio=0.15),
    )
    assert nov_stab.novelty_detected is True
    assert nov_stab.is_stabilized is True
    assert nov_stab.remaining_transient_ratio <= 0.15

    # 3. Constant lift without novelty -> novelty_detected=False, is_stabilized=True.
    u_const, d_const, _ = generate_synthetic_experiment(
        DGPConfig(n_users=6_000, n_days=12, seed=3, staggered_entry=False, ate_rel_lift=0.15)
    )
    nov_const = analyze_novelty(u_const, d_const, daily_metric_col="daily_converted")
    assert nov_const.novelty_detected is False
    assert nov_const.is_stabilized is True


def test_multiplicity_and_dr_learner_hte_recovery() -> None:
    p_vals = [0.001, 0.012, 0.04, 0.25, 0.80]
    q_bh = benjamini_hochberg(p_vals)
    p_holm = holm_bonferroni(p_vals)
    # Exact step-up BH: [0.005, 0.03, 0.066667, 0.3125, 0.80].
    np.testing.assert_allclose(q_bh, [0.005, 0.03, 0.04 * 5 / 3, 0.25 * 5 / 4, 0.80], rtol=1e-10)
    # Exact step-down Holm: [0.005, 0.048, 0.12, 0.50, 0.80].
    np.testing.assert_allclose(p_holm, [0.005, 0.048, 0.12, 0.50, 0.80], rtol=1e-10)

    # Null A/A data -> BLP omnibus heterogeneity must NOT fire.
    u_null, _, _ = generate_synthetic_experiment(
        DGPConfig(n_users=6_000, n_days=10, seed=10, ate_rel_lift=0.0)
    )
    res_null = analyze_hte(
        u_null,
        target_col="post_converted",
        config=HTEConfig(
            segment_cols=["user_segment", "noise_segment"],
            feature_cols=[*DEFAULT_PRE_COVARIATES, "user_segment"],
            n_folds=4,
        ),
    )
    assert res_null.blp_test is not None
    assert res_null.blp_test.heterogeneity_detected is False
    assert all(not s.significant_bh_fdr for s in res_null.subgroups)

    # Zero-global-ATE HTE (+25% rel returning_buyer, -30% rel new_visitor, 0% returning_browser).
    u_hte, _, _ = generate_synthetic_experiment(
        DGPConfig(
            n_users=25_000,
            n_days=14,
            seed=42,
            hte_segment_lifts={
                "returning_buyer": 0.25,
                "new_visitor": -0.30,
                "returning_browser": 0.0,
            },
        )
    )
    yc = u_hte.loc[u_hte["variant"] == "control", "post_converted"].to_numpy(dtype=np.float64)
    yt = u_hte.loc[u_hte["variant"] == "treatment", "post_converted"].to_numpy(dtype=np.float64)
    _, _, global_p, _ = welch_t_test(yc, yt)
    assert global_p > 0.05

    res_hte = analyze_hte(
        u_hte,
        target_col="post_converted",
        config=HTEConfig(
            segment_cols=["user_segment", "noise_segment"],
            feature_cols=[*DEFAULT_PRE_COVARIATES, "user_segment", "device_type"],
            n_folds=4,
        ),
    )
    assert res_hte.blp_test is not None
    assert res_hte.blp_test.heterogeneity_detected is True
    assert res_hte.blp_test.beta_het > 0.0

    by_seg = {(s.segment_col, s.segment_value): s for s in res_hte.subgroups}
    buyer = by_seg[("user_segment", "returning_buyer")]
    new_v = by_seg[("user_segment", "new_visitor")]
    assert buyer.significant_bh_fdr is True and buyer.ate > 0.04
    assert new_v.significant_bh_fdr is True and new_v.ate < -0.01
    assert buyer.dr_cate_mean is not None and buyer.dr_cate_mean > 0.02
    assert new_v.dr_cate_mean is not None and new_v.dr_cate_mean < -0.01
    for seg_val in ("seg_a", "seg_b", "seg_c", "seg_d"):
        assert by_seg[("noise_segment", seg_val)].significant_bh_fdr is False


def _base_exp_config(name: str = "test_exp") -> ExperimentConfig:
    return ExperimentConfig(
        name=name,
        salt="test_salt",
        primary_metric=MetricSpec(
            name="rev",
            column="post_revenue_proxy",
            metric_type="continuous",
            cuped_covariate="pre_revenue_proxy",
        ),
        guardrails=[
            GuardrailSpec(
                name="latency",
                column="post_latency_ms",
                direction="higher_is_worse",
                margin=10.0,
                alpha=0.05,
            )
        ],
        variance_reduction=VarianceReductionConfig(
            method="cuped", covariate_cols=["pre_revenue_proxy", "pre_views"]
        ),
        sequential=SequentialConfig(method="msprt", alpha=0.05, use_variance_reduction=True),
        novelty=NoveltyConfig(
            enabled=True, min_exposure_days=7, stabilization_threshold_ratio=0.15
        ),
        hte=HTEConfig(enabled=False),
    )


def test_decision_engine_all_four_outcomes_and_guardrails() -> None:
    # 1. SHIP: positive lift, clean SRM, passing guardrails, stabilized novelty.
    u_ship, d_ship, _ = generate_synthetic_experiment(
        DGPConfig(n_users=5_000, n_days=14, seed=42, ate_rel_lift=0.20)
    )
    rep_ship = run_experiment_audit(_base_exp_config("ship_case"), u_ship, d_ship)
    assert rep_ship.decision == "SHIP"

    # 2. KILL via guardrail non-inferiority violation despite positive primary lift.
    u_lat, d_lat, _ = generate_synthetic_experiment(
        DGPConfig(
            n_users=5_000,
            n_days=14,
            seed=42,
            ate_rel_lift=0.20,
            guardrail_latency_shift_ms=25.0,
        )
    )
    rep_kill_guard = run_experiment_audit(_base_exp_config("kill_guardrail"), u_lat, d_lat)
    assert rep_kill_guard.decision == "KILL"
    assert rep_kill_guard.guardrails[0].passed is False

    # 3. KILL via negative primary lift.
    u_neg, d_neg, _ = generate_synthetic_experiment(
        DGPConfig(n_users=5_000, n_days=14, seed=42, ate_rel_lift=-0.22)
    )
    rep_kill_neg = run_experiment_audit(_base_exp_config("kill_negative"), u_neg, d_neg)
    assert rep_kill_neg.decision == "KILL"

    # 4. INVALID_SRM when traffic split is skewed (53% / 47%).
    u_srm, d_srm, _ = generate_synthetic_experiment(
        DGPConfig(n_users=8_000, n_days=10, seed=42, treatment_prob=0.53, ate_rel_lift=0.15)
    )
    rep_srm = run_experiment_audit(_base_exp_config("srm_case"), u_srm, d_srm)
    assert rep_srm.decision == "INVALID_SRM"

    # 5. HOLD when novelty is active or A/A inconclusive.
    u_aa, d_aa, _ = generate_synthetic_experiment(
        DGPConfig(n_users=3_000, n_days=10, seed=5, ate_rel_lift=0.0)
    )
    rep_hold_aa = run_experiment_audit(_base_exp_config("hold_aa"), u_aa, d_aa)
    assert rep_hold_aa.decision == "HOLD"

    # Unit check on lower_is_worse guardrail & make_decision precedence for active novelty.
    g_res = evaluate_guardrails(
        u_ship,
        [GuardrailSpec(name="views", column="post_views", direction="lower_is_worse", margin=5.0)],
    )
    assert g_res[0].passed is True

    srm_ok = SRMResult(
        observed_counts={"control": 1000, "treatment": 1000},
        expected_counts={"control": 1000.0, "treatment": 1000.0},
        chi2_stat=0.0,
        p_value=1.0,
        alpha=0.001,
        passed=True,
        sequential_passed=True,
    )
    seq_pos = SequentialResult(
        method="msprt",
        alpha=0.05,
        significant=True,
        direction="positive",
        first_crossing_day=5,
        final_estimate=1.5,
        final_ci=(0.5, 2.5),
        final_p_value=0.002,
        trajectory=[
            SequentialStep(
                step=1,
                calendar_day=5,
                n_control=1000,
                n_treatment=1000,
                estimate=1.5,
                raw_se=0.3,
                naive_p_value=0.001,
                naive_ci_low=0.9,
                naive_ci_high=2.1,
                always_valid_p=0.002,
                cs_low=0.5,
                cs_high=2.5,
                crossed=True,
            )
        ],
    )
    nov_hold = analyze_novelty(u_ship, d_ship, daily_metric_col="daily_revenue").model_copy(
        update={"enabled": True, "novelty_detected": True, "is_stabilized": False}
    )
    dec_hold, _, _ = make_decision(
        srm=srm_ok, sequential=seq_pos, guardrails=g_res, novelty=nov_hold
    )
    assert dec_hold == "HOLD"
