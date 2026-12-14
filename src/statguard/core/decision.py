"""Guardrail non-inferiority testing, audit orchestration, and Ship/Hold/Kill decision engine."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from statguard.core.diagnostics import (
    check_covariate_balance,
    check_srm,
    winsorization_sensitivity,
)
from statguard.core.hte import analyze_hte
from statguard.core.novelty import analyze_novelty
from statguard.core.sequential import (
    evaluate_sequential_summary_trajectory,
    run_sequential_analysis,
)
from statguard.core.variance import (
    analyze_variance_reduction,
    delta_method_ratio_test,
    welch_t_test,
)
from statguard.schemas import (
    DecisionReport,
    DecisionStatus,
    ExperimentConfig,
    GuardrailResult,
    GuardrailSpec,
    HTEResult,
    NoveltyResult,
    RatioMetricResult,
    SequentialResult,
    SRMResult,
    VarianceReductionResult,
    WinsorizationSensitivityResult,
)

USER_TO_DAILY_METRIC_MAP: dict[str, tuple[str, bool]] = {
    "post_converted": ("daily_converted", True),
    "post_revenue_proxy": ("daily_revenue", False),
    "post_views": ("daily_views", False),
    "post_clicks": ("daily_clicks", False),
    "post_sessions": ("daily_sessions", False),
    "post_carts": ("daily_carts", False),
    "post_transactions": ("daily_transactions", False),
    "post_latency_ms": ("daily_latency_ms", False),
}


def evaluate_guardrails(
    df: pd.DataFrame,
    guardrails: Sequence[GuardrailSpec],
    *,
    variant_col: str = "variant",
    control_variant: str = "control",
    treatment_variant: str = "treatment",
) -> list[GuardrailResult]:
    """Run one-sided non-inferiority bounds for all configured guardrail metrics.

    - ``lower_is_worse``: passes iff one-sided lower bound (diff - t_{1-a} * SE) > -margin.
    - ``higher_is_worse``: passes iff one-sided upper bound (diff + t_{1-a} * SE) < +margin.
    """
    ctrl_df = df[df[variant_col] == control_variant]
    treat_df = df[df[variant_col] == treatment_variant]
    results: list[GuardrailResult] = []

    for spec in guardrails:
        if spec.column not in df.columns:
            raise KeyError(f"Guardrail metric column '{spec.column}' missing from DataFrame.")
        yc = pd.to_numeric(ctrl_df[spec.column], errors="raise").to_numpy(dtype=np.float64)
        yt = pd.to_numeric(treat_df[spec.column], errors="raise").to_numpy(dtype=np.float64)

        # Two-sided (1 - 2*alpha) bounds match exact one-sided alpha critical bounds.
        diff, se, _, ci_two = welch_t_test(yc, yt, alpha=2.0 * spec.alpha)
        n0, n1 = yc.size, yt.size
        s0 = float(np.var(yc, ddof=1)) / float(n0)
        s1 = float(np.var(yt, ddof=1)) / float(n1)
        denom_df = (s0**2) / float(n0 - 1) + (s1**2) / float(n1 - 1)
        df_w = ((s0 + s1) ** 2) / denom_df if denom_df > 0.0 else float(n0 + n1 - 2)

        if se <= 1e-15:
            if spec.direction == "lower_is_worse":
                passed = diff > -spec.margin
                ni_p = 0.0 if passed else 1.0
            else:
                passed = diff < spec.margin
                ni_p = 0.0 if passed else 1.0
        elif spec.direction == "lower_is_worse":
            t_ni = (diff + spec.margin) / se
            ni_p = float(stats.t.sf(t_ni, df=df_w))
            passed = ci_two[0] > -spec.margin
        else:
            t_ni = (spec.margin - diff) / se
            ni_p = float(stats.t.sf(t_ni, df=df_w))
            passed = ci_two[1] < spec.margin

        results.append(
            GuardrailResult(
                name=spec.name,
                column=spec.column,
                direction=spec.direction,
                margin=float(spec.margin),
                diff=float(diff),
                se=float(se),
                ci_low=float(ci_two[0]),
                ci_high=float(ci_two[1]),
                non_inferiority_p_value=float(ni_p),
                passed=bool(passed),
            )
        )

    return results


def make_decision(
    *,
    srm: SRMResult,
    sequential: SequentialResult,
    guardrails: Sequence[GuardrailResult],
    novelty: NoveltyResult | None = None,
) -> tuple[DecisionStatus, list[str], list[str]]:
    """Apply deterministic launch rules: INVALID_SRM > KILL > HOLD > SHIP."""
    reasons: list[str] = []
    actions: list[str] = []

    if not srm.passed or not srm.sequential_passed:
        if not srm.passed:
            reasons.append(
                f"Fixed Chi-Square SRM check failed (p={srm.p_value:.4e} < {srm.alpha})."
            )
        if not srm.sequential_passed:
            reasons.append(
                f"Sequential SRM martingale flagged imbalance on day {srm.first_flagged_day}."
            )
        actions.append("Halt experiment analysis and audit randomization/logging pipeline.")
        return "INVALID_SRM", reasons, actions

    failed_guardrails = [g for g in guardrails if not g.passed]
    if failed_guardrails:
        for g in failed_guardrails:
            reasons.append(
                f"Guardrail '{g.name}' violated non-inferiority margin {g.margin:.4g} "
                f"(diff={g.diff:.4g}, CI=[{g.ci_low:.4g}, {g.ci_high:.4g}])."
            )
        actions.append(
            "Kill feature rollout immediately and investigate UX/performance regression."
        )
        return "KILL", reasons, actions

    if sequential.significant and sequential.direction == "negative":
        reasons.append(
            f"Primary sequential inference is significantly negative "
            f"(estimate={sequential.final_estimate:.4g}, CI=[{sequential.final_ci[0]:.4g}, "
            f"{sequential.final_ci[1]:.4g}])."
        )
        actions.append("Kill variant; primary KPI degraded beyond statistical noise.")
        return "KILL", reasons, actions

    if novelty is not None and novelty.enabled and not novelty.is_stabilized:
        reasons.append(
            f"Active novelty/primacy decay detected (early={novelty.early_lift:.4g}, "
            f"late={novelty.late_lift:.4g}, "
            f"remaining_ratio={novelty.remaining_transient_ratio:.2f})."
        )
        actions.append(
            "Hold launch and continue exposure tracking until steady-state lift stabilizes."
        )
        return "HOLD", reasons, actions

    if not sequential.significant or sequential.direction != "positive":
        reasons.append(
            f"Primary sequential inference is inconclusive "
            f"(estimate={sequential.final_estimate:.4g}, p={sequential.final_p_value:.4g})."
        )
        actions.append("Hold ship decision; collect more sample or evaluate HTE segment learnings.")
        return "HOLD", reasons, actions

    reasons.append(
        f"SRM & non-inferiority guardrails passed, novelty stabilized, and primary sequential "
        f"({sequential.method}) detected positive lift ({sequential.final_estimate:.4g})."
    )
    actions.append("Approve full rollout (SHIP) and monitor post-launch guardrails.")
    return "SHIP", reasons, actions


def _resolve_daily_column(col: str, daily_df: pd.DataFrame) -> tuple[str, bool]:
    if col in USER_TO_DAILY_METRIC_MAP:
        mapped_col, is_bin = USER_TO_DAILY_METRIC_MAP[col]
        if mapped_col in daily_df.columns:
            return mapped_col, is_bin
    if col in daily_df.columns:
        return col, False
    raise KeyError(f"Cannot map user column '{col}' to daily_df columns {list(daily_df.columns)}.")


def run_experiment_audit(
    config: ExperimentConfig,
    users_df: pd.DataFrame,
    daily_df: pd.DataFrame | None = None,
) -> DecisionReport:
    """Execute full end-to-end StatGuard statistical and causal experiment audit."""
    expected_weights = {v.name: v.weight for v in config.variants}
    obs_counts = {v.name: int((users_df["variant"] == v.name).sum()) for v in config.variants}

    seq_srm_source = users_df if "first_exposure_day" in users_df.columns else daily_df
    srm_res = check_srm(
        obs_counts,
        expected_weights,
        alpha=config.srm_alpha,
        exposure_df=seq_srm_source,
        control_variant=config.control_variant,
        treatment_variant=config.treatment_variant,
    )

    avail_covs = [
        c
        for c in config.variance_reduction.covariate_cols
        if c in users_df.columns and pd.api.types.is_numeric_dtype(users_df[c])
    ]
    balance_res = check_covariate_balance(
        users_df,
        avail_covs,
        control_variant=config.control_variant,
        treatment_variant=config.treatment_variant,
        threshold=config.smd_threshold,
    )

    metric = config.primary_metric
    ctrl_mask = users_df["variant"] == config.control_variant
    treat_mask = users_df["variant"] == config.treatment_variant

    winsor_res: WinsorizationSensitivityResult | None = None
    vr_res: VarianceReductionResult | None = None
    ratio_res: RatioMetricResult | None = None

    if metric.metric_type == "ratio":
        if metric.numerator_col is None or metric.denominator_col is None:
            raise ValueError("Ratio metric requires numerator_col and denominator_col.")
        num_c = pd.to_numeric(
            users_df.loc[ctrl_mask, metric.numerator_col], errors="raise"
        ).to_numpy(dtype=np.float64)
        den_c = pd.to_numeric(
            users_df.loc[ctrl_mask, metric.denominator_col], errors="raise"
        ).to_numpy(dtype=np.float64)
        num_t = pd.to_numeric(
            users_df.loc[treat_mask, metric.numerator_col], errors="raise"
        ).to_numpy(dtype=np.float64)
        den_t = pd.to_numeric(
            users_df.loc[treat_mask, metric.denominator_col], errors="raise"
        ).to_numpy(dtype=np.float64)
        ratio_res = delta_method_ratio_test(
            num_c, den_c, num_t, den_t, alpha=config.sequential.alpha
        )
        yc_eval = num_c
        yt_eval = num_t
    else:
        yc_raw = pd.to_numeric(users_df.loc[ctrl_mask, metric.column], errors="raise").to_numpy(
            dtype=np.float64
        )
        yt_raw = pd.to_numeric(users_df.loc[treat_mask, metric.column], errors="raise").to_numpy(
            dtype=np.float64
        )
        if metric.metric_type == "continuous":
            winsor_res = winsorization_sensitivity(
                yc_raw,
                yt_raw,
                quantiles=config.winsorize_quantiles,
                alpha=config.sequential.alpha,
            )
        vr_covs = [c for c in config.variance_reduction.covariate_cols if c in users_df.columns]
        vr_cfg_effective = config.variance_reduction.model_copy(update={"covariate_cols": vr_covs})
        if vr_covs or vr_cfg_effective.method == "none":
            vr_res, yc_eval, yt_eval = analyze_variance_reduction(
                users_df,
                target_col=metric.column,
                config=vr_cfg_effective,
                alpha=config.sequential.alpha,
                control_variant=config.control_variant,
                treatment_variant=config.treatment_variant,
                cuped_covariate=metric.cuped_covariate,
            )
        else:
            yc_eval, yt_eval = yc_raw, yt_raw

    # Sequential analysis: longitudinal replay if daily_df available, else single-look summary.
    if daily_df is not None and not daily_df.empty and "first_exposure_day" in users_df.columns:
        if metric.metric_type == "ratio":
            if metric.numerator_col is None or metric.denominator_col is None:
                raise ValueError("Ratio metric requires numerator_col and denominator_col.")
            d_num, _ = _resolve_daily_column(metric.numerator_col, daily_df)
            d_den, _ = _resolve_daily_column(metric.denominator_col, daily_df)
            seq_res = run_sequential_analysis(
                users_df,
                daily_df,
                daily_metric_col=d_num,
                daily_denominator_col=d_den,
                seq_config=config.sequential,
                control_variant=config.control_variant,
                treatment_variant=config.treatment_variant,
            )
        else:
            d_col, is_bin = _resolve_daily_column(metric.column, daily_df)
            vr_covs = [c for c in config.variance_reduction.covariate_cols if c in users_df.columns]
            vr_cfg_eff = config.variance_reduction.model_copy(update={"covariate_cols": vr_covs})
            seq_res = run_sequential_analysis(
                users_df,
                daily_df,
                daily_metric_col=d_col,
                seq_config=config.sequential,
                vr_config=vr_cfg_eff if vr_covs else None,
                cuped_covariate=metric.cuped_covariate,
                control_variant=config.control_variant,
                treatment_variant=config.treatment_variant,
                is_binary_any_day=is_bin,
            )
    else:
        if ratio_res is not None:
            m_c, m_t = ratio_res.control_ratio, ratio_res.treatment_ratio
            n0, n1 = ratio_res.n_control_users, ratio_res.n_treatment_users
            v_c = (ratio_res.delta_se**2) * float(n0) / 2.0
            v_t = (ratio_res.delta_se**2) * float(n1) / 2.0
        else:
            n0, n1 = yc_eval.size, yt_eval.size
            m_c, m_t = float(np.mean(yc_eval)), float(np.mean(yt_eval))
            v_c = float(np.var(yc_eval, ddof=1))
            v_t = float(np.var(yt_eval, ddof=1))
        seq_res = evaluate_sequential_summary_trajectory(
            calendar_days=[1],
            n_ctrl_seq=[n0],
            n_treat_seq=[n1],
            mean_ctrl_seq=[m_c],
            mean_treat_seq=[m_t],
            var_ctrl_seq=[v_c],
            var_treat_seq=[v_t],
            method="fixed",
            alpha=config.sequential.alpha,
            min_sample_per_arm=config.sequential.min_sample_per_arm,
        )

    novelty_res: NoveltyResult | None = None
    if (
        config.novelty.enabled
        and daily_df is not None
        and not daily_df.empty
        and metric.metric_type != "ratio"
    ):
        d_col, _ = _resolve_daily_column(metric.column, daily_df)
        novelty_res = analyze_novelty(
            users_df,
            daily_df,
            daily_metric_col=d_col,
            config=config.novelty,
            control_variant=config.control_variant,
            treatment_variant=config.treatment_variant,
        )

    hte_res: HTEResult | None = None
    if config.hte.enabled:
        hte_target = (
            metric.numerator_col
            if metric.metric_type == "ratio" and metric.numerator_col
            else metric.column
        )
        hte_res = analyze_hte(
            users_df,
            target_col=hte_target,
            config=config.hte,
            control_variant=config.control_variant,
            treatment_variant=config.treatment_variant,
        )

    guardrail_res = evaluate_guardrails(
        users_df,
        config.guardrails,
        control_variant=config.control_variant,
        treatment_variant=config.treatment_variant,
    )

    decision, reasons, actions = make_decision(
        srm=srm_res,
        sequential=seq_res,
        guardrails=guardrail_res,
        novelty=novelty_res,
    )

    return DecisionReport(
        experiment_name=config.name,
        decision=decision,
        reasons=reasons,
        recommended_actions=actions,
        srm=srm_res,
        balance=balance_res,
        winsorization=winsor_res,
        variance_reduction=vr_res,
        ratio_metric=ratio_res,
        sequential=seq_res,
        novelty=novelty_res,
        hte=hte_res,
        guardrails=guardrail_res,
    )


def render_decision_markdown(report: DecisionReport) -> str:
    """Format a structured DecisionReport as an executive Markdown readout."""
    lines = [
        f"# Experiment Audit Readout: `{report.experiment_name}`",
        "",
        f"## Decision: **{report.decision}**",
        "",
        "### Decision Rationale",
    ]
    for r in report.reasons:
        lines.append(f"- {r}")
    lines.append("")
    lines.append("### Recommended Actions")
    for a in report.recommended_actions:
        lines.append(f"- {a}")

    lines.extend(
        [
            "",
            "## 1. Integrity Diagnostics (SRM & Covariate Balance)",
            f"- **Fixed SRM:** `chi2={report.srm.chi2_stat:.4f}`, `p={report.srm.p_value:.4g}`, "
            f"`passed={report.srm.passed}` (`alpha={report.srm.alpha}`)",
            f"- **Sequential SRM:** `passed={report.srm.sequential_passed}`, "
            f"`first_flagged_day={report.srm.first_flagged_day}`",
            f"- **Covariate Balance (`SMD <= {report.balance.threshold}`):** "
            f"`max_abs_smd={report.balance.max_abs_smd:.4f}`, "
            f"`passed={report.balance.passed}`, "
            f"`flagged={report.balance.flagged_covariates}`",
        ]
    )

    if report.variance_reduction is not None:
        vr = report.variance_reduction
        lines.extend(
            [
                "",
                "## 2. Variance Reduction Summary",
                f"- **Method:** `{vr.method}` (`fit_time_ms={vr.fit_time_ms:.1f} ms`)",
                (
                    f"- **Raw ATE:** `{vr.raw_ate:.5f}` "
                    f"(`SE={vr.raw_se:.5f}`, `p={vr.raw_p_value:.4g}`)"
                ),
                f"- **Adjusted ATE:** `{vr.adjusted_ate:.5f}` (`SE={vr.adjusted_se:.5f}`, "
                f"`p={vr.adjusted_p_value:.4g}`)",
                f"- **Variance Reduction:** `{vr.variance_reduction_pct:.2f}%` "
                f"(`{vr.effective_sample_multiplier:.2f}x` sample multiplier)",
            ]
        )

    if report.ratio_metric is not None:
        rm = report.ratio_metric
        lines.extend(
            [
                "",
                "## 2. Clustered Ratio Metric (Multivariate Delta Method)",
                (
                    f"- **Control Ratio:** `{rm.control_ratio:.5f}` | "
                    f"**Treatment Ratio:** `{rm.treatment_ratio:.5f}`"
                ),
                f"- **Diff:** `{rm.diff:.5f}` (`rel_lift={rm.rel_lift * 100:.2f}%`)",
                f"- **Delta Method:** `SE={rm.delta_se:.5f}`, `p={rm.delta_p_value:.4g}`, "
                f"`CI=[{rm.delta_ci[0]:.5f}, {rm.delta_ci[1]:.5f}]`",
                f"- **Naive Event Z-Test:** `SE={rm.naive_se:.5f}`, `p={rm.naive_p_value:.4g}` "
                f"(`SE inflation={rm.se_inflation_factor:.2f}x`)",
            ]
        )

    seq = report.sequential
    lines.extend(
        [
            "",
            "## 3. Sequential Inference Trajectory",
            (
                f"- **Method:** `{seq.method}` "
                f"(`significant={seq.significant}`, `direction={seq.direction}`)"
            ),
            f"- **Final Estimate:** `{seq.final_estimate:.5f}`, "
            f"`CI=[{seq.final_ci[0]:.5f}, {seq.final_ci[1]:.5f}]`, `p={seq.final_p_value:.4g}`",
            f"- **First Crossing Day:** `{seq.first_crossing_day}` "
            f"(Naive daily first crossing: `{seq.naive_first_crossing_day}`)",
        ]
    )

    if report.novelty is not None and report.novelty.enabled:
        nov = report.novelty
        hl_str = f"{nov.half_life_days:.2f}d" if nov.half_life_days is not None else "N/A"
        lines.extend(
            [
                "",
                "## 4. Exposure-Day Novelty & Decay Analysis",
                f"- **Fit Method:** `{nov.fit_method}` (`n_exposure_days={nov.n_exposure_days}`)",
                (
                    f"- **Asymptotic Steady-State Lift (`tau_inf`):** `{nov.tau_inf:.5f}` | "
                    f"`delta_0={nov.delta_0:.5f}` (`p={nov.delta_0_p_value:.4g}`) | "
                    f"`half_life={hl_str}`"
                ),
                (
                    f"- **Novelty Detected:** `{nov.novelty_detected}` | "
                    f"**Stabilized:** `{nov.is_stabilized}`"
                ),
            ]
        )

    if report.guardrails:
        lines.extend(
            [
                "",
                "## 5. Non-Inferiority Guardrails",
                "",
                "| Guardrail | Direction | Margin | Diff | CI | NI p-value | Passed |",
                "|---|---|---:|---:|---|---:|---|",
            ]
        )
        for g in report.guardrails:
            lines.append(
                f"| {g.name} | {g.direction} | {g.margin:.4g} | {g.diff:.4g} | "
                f"[{g.ci_low:.4g}, {g.ci_high:.4g}] | "
                f"{g.non_inferiority_p_value:.4g} | {g.passed} |"
            )

    if report.hte is not None and report.hte.enabled:
        lines.extend(["", "## 6. Guarded HTE & Causal Segment Discovery"])
        if report.hte.blp_test is not None:
            blp = report.hte.blp_test
            lines.append(
                f"- **Chernozhukov BLP Omnibus Test (`{report.hte.dr_backend}`):** "
                f"`beta_het={blp.beta_het:.4f}` "
                f"(`SE={blp.het_se:.4f}`, `p={blp.het_p_value:.4g}`), "
                f"`heterogeneity_detected={blp.heterogeneity_detected}`"
            )
        if report.hte.subgroups:
            lines.extend(
                [
                    "",
                    "| Segment | Value | N (C / T) | ATE | p_raw | q_BH | p_Holm | DR CATE |",
                    "|---|---|---|---:|---:|---:|---:|---:|",
                ]
            )
            for s in report.hte.subgroups:
                dr_str = f"{s.dr_cate_mean:.5f}" if s.dr_cate_mean is not None else "—"
                lines.append(
                    f"| {s.segment_col} | {s.segment_value} | {s.n_control}/{s.n_treatment} | "
                    f"{s.ate:.5f} | {s.p_raw:.4g} | {s.q_bh_fdr:.4g} | {s.p_holm:.4g} | {dr_str} |"
                )

    if not math.isfinite(report.srm.chi2_stat):
        lines.append("\n_Warning: non-finite chi2 diagnostic detected._")

    return "\n".join(lines) + "\n"
