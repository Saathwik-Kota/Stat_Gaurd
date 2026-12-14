"""StatGuard interactive Streamlit + Plotly experimentation decision console."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

from statguard.core.decision import run_experiment_audit
from statguard.core.hte import cross_fitted_dr_learner_blp
from statguard.core.variance import analyze_variance_reduction, delta_method_ratio_test
from statguard.data.dgp import generate_synthetic_experiment
from statguard.schemas import (
    DEFAULT_PRE_COVARIATES,
    DecisionReport,
    DGPConfig,
    ExperimentConfig,
    GuardrailSpec,
    HTEConfig,
    MetricSpec,
    NoveltyConfig,
    SequentialConfig,
    SequentialMethod,
    VarianceReductionConfig,
    VarianceReductionMethod,
)

st.set_page_config(
    page_title="StatGuard — Experimentation Decision Console",
    page_icon=":material/query_stats:",
    layout="wide",
)

CONFIG_DIR = (
    Path("configs") if Path("configs").exists() else Path(__file__).resolve().parents[1] / "configs"
)
DEFAULT_USERS_PARQUET = Path("data/processed/users.parquet")
DEFAULT_DAILY_PARQUET = Path("data/processed/daily_exposure.parquet")


def _load_available_configs() -> list[str]:
    if not CONFIG_DIR.exists():
        return []
    return sorted(p.name for p in CONFIG_DIR.glob("*.yaml"))


@st.cache_data(ttl="15m", max_entries=16, show_spinner=False)
def _compute_lab_comparisons(
    users_df: pd.DataFrame,
    target_col: str,
    alpha: float,
    covariates: tuple[str, ...],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run side-by-side Raw/CUPED/CUPAC variance lab & Delta vs Naive CTR comparison."""
    avail_covs = [c for c in covariates if c in users_df.columns]
    vr_rows: list[dict[str, Any]] = []

    if target_col in users_df.columns:
        raw_cfg = VarianceReductionConfig(method="none", covariate_cols=[])
        raw_res, _, _ = analyze_variance_reduction(
            users_df,
            target_col=target_col,
            config=raw_cfg,
            alpha=alpha,
        )
        vr_rows.append(
            {
                "Estimator": "Raw Welch",
                "Method": "none",
                "ATE": raw_res.adjusted_ate,
                "SE": raw_res.adjusted_se,
                "CI Width": raw_res.adjusted_ci[1] - raw_res.adjusted_ci[0],
                "p-value": raw_res.adjusted_p_value,
                "Variance Reduction (%)": raw_res.variance_reduction_pct,
                "Sample Multiplier": raw_res.effective_sample_multiplier,
                "Est. Days Saved (%)": raw_res.estimated_days_saved_pct,
                "Fit Time (ms)": raw_res.fit_time_ms,
            }
        )

    if target_col in users_df.columns and avail_covs:
        specs: list[tuple[str, VarianceReductionMethod, str | None]] = [
            (
                "Linear CUPED",
                "cuped",
                "pre_revenue_proxy" if "pre_revenue_proxy" in users_df.columns else avail_covs[0],
            ),
            ("CUPAC (Ridge 5-Fold)", "cupac_ridge", None),
            ("CUPAC (LightGBM 5-Fold)", "cupac_lightgbm", None),
        ]
        for label, method, cuped_cov in specs:
            cfg = VarianceReductionConfig(
                method=method,
                covariate_cols=[cuped_cov] if (method == "cuped" and cuped_cov) else avail_covs,
            )
            res, _, _ = analyze_variance_reduction(
                users_df,
                target_col=target_col,
                config=cfg,
                alpha=alpha,
                cuped_covariate=cuped_cov,
            )
            vr_rows.append(
                {
                    "Estimator": label,
                    "Method": method,
                    "ATE": res.adjusted_ate,
                    "SE": res.adjusted_se,
                    "CI Width": res.adjusted_ci[1] - res.adjusted_ci[0],
                    "p-value": res.adjusted_p_value,
                    "Variance Reduction (%)": res.variance_reduction_pct,
                    "Sample Multiplier": res.effective_sample_multiplier,
                    "Est. Days Saved (%)": res.estimated_days_saved_pct,
                    "Fit Time (ms)": res.fit_time_ms,
                }
            )

    ratio_info: dict[str, Any] = {}
    if {"post_clicks", "post_views"}.issubset(users_df.columns):
        c_mask = users_df["variant"] == "control"
        t_mask = users_df["variant"] == "treatment"
        rm = delta_method_ratio_test(
            users_df.loc[c_mask, "post_clicks"].to_numpy(dtype=np.float64),
            users_df.loc[c_mask, "post_views"].to_numpy(dtype=np.float64),
            users_df.loc[t_mask, "post_clicks"].to_numpy(dtype=np.float64),
            users_df.loc[t_mask, "post_views"].to_numpy(dtype=np.float64),
            alpha=alpha,
        )
        ratio_info = rm.model_dump()

    return vr_rows, ratio_info


@st.cache_data(ttl="15m", max_entries=16, show_spinner=False)
def _compute_cate_distribution(
    users_df: pd.DataFrame,
    target_col: str,
    feature_cols: tuple[str, ...],
    alpha: float,
) -> list[float]:
    avail = [c for c in feature_cols if c in users_df.columns]
    if not avail or len(users_df) < 40 or target_col not in users_df.columns:
        return []
    sub = users_df[users_df["variant"].isin(["control", "treatment"])].reset_index(drop=True)
    y = pd.to_numeric(sub[target_col], errors="raise").to_numpy(dtype=np.float64)
    t_mask = (sub["variant"] == "treatment").to_numpy(dtype=np.bool_)
    cate_oof, _, _ = cross_fitted_dr_learner_blp(
        sub[avail],
        y,
        t_mask,
        n_folds=4,
        alpha=alpha,
        random_state=42,
    )
    return [float(v) for v in cate_oof]


@st.cache_data(ttl="15m", max_entries=16, show_spinner=False)
def _run_synthetic_pipeline(
    n_users: int,
    n_days: int,
    ate_rel_lift: float,
    srm_skew_pct: float,
    whale_rate: float,
    novelty_delta: float,
    hte_mode: str,
    latency_shift_ms: float,
    metric_choice: str,
    vr_method: VarianceReductionMethod,
    seq_method: SequentialMethod,
    alpha: float,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], list[float]]:
    hte_lifts: dict[str, float] = {}
    if hte_mode == "Zero-Global-ATE (+25% buyer / -30% new)":
        hte_lifts = {
            "returning_buyer": 0.25,
            "new_visitor": -0.30,
            "returning_browser": 0.0,
        }

    dgp_cfg = DGPConfig(
        n_users=n_users,
        n_days=n_days,
        seed=seed,
        treatment_prob=0.5 + (srm_skew_pct / 100.0),
        ate_rel_lift=0.0 if hte_lifts else ate_rel_lift,
        whale_rate=whale_rate,
        whale_multiplier=150.0,
        whale_target="treatment",
        novelty_initial_delta=novelty_delta,
        novelty_decay_lambda=0.16 if novelty_delta > 0 else 0.35,
        hte_segment_lifts=hte_lifts,
        guardrail_latency_shift_ms=latency_shift_ms,
        staggered_entry=novelty_delta == 0.0,
    )
    users_df, daily_df, _ = generate_synthetic_experiment(dgp_cfg)

    if metric_choice == "ratio_ctr":
        primary_spec = MetricSpec(
            name="user_session_ctr",
            column="post_clicks",
            metric_type="ratio",
            numerator_col="post_clicks",
            denominator_col="post_views",
        )
        lab_target = "post_clicks"
    elif metric_choice == "post_converted":
        primary_spec = MetricSpec(
            name="conversion_rate",
            column="post_converted",
            metric_type="proportion",
            cuped_covariate="pre_transactions",
        )
        lab_target = "post_converted"
    else:
        primary_spec = MetricSpec(
            name="revenue_per_user",
            column="post_revenue_proxy",
            metric_type="continuous",
            cuped_covariate="pre_revenue_proxy",
        )
        lab_target = "post_revenue_proxy"

    covs = [*DEFAULT_PRE_COVARIATES, "user_segment", "device_type"]
    exp_cfg = ExperimentConfig(
        name="live_simulation",
        salt="live_sim_v1",
        primary_metric=primary_spec,
        guardrails=[
            GuardrailSpec(
                name="api_latency_ms",
                column="post_latency_ms",
                direction="higher_is_worse",
                margin=12.0,
                alpha=0.05,
            ),
            GuardrailSpec(
                name="bounce_rate",
                column="post_bounce_rate",
                direction="higher_is_worse",
                margin=0.025,
                alpha=0.05,
            ),
        ],
        variance_reduction=VarianceReductionConfig(
            method=vr_method,
            covariate_cols=covs,
            n_folds=4,
            random_state=seed,
        ),
        sequential=SequentialConfig(
            method=seq_method,
            alpha=alpha,
            planned_looks=n_days,
            use_variance_reduction=(vr_method != "none"),
        ),
        novelty=NoveltyConfig(enabled=(metric_choice != "ratio_ctr"), min_exposure_days=7),
        hte=HTEConfig(
            enabled=True,
            segment_cols=["user_segment", "device_type", "noise_segment"],
            feature_cols=covs,
            alpha=alpha,
            use_dr_learner=True,
            n_folds=4,
            random_state=seed,
        ),
    )
    report = run_experiment_audit(exp_cfg, users_df, daily_df=daily_df)
    vr_rows, ratio_info = _compute_lab_comparisons(
        users_df, target_col=lab_target, alpha=alpha, covariates=tuple(covs)
    )
    cate_vals = _compute_cate_distribution(
        users_df, target_col=lab_target, feature_cols=tuple(covs), alpha=alpha
    )
    return report.model_dump(), vr_rows, ratio_info, cate_vals


@st.cache_data(ttl="15m", max_entries=8, show_spinner=False)
def _run_config_pipeline(
    config_name: str,
    vr_override: VarianceReductionMethod | None,
    seq_override: SequentialMethod | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], list[float], str]:
    raw = yaml.safe_load((CONFIG_DIR / config_name).read_text(encoding="utf-8"))
    exp_cfg = ExperimentConfig.model_validate(raw)
    if vr_override is not None:
        exp_cfg = exp_cfg.model_copy(
            update={
                "variance_reduction": exp_cfg.variance_reduction.model_copy(
                    update={"method": vr_override}
                )
            }
        )
    if seq_override is not None:
        exp_cfg = exp_cfg.model_copy(
            update={"sequential": exp_cfg.sequential.model_copy(update={"method": seq_override})}
        )

    u_path = Path(exp_cfg.data_path)
    d_path = Path(exp_cfg.daily_data_path)
    if u_path.exists():
        users_df = pd.read_parquet(u_path)
        daily_df = pd.read_parquet(d_path) if d_path.exists() else None
        source_note = f"Loaded `{u_path}` ({len(users_df):,} users)"
    else:
        users_df, daily_df, _ = generate_synthetic_experiment(
            DGPConfig(n_users=12_000, n_days=14, seed=42, ate_rel_lift=0.08)
        )
        source_note = (
            "Processed Parquet not found; generated 12,000-user synthetic sample on the fly."
        )

    report = run_experiment_audit(exp_cfg, users_df, daily_df=daily_df)
    target_col = (
        exp_cfg.primary_metric.numerator_col
        if exp_cfg.primary_metric.metric_type == "ratio" and exp_cfg.primary_metric.numerator_col
        else exp_cfg.primary_metric.column
    )
    covs = tuple(exp_cfg.variance_reduction.covariate_cols)
    vr_rows, ratio_info = _compute_lab_comparisons(
        users_df, target_col=target_col, alpha=exp_cfg.sequential.alpha, covariates=covs
    )
    cate_vals = _compute_cate_distribution(
        users_df,
        target_col=target_col,
        feature_cols=tuple(exp_cfg.hte.feature_cols),
        alpha=exp_cfg.sequential.alpha,
    )
    return report.model_dump(), vr_rows, ratio_info, cate_vals, source_note


def _render_decision_banner(report: DecisionReport) -> None:
    rationale = " ".join(report.reasons)
    actions = " ".join(report.recommended_actions)
    body = f"{rationale}\n\n**Next action:** {actions}"
    if report.decision == "SHIP":
        st.success(
            body,
            title="Decision: SHIP — All statistical and guardrail checks passed",
            icon=":material/check_circle:",
        )
    elif report.decision == "HOLD":
        st.warning(
            body,
            title="Decision: HOLD — Continue monitoring or inspect segments",
            icon=":material/pause_circle:",
        )
    elif report.decision == "KILL":
        st.error(
            body,
            title="Decision: KILL — Guardrail regression or negative lift detected",
            icon=":material/cancel:",
        )
    else:
        st.error(
            body,
            title="Decision: INVALID_SRM — Sample Ratio Mismatch invalidated readout",
            icon=":material/warning:",
        )


# Sidebar global controls (navigation + scenario parameters only).
with st.sidebar:
    st.header("Experiment controls", anchor=False)
    source_mode = st.segmented_control(
        "Data source",
        ["Live simulator", "YAML preset"],
        default="Live simulator",
        required=True,
        key="source_mode",
    )

    avail_cfgs = _load_available_configs()
    if source_mode == "YAML preset" and avail_cfgs:
        selected_cfg = st.selectbox(
            "Experiment YAML config",
            avail_cfgs,
            index=0,
            key="yaml_config",
        )
        vr_choice = st.selectbox(
            "Variance reduction method",
            ["Use YAML setting", "cupac_lightgbm", "cupac_ridge", "cuped", "none"],
            index=0,
            key="yaml_vr",
        )
        seq_choice = st.selectbox(
            "Sequential inference method",
            ["Use YAML setting", "msprt", "gst_obf", "gst_pocock", "fixed"],
            index=0,
            key="yaml_seq",
        )
        vr_override = None if vr_choice == "Use YAML setting" else vr_choice
        seq_override = None if seq_choice == "Use YAML setting" else seq_choice
    else:
        selected_cfg = ""
        vr_override = None
        seq_override = None

        n_users = st.slider("Total users (N)", 2_000, 30_000, 10_000, step=1_000, key="sim_n")
        n_days = st.slider("Experiment days", 7, 21, 14, step=1, key="sim_days")
        metric_choice = st.selectbox(
            "Primary metric",
            ["post_revenue_proxy", "post_converted", "ratio_ctr"],
            key="sim_metric",
        )
        ate_rel_lift = st.slider(
            "True relative lift", -0.20, 0.30, 0.12, step=0.02, format="%.2f", key="sim_lift"
        )
        vr_method = st.selectbox(
            "Variance reduction",
            ["cupac_lightgbm", "cupac_ridge", "cuped", "none"],
            index=0,
            key="sim_vr",
        )
        seq_method = st.selectbox(
            "Sequential test",
            ["msprt", "gst_obf", "gst_pocock", "fixed"],
            index=0,
            key="sim_seq",
        )
        alpha = st.selectbox("Significance alpha", [0.05, 0.01, 0.10], index=0, key="sim_alpha")

        with st.expander("Fault & causal injectors", expanded=False):
            srm_skew_pct = st.slider(
                "SRM skew (% pts above 50%)", 0.0, 4.0, 0.0, step=0.4, key="sim_srm"
            )
            whale_rate = st.select_slider(
                "Whale outlier rate", options=[0.0, 0.001, 0.003], value=0.0, key="sim_whale"
            )
            novelty_delta = st.slider(
                "Initial novelty spike", 0.0, 1.5, 0.0, step=0.3, key="sim_nov"
            )
            hte_mode = st.selectbox(
                "HTE injection",
                ["None", "Zero-Global-ATE (+25% buyer / -30% new)"],
                key="sim_hte",
            )
            latency_shift = st.slider(
                "Latency regression (ms)", 0.0, 25.0, 0.0, step=5.0, key="sim_lat"
            )
            sim_seed = st.number_input(
                "Random seed", min_value=1, max_value=9999, value=42, key="sim_seed"
            )

    st.caption("StatGuard v0.1.0 • Anytime-valid experimentation platform")


# Paint stable header and layout slots before running cached compute.
st.title("StatGuard Decision Console", anchor=False)
st.caption(
    "Sequential A/B inference, cross-fitted CUPAC variance reduction, "
    "integrity diagnostics, and causal HTE auditing."
)

banner_slot = st.container()
kpi_cols = st.columns(4)

with st.spinner("Running statistical & causal experiment audit..."):
    if source_mode == "YAML preset" and selected_cfg:
        raw_rep, vr_rows, ratio_info, cate_vals, source_note = _run_config_pipeline(
            selected_cfg,
            vr_override=vr_override,  # type: ignore[arg-type]
            seq_override=seq_override,  # type: ignore[arg-type]
        )
        st.caption(f"Config: `{selected_cfg}` • {source_note}")
    else:
        raw_rep, vr_rows, ratio_info, cate_vals = _run_synthetic_pipeline(
            n_users=int(n_users),
            n_days=int(n_days),
            ate_rel_lift=float(ate_rel_lift),
            srm_skew_pct=float(srm_skew_pct),
            whale_rate=float(whale_rate),
            novelty_delta=float(novelty_delta),
            hte_mode=str(hte_mode),
            latency_shift_ms=float(latency_shift),
            metric_choice=str(metric_choice),
            vr_method=vr_method,  # type: ignore[arg-type]
            seq_method=seq_method,  # type: ignore[arg-type]
            alpha=float(alpha),
            seed=int(sim_seed),
        )

report = DecisionReport.model_validate(raw_rep)

with banner_slot:
    _render_decision_banner(report)

total_n = sum(report.srm.observed_counts.values())
seq = report.sequential
vr_pct_str = (
    f"{report.variance_reduction.variance_reduction_pct:.1f}%"
    if report.variance_reduction is not None
    else (f"{report.ratio_metric.se_inflation_factor:.2f}x SE" if report.ratio_metric else "0.0%")
)
vr_label = "Variance reduction" if report.variance_reduction is not None else "Delta SE inflation"

kpi_cols[0].metric(
    "Launch decision",
    report.decision,
    delta=f"p={seq.final_p_value:.4g}",
    delta_color="off",
    border=True,
    height="stretch",
)
kpi_cols[1].metric(
    f"Primary estimate ({seq.method})",
    f"{seq.final_estimate:+.4f}",
    delta=f"[{seq.final_ci[0]:+.4f}, {seq.final_ci[1]:+.4f}]",
    delta_color="normal" if seq.final_estimate >= 0 else "inverse",
    border=True,
    height="stretch",
)
kpi_cols[2].metric(
    vr_label,
    vr_pct_str,
    delta=f"Cross day: {seq.first_crossing_day}"
    if seq.first_crossing_day is not None
    else "Not crossed",
    delta_color="off",
    border=True,
    height="stretch",
)
kpi_cols[3].metric(
    "Sample integrity (SRM)",
    f"N={total_n:,}",
    delta=f"PASS (p={report.srm.p_value:.3f})"
    if (report.srm.passed and report.srm.sequential_passed)
    else f"FAIL (p={report.srm.p_value:.2e})",
    delta_color="normal" if (report.srm.passed and report.srm.sequential_passed) else "inverse",
    border=True,
    height="stretch",
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Experiment Health & SRM",
        "Sequential Readout Trajectory",
        "Variance Reduction Lab",
        "Novelty & Cohort Decay",
        "Subgroup & HTE Explorer",
    ]
)

with tab1:
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.subheader("Traffic allocation & fixed SRM", anchor=False)
        obs = report.srm.observed_counts
        exp = report.srm.expected_counts
        v_names = list(obs.keys())
        obs_shares = [obs[k] / max(total_n, 1) * 100.0 for k in v_names]
        exp_shares = [exp[k] / max(total_n, 1) * 100.0 for k in v_names]
        fig_split = go.Figure()
        fig_split.add_trace(
            go.Bar(
                name="Observed (%)",
                x=v_names,
                y=obs_shares,
                text=[f"{v:.2f}%" for v in obs_shares],
                textposition="outside",
            )
        )
        fig_split.add_trace(
            go.Bar(
                name="Expected (%)",
                x=v_names,
                y=exp_shares,
                text=[f"{v:.2f}%" for v in exp_shares],
                textposition="outside",
            )
        )
        fig_split.update_layout(
            barmode="group",
            yaxis_title="Traffic Share (%)",
            height=320,
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(
            fig_split,
            width="stretch",
            theme="streamlit",
            alt="Observed versus expected variant traffic split percentages",
        )
        st.caption(
            f"Pearson Chi-Square = {report.srm.chi2_stat:.4f}, "
            f"p = {report.srm.p_value:.4e} (threshold {report.srm.alpha})."
        )

    with c2, st.container(border=True):
        st.subheader("Sequential SRM martingale monitor", anchor=False)
        srm_traj = report.srm.sequential_trajectory
        if srm_traj:
            df_srm = pd.DataFrame([pt.model_dump() for pt in srm_traj])
            fig_srm = go.Figure()
            fig_srm.add_trace(
                go.Scatter(
                    x=df_srm["day"],
                    y=df_srm["always_valid_p"],
                    mode="lines+markers",
                    name="Always-Valid SRM p-value",
                )
            )
            fig_srm.add_hline(
                y=report.srm.alpha,
                line_dash="dash",
                line_color="#DC2626",
                annotation_text=f"Alpha={report.srm.alpha}",
            )
            fig_srm.update_layout(
                xaxis_title="Entry Day",
                yaxis_title="Always-Valid SRM p-value (log scale)",
                yaxis_type="log",
                height=320,
                margin=dict(t=20, b=20),
            )
            st.plotly_chart(
                fig_srm,
                width="stretch",
                theme="streamlit",
                alt="Cumulative sequential SRM always-valid p-value across entry days",
            )
        else:
            st.info("Sequential entry timestamps unavailable for this dataset.")

    b1, b2 = st.columns(2)
    with b1, st.container(border=True):
        st.subheader("Pre-experiment covariate balance (SMD)", anchor=False)
        smds = report.balance.covariate_smds
        if smds:
            smd_df = pd.DataFrame(
                {"Covariate": list(smds.keys()), "SMD": list(smds.values())}
            ).sort_values("SMD")
            colors = [
                "#DC2626" if abs(v) > report.balance.threshold else "#2563EB" for v in smd_df["SMD"]
            ]
            fig_smd = go.Figure(
                go.Scatter(
                    x=smd_df["SMD"],
                    y=smd_df["Covariate"],
                    mode="markers",
                    marker=dict(size=10, color=colors),
                    name="SMD",
                )
            )
            fig_smd.add_vline(x=-report.balance.threshold, line_dash="dash", line_color="#DC2626")
            fig_smd.add_vline(x=report.balance.threshold, line_dash="dash", line_color="#DC2626")
            fig_smd.add_vline(x=0.0, line_color="#64748B", line_width=1)
            fig_smd.update_layout(
                xaxis_title="Standardized Mean Difference", height=320, margin=dict(t=20, b=20)
            )
            st.plotly_chart(
                fig_smd,
                width="stretch",
                theme="streamlit",
                alt="Standardized Mean Difference dot plot across pre-experiment covariates",
            )

    with b2, st.container(border=True):
        st.subheader("Winsorization & guardrail sensitivity", anchor=False)
        if report.winsorization is not None:
            w_df = pd.DataFrame([p.model_dump() for p in report.winsorization.points])[
                ["label", "ate", "se", "p_value", "ate_shift_pct", "se_reduction_pct"]
            ]
            st.dataframe(
                w_df,
                hide_index=True,
                column_config={
                    "label": "Cap",
                    "ate": st.column_config.NumberColumn("ATE", format="%.4f"),
                    "se": st.column_config.NumberColumn("SE", format="%.4f"),
                    "p_value": st.column_config.NumberColumn("p-value", format="%.4g"),
                    "ate_shift_pct": st.column_config.NumberColumn("ATE Shift %", format="%.1f%%"),
                    "se_reduction_pct": st.column_config.NumberColumn("SE Drop %", format="%.1f%%"),
                },
                alt="Raw versus pooled-winsorized treatment effect sensitivity",
            )
        if report.guardrails:
            g_df = pd.DataFrame([g.model_dump() for g in report.guardrails])[
                ["name", "direction", "margin", "diff", "non_inferiority_p_value", "passed"]
            ]
            st.dataframe(
                g_df,
                hide_index=True,
                column_config={
                    "name": "Guardrail",
                    "direction": "Direction",
                    "margin": st.column_config.NumberColumn("NI Margin", format="%.4g"),
                    "diff": st.column_config.NumberColumn("Observed Diff", format="%.4g"),
                    "non_inferiority_p_value": st.column_config.NumberColumn(
                        "NI p-value", format="%.4g"
                    ),
                    "passed": st.column_config.CheckboxColumn("Passed"),
                },
                alt="Guardrail non-inferiority checks",
            )

with tab2:
    traj_df = pd.DataFrame([s.model_dump() for s in seq.trajectory])
    with st.container(border=True):
        st.subheader(f"Anytime-valid ({seq.method}) vs naive peeking CI trajectory", anchor=False)
        fig_seq = go.Figure()
        fig_seq.add_trace(
            go.Scatter(
                x=pd.concat([traj_df["calendar_day"], traj_df["calendar_day"][::-1]]),
                y=pd.concat([traj_df["cs_high"], traj_df["cs_low"][::-1]]),
                fill="toself",
                fillcolor="rgba(37, 99, 235, 0.16)",
                line=dict(color="rgba(255,255,255,0)"),
                name=f"{seq.method.upper()} Anytime-Valid CS",
            )
        )
        fig_seq.add_trace(
            go.Scatter(
                x=traj_df["calendar_day"],
                y=traj_df["naive_ci_high"],
                mode="lines",
                line=dict(dash="dot", color="#DC2626"),
                name="Naive 95% CI Upper",
            )
        )
        fig_seq.add_trace(
            go.Scatter(
                x=traj_df["calendar_day"],
                y=traj_df["naive_ci_low"],
                mode="lines",
                line=dict(dash="dot", color="#DC2626"),
                name="Naive 95% CI Lower",
            )
        )
        fig_seq.add_trace(
            go.Scatter(
                x=traj_df["calendar_day"],
                y=traj_df["estimate"],
                mode="lines+markers",
                line=dict(color="#1D4ED8", width=2.5),
                name="Cumulative Estimate",
            )
        )
        fig_seq.add_hline(y=0.0, line_color="#0F172A", line_dash="dash", line_width=1.2)
        if seq.naive_first_crossing_day is not None:
            fig_seq.add_vline(
                x=seq.naive_first_crossing_day,
                line_dash="dot",
                line_color="#DC2626",
                annotation_text=f"Naive cross: Day {seq.naive_first_crossing_day}",
            )
        if seq.first_crossing_day is not None:
            fig_seq.add_vline(
                x=seq.first_crossing_day,
                line_dash="dash",
                line_color="#059669",
                annotation_text=f"Valid cross: Day {seq.first_crossing_day}",
            )
        fig_seq.update_layout(
            xaxis_title="Calendar Day",
            yaxis_title="Treatment Effect Estimate",
            height=420,
            margin=dict(t=25, b=20),
        )
        st.plotly_chart(
            fig_seq,
            width="stretch",
            theme="streamlit",
            alt="Sequential confidence sequence compared against naive daily confidence bounds",
        )

    c_p, c_tbl = st.columns([1.2, 1.0])
    with c_p, st.container(border=True):
        st.subheader("Daily p-value trajectory (always-valid vs naive)", anchor=False)
        fig_pv = go.Figure()
        fig_pv.add_trace(
            go.Scatter(
                x=traj_df["calendar_day"],
                y=traj_df["always_valid_p"],
                mode="lines+markers",
                name="Always-Valid p",
            )
        )
        fig_pv.add_trace(
            go.Scatter(
                x=traj_df["calendar_day"],
                y=traj_df["naive_p_value"],
                mode="lines+markers",
                line=dict(dash="dot"),
                name="Naive Daily p",
            )
        )
        fig_pv.add_hline(
            y=seq.alpha,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text=f"Alpha={seq.alpha}",
        )
        fig_pv.update_layout(
            xaxis_title="Calendar Day",
            yaxis_title="p-value",
            yaxis_range=[0, 1.02],
            height=300,
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(
            fig_pv,
            width="stretch",
            theme="streamlit",
            alt="Always-valid sequential p-value versus naive daily p-value over experiment days",
        )
    with c_tbl, st.container(border=True):
        st.subheader("Daily checkpoints", anchor=False)
        st.dataframe(
            traj_df[
                [
                    "calendar_day",
                    "n_control",
                    "n_treatment",
                    "estimate",
                    "always_valid_p",
                    "naive_p_value",
                    "crossed",
                ]
            ],
            hide_index=True,
            height=300,
            column_config={
                "calendar_day": "Day",
                "n_control": "N Ctrl",
                "n_treatment": "N Treat",
                "estimate": st.column_config.NumberColumn("Estimate", format="%.4f"),
                "always_valid_p": st.column_config.NumberColumn("AV p", format="%.4g"),
                "naive_p_value": st.column_config.NumberColumn("Naive p", format="%.4g"),
                "crossed": st.column_config.CheckboxColumn("Crossed"),
            },
            alt="Daily cumulative sequential inference checkpoints",
        )

with tab3:
    if vr_rows:
        vr_df = pd.DataFrame(vr_rows)
        l_col, r_col = st.columns(2)
        with l_col, st.container(border=True):
            st.subheader("Variance reduction & sample savings", anchor=False)
            fig_vr = go.Figure()
            fig_vr.add_trace(
                go.Bar(
                    x=vr_df["Estimator"],
                    y=vr_df["Variance Reduction (%)"],
                    text=[f"{v:.1f}%" for v in vr_df["Variance Reduction (%)"]],
                    textposition="outside",
                    name="Variance Reduction (%)",
                )
            )
            fig_vr.update_layout(
                yaxis_title="Variance Reduction (%)", height=330, margin=dict(t=20, b=20)
            )
            st.plotly_chart(
                fig_vr,
                width="stretch",
                theme="streamlit",
                alt="Variance reduction percentage across Raw, CUPED, and CUPAC estimators",
            )
        with r_col, st.container(border=True):
            st.subheader("Estimator standard error comparison", anchor=False)
            fig_se = go.Figure()
            fig_se.add_trace(
                go.Bar(
                    x=vr_df["Estimator"],
                    y=vr_df["SE"],
                    text=[f"{v:.4f}" for v in vr_df["SE"]],
                    textposition="outside",
                    name="Standard Error",
                )
            )
            fig_se.update_layout(yaxis_title="Standard Error", height=330, margin=dict(t=20, b=20))
            st.plotly_chart(
                fig_se,
                width="stretch",
                theme="streamlit",
                alt="Estimator standard error across raw, CUPED, and cross-fitted CUPAC",
            )

        with st.container(border=True):
            st.subheader("Variance reduction benchmark table", anchor=False)
            st.dataframe(
                vr_df,
                hide_index=True,
                column_config={
                    "ATE": st.column_config.NumberColumn(format="%.5f"),
                    "SE": st.column_config.NumberColumn(format="%.5f"),
                    "CI Width": st.column_config.NumberColumn(format="%.5f"),
                    "p-value": st.column_config.NumberColumn(format="%.4g"),
                    "Variance Reduction (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "Sample Multiplier": st.column_config.NumberColumn(format="%.2fx"),
                    "Est. Days Saved (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "Fit Time (ms)": st.column_config.NumberColumn(format="%.1f"),
                },
                alt="Comparison of Raw, CUPED, and Cross-Fitted CUPAC variance reduction metrics",
            )

    if ratio_info:
        with st.container(border=True):
            st.subheader(
                "Clustered ratio CTR diagnostic (Delta Method vs naive event z-test)", anchor=False
            )
            rc1, rc2, rc3, rc4 = st.columns(4)
            rc1.metric(
                "Control / Treatment CTR",
                f"{ratio_info['control_ratio']:.4f} -> {ratio_info['treatment_ratio']:.4f}",
                border=True,
            )
            rc2.metric(
                "Delta Method SE",
                f"{ratio_info['delta_se']:.5f}",
                delta=f"p={ratio_info['delta_p_value']:.4g}",
                delta_color="off",
                border=True,
            )
            rc3.metric(
                "Naive Event Z SE",
                f"{ratio_info['naive_se']:.5f}",
                delta=f"p={ratio_info['naive_p_value']:.4g}",
                delta_color="off",
                border=True,
            )
            rc4.metric(
                "SE Inflation Factor", f"{ratio_info['se_inflation_factor']:.2f}x", border=True
            )

with tab4:
    nov = report.novelty
    if nov is not None and nov.enabled and nov.trajectory:
        nov_df = pd.DataFrame([p.model_dump() for p in nov.trajectory])
        nc1, nc2, nc3, nc4 = st.columns(4)
        nc1.metric("Asymptotic lift (tau_inf)", f"{nov.tau_inf:+.5f}", border=True)
        nc2.metric(
            "Initial transient (delta_0)",
            f"{nov.delta_0:+.5f}",
            delta=f"p={nov.delta_0_p_value:.4g}",
            delta_color="off",
            border=True,
        )
        nc3.metric(
            "Decay half-life",
            f"{nov.half_life_days:.2f} days" if nov.half_life_days else "N/A",
            border=True,
        )
        nc4.metric(
            "Stability status",
            "Stabilized" if nov.is_stabilized else "Active Decay",
            delta=f"Transient ratio: {nov.remaining_transient_ratio:.2f}",
            delta_color="normal" if nov.is_stabilized else "inverse",
            border=True,
        )

        with st.container(border=True):
            st.subheader("Exposure-day cohort lift & fitted exponential decay", anchor=False)
            d_vals = nov_df["exposure_day"].to_numpy(dtype=np.float64)
            fitted = nov.tau_inf + nov.delta_0 * np.exp(-nov.decay_lambda * d_vals)
            fig_nov = go.Figure()
            fig_nov.add_trace(
                go.Scatter(
                    x=nov_df["exposure_day"],
                    y=nov_df["lift"],
                    error_y=dict(
                        type="data", array=nov_df["ci_high"] - nov_df["lift"], visible=True
                    ),
                    mode="markers",
                    name="Observed Exposure-Day Lift",
                )
            )
            if nov.fit_method != "insufficient_days":
                fig_nov.add_trace(
                    go.Scatter(
                        x=nov_df["exposure_day"],
                        y=fitted,
                        mode="lines",
                        line=dict(width=2.5),
                        name="Fitted Exponential Decay",
                    )
                )
                fig_nov.add_hline(
                    y=nov.tau_inf,
                    line_dash="dash",
                    line_color="#059669",
                    annotation_text=f"Steady-State tau_inf={nov.tau_inf:.4f}",
                )
            fig_nov.add_hline(y=0.0, line_color="#64748B", line_width=1)
            fig_nov.update_layout(
                xaxis_title="Exposure Day (days since user's first exposure)",
                yaxis_title="Cohort Lift",
                height=380,
                margin=dict(t=20, b=20),
            )
            st.plotly_chart(
                fig_nov,
                width="stretch",
                theme="streamlit",
                alt="Exposure-day treatment lift trajectory with exponential decay asymptote",
            )
    else:
        st.info("Novelty & exposure-day decay tracking is disabled for this configuration.")

with tab5:
    hte = report.hte
    if hte is not None and hte.enabled and hte.subgroups:
        ctrl_col, blp_col = st.columns([1.0, 1.3])
        with ctrl_col:
            mult_mode = st.segmented_control(
                "Multiplicity adjustment",
                ["BH-FDR (q-value)", "Holm-Bonferroni", "Raw (Unadjusted)"],
                default="BH-FDR (q-value)",
                required=True,
                key="hte_mult_mode",
            )
        with blp_col:
            if hte.blp_test is not None:
                blp = hte.blp_test
                verdict = (
                    "Real HTE Detected"
                    if blp.heterogeneity_detected
                    else "No Significant Heterogeneity"
                )
                st.metric(
                    f"Chernozhukov BLP Omnibus Test ({hte.dr_backend})",
                    verdict,
                    delta=f"beta_het={blp.beta_het:.4f} (p={blp.het_p_value:.4e})",
                    delta_color="normal" if blp.heterogeneity_detected else "off",
                    border=True,
                )

        sub_df = pd.DataFrame([s.model_dump() for s in hte.subgroups])
        sub_df["label"] = sub_df["segment_col"] + ": " + sub_df["segment_value"]
        sig_col = {
            "BH-FDR (q-value)": "significant_bh_fdr",
            "Holm-Bonferroni": "significant_holm",
            "Raw (Unadjusted)": "significant_raw",
        }[str(mult_mode)]

        h1, h2 = st.columns([1.35, 1.0])
        with h1, st.container(border=True):
            st.subheader("Subgroup forest plot vs DR-Learner CATE", anchor=False)
            colors = ["#059669" if flag else "#94A3B8" for flag in sub_df[sig_col]]
            fig_hte = go.Figure()
            fig_hte.add_trace(
                go.Scatter(
                    x=sub_df["ate"],
                    y=sub_df["label"],
                    error_x=dict(
                        type="data", array=sub_df["ci_high"] - sub_df["ate"], visible=True
                    ),
                    mode="markers",
                    marker=dict(size=10, color=colors),
                    name=f"Subgroup ATE ({mult_mode})",
                )
            )
            if sub_df["dr_cate_mean"].notna().any():
                fig_hte.add_trace(
                    go.Scatter(
                        x=sub_df["dr_cate_mean"],
                        y=sub_df["label"],
                        mode="markers",
                        marker=dict(symbol="diamond", size=9, color="#7C3AED"),
                        name="DR-Learner Mean CATE",
                    )
                )
            fig_hte.add_vline(x=0.0, line_dash="dash", line_color="#0F172A")
            fig_hte.update_layout(
                xaxis_title="Treatment Effect (ATE / CATE)", height=400, margin=dict(t=20, b=20)
            )
            st.plotly_chart(
                fig_hte,
                width="stretch",
                theme="streamlit",
                alt="Subgroup forest plot comparing multiplicity adjustment and DR-Learner CATEs",
            )

        with h2, st.container(border=True):
            st.subheader("DR-Learner CATE uplift distribution", anchor=False)
            if cate_vals:
                fig_cate = go.Figure(go.Histogram(x=cate_vals, nbinsx=40, name="Out-of-fold CATE"))
                fig_cate.add_vline(
                    x=float(np.mean(cate_vals)),
                    line_dash="dash",
                    line_color="#059669",
                    annotation_text="Mean CATE",
                )
                fig_cate.update_layout(
                    xaxis_title="Predicted Individual CATE",
                    yaxis_title="User Count",
                    height=400,
                    margin=dict(t=20, b=20),
                )
                st.plotly_chart(
                    fig_cate,
                    width="stretch",
                    theme="streamlit",
                    alt="Histogram of cross-fitted DR-Learner CATE uplift predictions",
                )
            else:
                st.info("DR-Learner individual predictions unavailable.")

        with st.container(border=True):
            st.subheader("Subgroup multiplicity audit table", anchor=False)
            st.dataframe(
                sub_df[
                    [
                        "segment_col",
                        "segment_value",
                        "n_control",
                        "n_treatment",
                        "ate",
                        "p_raw",
                        "q_bh_fdr",
                        "p_holm",
                        "significant_bh_fdr",
                        "significant_holm",
                        "dr_cate_mean",
                    ]
                ],
                hide_index=True,
                column_config={
                    "ate": st.column_config.NumberColumn("ATE", format="%.5f"),
                    "p_raw": st.column_config.NumberColumn("p_raw", format="%.4g"),
                    "q_bh_fdr": st.column_config.NumberColumn("q_BH", format="%.4g"),
                    "p_holm": st.column_config.NumberColumn("p_Holm", format="%.4g"),
                    "significant_bh_fdr": st.column_config.CheckboxColumn("Sig (BH)"),
                    "significant_holm": st.column_config.CheckboxColumn("Sig (Holm)"),
                    "dr_cate_mean": st.column_config.NumberColumn("DR CATE", format="%.5f"),
                },
                alt="Subgroup lift estimates with BH-FDR and Holm-Bonferroni p-values",
            )
    else:
        st.info("HTE & subgroup discovery is disabled or no eligible segments found.")
