"""Exposure-day cohort tracking and exponential novelty/primacy decay diagnostics."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import optimize, stats

from statguard.core.variance import welch_t_test
from statguard.schemas import NoveltyConfig, NoveltyDayPoint, NoveltyResult


def _exp_decay(
    d: npt.NDArray[np.float64], tau_inf: float, delta_0: float, lam: float
) -> npt.NDArray[np.float64]:
    """Exponential decay curve: tau(d) = tau_inf + delta_0 * exp(-lambda * d)."""
    return (tau_inf + delta_0 * np.exp(-lam * d)).astype(np.float64)


def analyze_novelty(
    users_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    *,
    daily_metric_col: str,
    config: NoveltyConfig | None = None,
    variant_col: str = "variant",
    control_variant: str = "control",
    treatment_variant: str = "treatment",
) -> NoveltyResult:
    """Estimate exposure-day cohort lift trajectory and fit exponential decay curve.

    Aligns users by ``exposure_day = calendar_day - first_exposure_day`` (separate from
    calendar date) across the full eligible cohort at each exposure day d, then fits:
        tau(d) = tau_inf + delta_0 * exp(-lambda * d)
    using weighted nonlinear least squares with linear fallback.
    """
    cfg = config or NoveltyConfig()
    if not cfg.enabled:
        return NoveltyResult(
            enabled=False,
            n_exposure_days=0,
            tau_inf=0.0,
            delta_0=0.0,
            decay_lambda=0.0,
            half_life_days=None,
            delta_0_p_value=1.0,
            early_lift=0.0,
            late_lift=0.0,
            remaining_transient_ratio=0.0,
            novelty_detected=False,
            is_stabilized=True,
            fit_method="insufficient_days",
            trajectory=[],
        )

    sub_users = users_df[users_df[variant_col].isin([control_variant, treatment_variant])].copy()
    sub_users["user_id"] = sub_users["user_id"].astype(str)
    sub_users = sub_users.sort_values("user_id").reset_index(drop=True)
    user_ids = sub_users["user_id"].to_numpy()
    uid_to_idx = {str(uid): idx for idx, uid in enumerate(user_ids)}

    is_treat = (sub_users[variant_col] == treatment_variant).to_numpy(dtype=np.bool_)
    first_day = sub_users["first_exposure_day"].to_numpy(dtype=np.int32)

    sub_daily = daily_df[daily_df[variant_col].isin([control_variant, treatment_variant])].copy()
    sub_daily["user_id"] = sub_daily["user_id"].astype(str)
    if sub_daily.empty:
        raise ValueError("daily_df contains no observations for novelty analysis.")

    max_cal_day = int(sub_daily["calendar_day"].max())
    max_possible_exp = max(0, int(max_cal_day - int(first_day.min())))
    exp_groups = sub_daily.groupby("exposure_day")

    trajectory: list[NoveltyDayPoint] = []
    for d in range(max_possible_exp + 1):
        # Eligible users who have reached exposure day d by experiment end (avoids selection bias).
        eligible = (max_cal_day - first_day) >= d
        ctrl_mask = eligible & (~is_treat)
        treat_mask = eligible & is_treat
        n0 = int(np.sum(ctrl_mask))
        n1 = int(np.sum(treat_mask))
        if n0 < 10 or n1 < 10:
            continue

        day_vals = np.zeros(len(user_ids), dtype=np.float64)
        if d in exp_groups.groups:
            sl = exp_groups.get_group(d)
            d_uids = sl["user_id"].to_numpy()
            d_v = pd.to_numeric(sl[daily_metric_col], errors="raise").to_numpy(dtype=np.float64)
            mapped = np.fromiter(
                (uid_to_idx.get(str(u), -1) for u in d_uids), dtype=np.int64, count=len(d_uids)
            )
            valid = mapped >= 0
            np.add.at(day_vals, mapped[valid], d_v[valid])

        lift, se, _, ci = welch_t_test(day_vals[ctrl_mask], day_vals[treat_mask], alpha=cfg.alpha)
        trajectory.append(
            NoveltyDayPoint(
                exposure_day=int(d),
                n_control=n0,
                n_treatment=n1,
                lift=float(lift),
                se=float(se),
                ci_low=float(ci[0]),
                ci_high=float(ci[1]),
            )
        )

    n_days = len(trajectory)
    if n_days < 4:
        avg_lift = float(np.mean([p.lift for p in trajectory])) if n_days > 0 else 0.0
        return NoveltyResult(
            enabled=True,
            n_exposure_days=n_days,
            tau_inf=avg_lift,
            delta_0=0.0,
            decay_lambda=0.0,
            half_life_days=None,
            delta_0_p_value=1.0,
            early_lift=avg_lift,
            late_lift=avg_lift,
            remaining_transient_ratio=0.0,
            novelty_detected=False,
            is_stabilized=n_days >= cfg.min_exposure_days,
            fit_method="insufficient_days",
            trajectory=trajectory,
        )

    # Exclude Day 0 arrival-day conditioning spike when sufficient post-entry days exist.
    fit_pts = [p for p in trajectory if p.exposure_day >= 1] if n_days >= 6 else trajectory
    n_fit = len(fit_pts)

    d_arr = np.array([p.exposure_day for p in fit_pts], dtype=np.float64)
    y_arr = np.array([p.lift for p in fit_pts], dtype=np.float64)
    se_arr = np.maximum(np.array([p.se for p in fit_pts], dtype=np.float64), 1e-6)

    early_k = max(1, min(3, n_fit // 3))
    late_k = max(1, n_fit // 3)
    early_lift = float(np.mean(y_arr[:early_k]))
    late_lift = float(np.mean(y_arr[-late_k:]))
    early_se = math.sqrt(float(np.sum(se_arr[:early_k] ** 2))) / float(early_k)
    late_se = math.sqrt(float(np.sum(se_arr[-late_k:] ** 2))) / float(late_k)

    # Early-vs-late two-window difference test using exact exposure-day SEs.
    diff_se = math.sqrt(early_se**2 + late_se**2)
    early_late_p = (
        float(2.0 * stats.norm.sf(abs(early_lift - late_lift) / diff_se))
        if diff_se > 1e-12
        else 1.0
    )

    fit_method: Literal["exponential_curve", "linear_fallback"] = "exponential_curve"
    tau_inf = late_lift
    delta_0 = early_lift - late_lift
    decay_lambda = 0.25
    delta_p = early_late_p

    try:
        p0 = [late_lift, early_lift - late_lift, 0.25]
        y_scale = max(float(np.max(np.abs(y_arr))), 0.01)
        bounds = (
            [-2.0 * y_scale, -3.0 * y_scale, 0.03],
            [2.0 * y_scale, 3.0 * y_scale, 3.0],
        )
        popt, _ = optimize.curve_fit(
            _exp_decay,
            d_arr,
            y_arr,
            p0=p0,
            sigma=se_arr,
            absolute_sigma=True,
            bounds=bounds,
            maxfev=5_000,
        )
        tau_inf = float(popt[0])
        delta_0 = float(popt[1])
        decay_lambda = float(popt[2])
    except (RuntimeError, ValueError):
        fit_method = "linear_fallback"
        weights = 1.0 / (se_arr**2)
        w_sum = float(np.sum(weights))
        d_bar = float(np.sum(weights * d_arr) / w_sum)
        y_bar = float(np.sum(weights * y_arr) / w_sum)
        denom = float(np.sum(weights * ((d_arr - d_bar) ** 2)))
        slope = (
            float(np.sum(weights * (d_arr - d_bar) * (y_arr - y_bar)) / denom) if denom > 0 else 0.0
        )
        intercept = y_bar - slope * d_bar
        tau_inf = late_lift
        delta_0 = intercept - late_lift
        decay_lambda = 0.25 if abs(delta_0) > 1e-12 else 0.0

    d_max = float(d_arr[-1])
    remaining_abs = abs(delta_0 * math.exp(-decay_lambda * d_max)) if decay_lambda > 0.0 else 0.0
    ref_scale = max(abs(tau_inf), late_se, 1e-8)
    remaining_ratio = remaining_abs / ref_scale
    half_life = (math.log(2.0) / decay_lambda) if decay_lambda > 1e-4 else None

    novelty_detected = bool(delta_p < cfg.alpha and abs(early_lift - late_lift) > 0.5 * diff_se)
    if not novelty_detected:
        is_stabilized = n_days >= cfg.min_exposure_days
    else:
        is_stabilized = bool(
            n_days >= cfg.min_exposure_days
            and remaining_ratio <= cfg.stabilization_threshold_ratio
            and remaining_abs <= 0.75 * late_se
        )

    return NoveltyResult(
        enabled=True,
        n_exposure_days=n_days,
        tau_inf=float(tau_inf),
        delta_0=float(delta_0),
        decay_lambda=float(decay_lambda),
        half_life_days=float(half_life) if half_life is not None else None,
        delta_0_p_value=float(delta_p),
        early_lift=early_lift,
        late_lift=late_lift,
        remaining_transient_ratio=float(remaining_ratio),
        novelty_detected=novelty_detected,
        is_stabilized=is_stabilized,
        fit_method=fit_method,
        trajectory=trajectory,
    )
