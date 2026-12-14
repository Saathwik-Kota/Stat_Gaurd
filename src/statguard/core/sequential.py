"""Peek-safe sequential inference: Johari mSPRT and Lan-DeMets Group Sequential Testing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import optimize, stats

from statguard.core.variance import (
    _arm_ratio_variance,
    cross_fit_cupac_predictions,
    cuped_adjust_arrays,
)
from statguard.schemas import (
    SequentialConfig,
    SequentialMethod,
    SequentialResult,
    SequentialStep,
    VarianceReductionConfig,
)


def lan_demets_alpha_spent(
    info_fraction: float,
    alpha: float = 0.05,
    spending: Literal["obf", "pocock"] = "obf",
) -> float:
    """Evaluate cumulative Lan-DeMets alpha spending at information fraction t in [0, 1].

    Formulas:
        O'Brien-Fleming: alpha_OBF(t) = 2 * (1 - Phi(z_{1 - alpha/2} / sqrt(t)))
        Pocock:          alpha_Pocock(t) = alpha * ln(1 + (e - 1) * t)
    """
    t = min(max(float(info_fraction), 0.0), 1.0)
    if t <= 0.0:
        return 0.0
    if spending == "obf":
        z_crit = float(stats.norm.isf(alpha / 2.0))
        return float(min(alpha, 2.0 * stats.norm.sf(z_crit / math.sqrt(t))))
    if spending == "pocock":
        return float(min(alpha, alpha * math.log(1.0 + (math.e - 1.0) * t)))
    raise ValueError(f"Unknown spending function '{spending}'. Use 'obf' or 'pocock'.")


def compute_gst_boundaries(
    info_fractions: Sequence[float] | npt.NDArray[np.float64],
    alpha: float = 0.05,
    spending: Literal["obf", "pocock"] = "obf",
    grid_size: int = 401,
) -> npt.NDArray[np.float64]:
    """Compute exact two-sided Lan-DeMets critical Z-boundaries via recursive Brownian quadrature.

    Tracks the continuation sub-density f_{k-1}(u) of Z_{k-1} over [-c_{k-1}, c_{k-1}]
    and solves for c_k using independent normal increments:
        Z_k | (Z_{k-1} = u) ~ N(u * sqrt(t_{k-1}/t_k), (t_k - t_{k-1}) / t_k)
    so cumulative exit probability across all looks matches alpha accurately.
    """
    t_arr = np.asarray(info_fractions, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size == 0:
        raise ValueError("info_fractions must be a non-empty 1D sequence.")
    if np.any(t_arr <= 0.0) or np.any(t_arr > 1.0) or np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("info_fractions must be strictly increasing in (0, 1].")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}.")

    k_looks = t_arr.size
    boundaries = np.empty(k_looks, dtype=np.float64)
    spent = np.array(
        [lan_demets_alpha_spent(float(t), alpha=alpha, spending=spending) for t in t_arr],
        dtype=np.float64,
    )
    inc_alpha = np.empty(k_looks, dtype=np.float64)
    inc_alpha[0] = spent[0]
    if k_looks > 1:
        inc_alpha[1:] = np.maximum(np.diff(spent), 0.0)

    # Look 0: exact two-sided standard normal critical value.
    c0 = 8.5 if inc_alpha[0] <= 1e-16 else float(stats.norm.isf(inc_alpha[0] / 2.0))
    boundaries[0] = c0

    if k_looks == 1:
        return boundaries

    # Initialize trapezoidal quadrature grid on [-c0, c0].
    u_grid = np.linspace(-c0, c0, grid_size, dtype=np.float64)
    du = float(u_grid[1] - u_grid[0])
    weights = np.full(grid_size, du, dtype=np.float64)
    weights[0] *= 0.5
    weights[-1] *= 0.5
    sub_density = stats.norm.pdf(u_grid)

    for k in range(1, k_looks):
        pi_k = float(inc_alpha[k])
        if pi_k <= 1e-16:
            ck = 8.5
        else:
            r_k = math.sqrt(float(t_arr[k - 1] / t_arr[k]))
            sigma_k = math.sqrt(float((t_arr[k] - t_arr[k - 1]) / t_arr[k]))
            w_dens = weights * sub_density
            mean_u = r_k * u_grid

            def _exit_prob(
                c_val: float,
                wd: npt.NDArray[np.float64] = w_dens,
                mu: npt.NDArray[np.float64] = mean_u,
                sk: float = sigma_k,
            ) -> float:
                upper_tail = stats.norm.sf((c_val - mu) / sk)
                lower_tail = stats.norm.sf((c_val + mu) / sk)
                return float(np.dot(wd, upper_tail + lower_tail))

            max_possible = float(np.sum(w_dens))
            if pi_k >= max_possible:
                ck = 0.01
            elif _exit_prob(10.0) >= pi_k:
                ck = 10.0
            else:
                ck = float(
                    optimize.brentq(
                        lambda c, pk=pi_k, fn=_exit_prob: fn(c) - pk,
                        0.01,
                        10.0,
                        xtol=1e-7,
                    )
                )

        boundaries[k] = ck

        # Propagate continuation density onto [-ck, ck] for subsequent looks.
        if k < k_looks - 1:
            r_k = math.sqrt(float(t_arr[k - 1] / t_arr[k]))
            sigma_k = math.sqrt(float((t_arr[k] - t_arr[k - 1]) / t_arr[k]))
            v_grid = np.linspace(-ck, ck, grid_size, dtype=np.float64)
            dv = float(v_grid[1] - v_grid[0])
            w_dens = weights * sub_density
            # Kernel matrix K[m, j] = phi((v_m - r_k * u_j) / sigma_k) / sigma_k.
            diff_mat = (v_grid[:, None] - r_k * u_grid[None, :]) / sigma_k
            kernel = stats.norm.pdf(diff_mat) / sigma_k
            sub_density = kernel @ w_dens
            u_grid = v_grid
            weights = np.full(grid_size, dv, dtype=np.float64)
            weights[0] *= 0.5
            weights[-1] *= 0.5

    return boundaries


def msprt_step(
    diff: float,
    se2: float,
    tau2: float,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Evaluate single-step Johari mSPRT mixture likelihood ratio, p-value, and CS half-width.

    Formulas (Johari et al., KDD 2017):
        Lambda_t = sqrt(v_t / (v_t + tau^2)) * exp((tau^2 * D_hat^2) / (2 * v_t * (v_t + tau^2)))
        p_inst   = min(1, 1 / Lambda_t)
        w_t      = sqrt((v_t * (v_t + tau^2) / tau^2) * [ln((v_t + tau^2) / v_t) - 2 * ln(alpha)])
    Returns ``(log_lambda, p_instant, half_width)``.
    """
    if se2 <= 1e-18 or tau2 <= 1e-18:
        return 0.0, 1.0, 0.0

    ratio = se2 / (se2 + tau2)
    log_lambda = 0.5 * math.log(ratio) + (tau2 * (diff**2)) / (2.0 * se2 * (se2 + tau2))
    p_inst = 1.0 if log_lambda <= 0.0 else math.exp(-min(log_lambda, 700.0))

    inside = max(0.0, math.log((se2 + tau2) / se2) - 2.0 * math.log(alpha))
    half_width = math.sqrt((se2 * (se2 + tau2) / tau2) * inside)
    return log_lambda, min(1.0, p_inst), half_width


def evaluate_sequential_summary_trajectory(
    calendar_days: Sequence[int],
    n_ctrl_seq: Sequence[int],
    n_treat_seq: Sequence[int],
    mean_ctrl_seq: Sequence[float],
    mean_treat_seq: Sequence[float],
    var_ctrl_seq: Sequence[float],
    var_treat_seq: Sequence[float],
    *,
    method: SequentialMethod = "msprt",
    alpha: float = 0.05,
    mixing_variance: float | None = None,
    planned_looks: int | None = None,
    min_sample_per_arm: int = 30,
) -> SequentialResult:
    """Evaluate sequential inference from cumulative daily summary statistics.

    Supports ``msprt``, ``gst_obf``, ``gst_pocock``, and ``fixed`` alongside per-day
    naive fixed-horizon Welch p-values and CIs for direct peeking diagnostics.
    """
    n_steps = len(calendar_days)
    if n_steps == 0:
        raise ValueError("Sequential trajectory requires at least 1 step.")

    # Auto-calibrate scale-invariant mSPRT mixing variance at first burn-in look.
    tau2 = mixing_variance
    if tau2 is None:
        for i in range(n_steps):
            if n_ctrl_seq[i] >= min_sample_per_arm and n_treat_seq[i] >= min_sample_per_arm:
                unit_var = max(var_ctrl_seq[i] + var_treat_seq[i], 1e-8)
                tau2 = (0.10**2) * unit_var
                break
        if tau2 is None:
            unit_var = max(var_ctrl_seq[-1] + var_treat_seq[-1], 1e-8)
            tau2 = (0.10**2) * unit_var

    # Precompute Lan-DeMets GST boundaries on eligible information fractions.
    gst_boundaries: dict[int, float] = {}
    if method in ("gst_obf", "gst_pocock"):
        spending_mode: Literal["obf", "pocock"] = "obf" if method == "gst_obf" else "pocock"
        eligible_idx = [
            i
            for i in range(n_steps)
            if n_ctrl_seq[i] >= min_sample_per_arm and n_treat_seq[i] >= min_sample_per_arm
        ]
        if eligible_idx:
            total_final = max(n_ctrl_seq[-1] + n_treat_seq[-1], 1)
            raw_fracs = [
                min(1.0, (n_ctrl_seq[i] + n_treat_seq[i]) / float(total_final))
                for i in eligible_idx
            ]
            # Ensure strictly increasing fractions (in case final days had 0 new users).
            if (
                planned_looks
                and planned_looks >= len(eligible_idx)
                and len(set(raw_fracs)) < len(raw_fracs)
            ):
                fracs = [float(k + 1) / float(len(eligible_idx)) for k in range(len(eligible_idx))]
            else:
                dedup_fracs: list[float] = []
                for idx_k, frac in enumerate(raw_fracs):
                    min_next = (dedup_fracs[-1] + 1e-4) if dedup_fracs else max(frac, 1e-3)
                    max_rem = 1.0 - 1e-4 * (len(raw_fracs) - 1 - idx_k)
                    dedup_fracs.append(min(max(frac, min_next), max_rem))
                dedup_fracs[-1] = min(1.0, max(dedup_fracs[-1], 1e-3))
                fracs = dedup_fracs
            b_arr = compute_gst_boundaries(fracs, alpha=alpha, spending=spending_mode)
            gst_boundaries = {idx_pos: float(b_arr[k]) for k, idx_pos in enumerate(eligible_idx)}

    z_naive_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    running_av_p = 1.0
    run_cs_low = -float("inf")
    run_cs_high = float("inf")
    first_crossing_day: int | None = None
    naive_first_crossing_day: int | None = None
    gst_crossed_ever = False
    gst_first_direction: Literal["positive", "negative", "neutral"] = "neutral"

    trajectory: list[SequentialStep] = []

    for i in range(n_steps):
        day = int(calendar_days[i])
        n0 = int(n_ctrl_seq[i])
        n1 = int(n_treat_seq[i])
        diff = float(mean_treat_seq[i] - mean_ctrl_seq[i])
        se2 = (var_ctrl_seq[i] / max(n0, 1)) + (var_treat_seq[i] / max(n1, 1))
        se = math.sqrt(max(se2, 0.0))

        if se > 1e-15 and n0 >= 2 and n1 >= 2:
            z_stat = diff / se
            naive_p = float(2.0 * stats.norm.sf(abs(z_stat)))
        else:
            z_stat = 0.0
            naive_p = 1.0

        naive_low = diff - z_naive_crit * se
        naive_high = diff + z_naive_crit * se
        if (
            n0 >= min_sample_per_arm
            and n1 >= min_sample_per_arm
            and naive_p < alpha
            and naive_first_crossing_day is None
        ):
            naive_first_crossing_day = day

        eligible = n0 >= min_sample_per_arm and n1 >= min_sample_per_arm and se > 1e-15
        if eligible:
            _, p_inst, half_w = msprt_step(diff, se2, tau2, alpha=alpha)
            running_av_p = min(running_av_p, p_inst)
            cand_low = diff - half_w
            cand_high = diff + half_w
            next_low = max(run_cs_low, cand_low)
            next_high = min(run_cs_high, cand_high)
            if next_low <= next_high:
                run_cs_low, run_cs_high = next_low, next_high
            else:
                run_cs_low, run_cs_high = cand_low, cand_high
        else:
            cs_low_out = naive_low if math.isinf(run_cs_low) else run_cs_low
            cs_high_out = naive_high if math.isinf(run_cs_high) else run_cs_high

        if eligible:
            cs_low_out = run_cs_low
            cs_high_out = run_cs_high

        gst_bound = gst_boundaries.get(i)
        if method == "msprt":
            crossed = eligible and (running_av_p <= alpha)
        elif method in ("gst_obf", "gst_pocock"):
            crossed = bool(eligible and gst_bound is not None and abs(z_stat) >= gst_bound)
            if crossed and not gst_crossed_ever:
                gst_crossed_ever = True
                gst_first_direction = "positive" if z_stat > 0.0 else "negative"
        else:  # fixed
            crossed = bool(i == n_steps - 1 and eligible and naive_p < alpha)

        if crossed and first_crossing_day is None:
            first_crossing_day = day

        trajectory.append(
            SequentialStep(
                step=i + 1,
                calendar_day=day,
                n_control=n0,
                n_treatment=n1,
                estimate=diff,
                raw_se=se,
                naive_p_value=naive_p,
                naive_ci_low=naive_low,
                naive_ci_high=naive_high,
                always_valid_p=float(running_av_p),
                cs_low=float(cs_low_out),
                cs_high=float(cs_high_out),
                gst_z_stat=float(z_stat) if gst_bound is not None else None,
                gst_boundary=gst_bound,
                crossed=crossed,
            )
        )

    last = trajectory[-1]
    if method == "msprt":
        significant = last.always_valid_p <= alpha
        final_ci = (last.cs_low, last.cs_high)
        final_p = last.always_valid_p
        if significant:
            direction: Literal["positive", "negative", "neutral"] = (
                "positive" if last.cs_low > 0.0 or last.estimate > 0.0 else "negative"
            )
        else:
            direction = "neutral"
    elif method in ("gst_obf", "gst_pocock"):
        significant = gst_crossed_ever
        z_final_b = last.gst_boundary if last.gst_boundary is not None else z_naive_crit
        final_ci = (
            last.estimate - z_final_b * last.raw_se,
            last.estimate + z_final_b * last.raw_se,
        )
        final_p = last.naive_p_value
        direction = gst_first_direction if significant else "neutral"
    else:
        significant = last.naive_p_value < alpha
        final_ci = (last.naive_ci_low, last.naive_ci_high)
        final_p = last.naive_p_value
        if significant:
            direction = "positive" if last.estimate > 0.0 else "negative"
        else:
            direction = "neutral"

    return SequentialResult(
        method=method,
        alpha=alpha,
        significant=significant,
        direction=direction,
        first_crossing_day=first_crossing_day,
        naive_first_crossing_day=naive_first_crossing_day,
        final_estimate=last.estimate,
        final_ci=final_ci,
        final_p_value=final_p,
        trajectory=trajectory,
    )


def run_sequential_analysis(
    users_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    *,
    daily_metric_col: str,
    seq_config: SequentialConfig,
    vr_config: VarianceReductionConfig | None = None,
    cuped_covariate: str | None = None,
    daily_denominator_col: str | None = None,
    variant_col: str = "variant",
    control_variant: str = "control",
    treatment_variant: str = "treatment",
    is_binary_any_day: bool = False,
) -> SequentialResult:
    """Replay cumulative daily metrics from longitudinal panels with optional CUPED/CUPAC+mSPRT.

    At each calendar day c:
      1. Identify all exposed users with ``first_exposure_day <= c``.
      2. Compute cumulative per-user outcome up to day c (0 for days without events).
      3. For ratio metrics (``daily_denominator_col`` provided), apply Multivariate Delta Method
         per arm on cumulative totals; otherwise apply optional pooled-theta CUPED / out-of-fold
         CUPAC residuals using strictly pre-experiment covariates.
      4. Feed cumulative arm counts, means, and variances into mSPRT / Lan-DeMets GST.
    """
    sub_users = users_df[users_df[variant_col].isin([control_variant, treatment_variant])].copy()
    sub_users["user_id"] = sub_users["user_id"].astype(str)
    sub_users = sub_users.sort_values("user_id").reset_index(drop=True)
    user_ids = sub_users["user_id"].to_numpy()
    uid_to_idx = {str(uid): idx for idx, uid in enumerate(user_ids)}

    is_treat_all = (sub_users[variant_col] == treatment_variant).to_numpy(dtype=np.bool_)
    first_day_all = sub_users["first_exposure_day"].to_numpy(dtype=np.int32)

    sub_daily = daily_df[daily_df[variant_col].isin([control_variant, treatment_variant])].copy()
    sub_daily["user_id"] = sub_daily["user_id"].astype(str)
    cal_days = sorted(int(d) for d in sub_daily["calendar_day"].unique())
    if not cal_days:
        raise ValueError("daily_df contains no calendar_day observations.")

    # Precompute strictly pre-experiment covariate vector for non-ratio variance reduction.
    use_vr = (
        daily_denominator_col is None
        and seq_config.use_variance_reduction
        and vr_config is not None
        and vr_config.method != "none"
    )
    cov_vec: npt.NDArray[np.float64] | None = None
    if use_vr and vr_config is not None:
        if vr_config.method == "cuped":
            cov_col = cuped_covariate or vr_config.covariate_cols[0]
            cov_vec = pd.to_numeric(sub_users[cov_col], errors="raise").to_numpy(dtype=np.float64)
        elif vr_config.method in ("cupac_ridge", "cupac_lightgbm"):
            agg_tot = (
                sub_daily.groupby("user_id")[daily_metric_col].max()
                if is_binary_any_day
                else sub_daily.groupby("user_id")[daily_metric_col].sum()
            )
            y_full = sub_users["user_id"].map(agg_tot).fillna(0.0).to_numpy(dtype=np.float64)
            cov_vec = cross_fit_cupac_predictions(
                sub_users[vr_config.covariate_cols],
                y_full,
                is_treat_all,
                method=vr_config.method,
                n_folds=vr_config.n_folds,
                random_state=vr_config.random_state,
            )

    cum_metric = np.zeros(len(user_ids), dtype=np.float64)
    cum_denom = np.zeros(len(user_ids), dtype=np.float64) if daily_denominator_col else None
    day_groups = sub_daily.groupby("calendar_day")

    days_out: list[int] = []
    n_ctrl_seq: list[int] = []
    n_treat_seq: list[int] = []
    mean_ctrl_seq: list[float] = []
    mean_treat_seq: list[float] = []
    var_ctrl_seq: list[float] = []
    var_treat_seq: list[float] = []

    for c_day in cal_days:
        if c_day in day_groups.groups:
            day_slice = day_groups.get_group(c_day)
            d_uids = day_slice["user_id"].to_numpy()
            d_vals = pd.to_numeric(day_slice[daily_metric_col], errors="raise").to_numpy(
                dtype=np.float64
            )
            mapped_idx = np.fromiter(
                (uid_to_idx.get(str(u), -1) for u in d_uids), dtype=np.int64, count=len(d_uids)
            )
            valid_mask = mapped_idx >= 0
            idx_valid = mapped_idx[valid_mask]
            vals_valid = d_vals[valid_mask]
            if is_binary_any_day:
                np.maximum.at(cum_metric, idx_valid, vals_valid)
            else:
                np.add.at(cum_metric, idx_valid, vals_valid)
            if cum_denom is not None and daily_denominator_col is not None:
                d_den = pd.to_numeric(day_slice[daily_denominator_col], errors="raise").to_numpy(
                    dtype=np.float64
                )
                np.add.at(cum_denom, idx_valid, d_den[valid_mask])

        exposed = first_day_all <= c_day
        ctrl_mask = exposed & (~is_treat_all)
        treat_mask = exposed & is_treat_all
        n0 = int(np.sum(ctrl_mask))
        n1 = int(np.sum(treat_mask))

        yc = cum_metric[ctrl_mask]
        yt = cum_metric[treat_mask]

        days_out.append(c_day)
        n_ctrl_seq.append(n0)
        n_treat_seq.append(n1)

        if cum_denom is not None:
            xc = cum_denom[ctrl_mask]
            xt = cum_denom[treat_mask]
            if n0 >= 2 and n1 >= 2 and float(np.mean(xc)) > 0.0 and float(np.mean(xt)) > 0.0:
                r0, vr0 = _arm_ratio_variance(yc, xc)
                r1, vr1 = _arm_ratio_variance(yt, xt)
                mean_ctrl_seq.append(r0)
                mean_treat_seq.append(r1)
                var_ctrl_seq.append(vr0 * float(n0))
                var_treat_seq.append(vr1 * float(n1))
            else:
                mean_ctrl_seq.append(0.0)
                mean_treat_seq.append(0.0)
                var_ctrl_seq.append(0.0)
                var_treat_seq.append(0.0)
            continue

        if cov_vec is not None and n0 >= 2 and n1 >= 2:
            yc_adj, yt_adj, _ = cuped_adjust_arrays(yc, yt, cov_vec[ctrl_mask], cov_vec[treat_mask])
        else:
            yc_adj, yt_adj = yc, yt

        mean_ctrl_seq.append(float(np.mean(yc_adj)) if n0 > 0 else 0.0)
        mean_treat_seq.append(float(np.mean(yt_adj)) if n1 > 0 else 0.0)
        var_ctrl_seq.append(float(np.var(yc_adj, ddof=1)) if n0 > 1 else 0.0)
        var_treat_seq.append(float(np.var(yt_adj, ddof=1)) if n1 > 1 else 0.0)

    return evaluate_sequential_summary_trajectory(
        calendar_days=days_out,
        n_ctrl_seq=n_ctrl_seq,
        n_treat_seq=n_treat_seq,
        mean_ctrl_seq=mean_ctrl_seq,
        mean_treat_seq=mean_treat_seq,
        var_ctrl_seq=var_ctrl_seq,
        var_treat_seq=var_treat_seq,
        method=seq_config.method,
        alpha=seq_config.alpha,
        mixing_variance=seq_config.mixing_variance,
        planned_looks=seq_config.planned_looks,
        min_sample_per_arm=seq_config.min_sample_per_arm,
    )
