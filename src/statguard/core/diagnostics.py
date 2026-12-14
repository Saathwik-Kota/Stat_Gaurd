"""Experiment integrity diagnostics: SRM, sequential SRM, SMD balance, and winsorization."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import special, stats

from statguard.core.variance import welch_t_test
from statguard.schemas import (
    BalanceCheckResult,
    SequentialSRMPoint,
    SRMResult,
    WinsorizationPoint,
    WinsorizationSensitivityResult,
)


def sequential_srm_monitor(
    exposure_df: pd.DataFrame,
    expected_weights: dict[str, float],
    *,
    alpha: float = 0.001,
    concentration: float = 500.0,
    variant_col: str = "variant",
    control_variant: str = "control",
    treatment_variant: str = "treatment",
) -> tuple[list[SequentialSRMPoint], bool, int | None]:
    """Always-valid sequential SRM monitor via Dirichlet-Multinomial mixture martingale.

    Under H_0: p = w vs H_1: p ~ Dirichlet(kappa * w), the exact Bayes-factor martingale is:
        ln M_t = ln Gamma(kappa) - ln Gamma(kappa + N_t)
                 + sum_j [ln Gamma(alpha_j + n_{t,j}) - ln Gamma(alpha_j) - n_{t,j} * ln w_j]
    By Ville's inequality, P_{H_0}(exists t >= 1: M_t >= 1/alpha) <= alpha.
    """
    total_w = sum(expected_weights.values())
    if abs(total_w - 1.0) > 1e-6:
        raise ValueError(f"expected_weights must sum to 1.0, got {total_w:.6f}.")
    if concentration <= 0.0:
        raise ValueError(f"concentration must be positive, got {concentration}.")

    if "first_exposure_day" in exposure_df.columns and "calendar_day" not in exposure_df.columns:
        entry_df = exposure_df[[variant_col, "first_exposure_day"]].rename(
            columns={"first_exposure_day": "entry_day"}
        )
    elif "user_id" in exposure_df.columns and "calendar_day" in exposure_df.columns:
        entry_df = (
            exposure_df.groupby("user_id", as_index=False)
            .agg(entry_day=("calendar_day", "min"), variant=(variant_col, "first"))
            .rename(columns={"variant": variant_col})
        )
    else:
        raise ValueError(
            "exposure_df must contain ('first_exposure_day', variant_col) "
            "or ('user_id', 'calendar_day', variant_col)."
        )

    variant_names = list(expected_weights.keys())
    weights = np.array([expected_weights[v] for v in variant_names], dtype=np.float64)
    alphas = concentration * weights
    log_gamma_kappa = float(special.gammaln(concentration))
    log_gamma_alphas = special.gammaln(alphas)
    log_weights = np.log(weights)

    daily_counts = (
        entry_df.groupby(["entry_day", variant_col]).size().unstack(fill_value=0).sort_index()
    )
    for name in variant_names:
        if name not in daily_counts.columns:
            daily_counts[name] = 0
    daily_counts = daily_counts[variant_names]

    cum_counts = daily_counts.cumsum()
    day_arr = cum_counts.index.to_numpy(dtype=np.int64)
    counts_matrix = cum_counts.to_numpy(dtype=np.float64)
    ctrl_idx = variant_names.index(control_variant) if control_variant in variant_names else None
    treat_idx = (
        variant_names.index(treatment_variant) if treatment_variant in variant_names else None
    )

    trajectory: list[SequentialSRMPoint] = []
    running_av_p = 1.0
    first_flagged_day: int | None = None

    for day_val, counts in zip(day_arr, counts_matrix, strict=True):
        total_n = float(np.sum(counts))
        log_m = (
            log_gamma_kappa
            - float(special.gammaln(concentration + total_n))
            + float(
                np.sum(special.gammaln(alphas + counts) - log_gamma_alphas - counts * log_weights)
            )
        )
        p_inst = 1.0 if log_m <= 0.0 else math.exp(-min(log_m, 700.0))
        running_av_p = min(running_av_p, p_inst)
        flagged = running_av_p < alpha
        day_int = int(day_val)
        if flagged and first_flagged_day is None:
            first_flagged_day = day_int

        n_ctrl = int(counts[ctrl_idx]) if ctrl_idx is not None else 0
        n_treat = int(counts[treat_idx]) if treat_idx is not None else 0
        total_int = int(total_n)
        share = float(n_treat / total_int) if total_int > 0 else 0.0
        trajectory.append(
            SequentialSRMPoint(
                day=day_int,
                n_control=n_ctrl,
                n_treatment=n_treat,
                total_n=total_int,
                treatment_share=share,
                log_martingale=float(log_m),
                always_valid_p=float(running_av_p),
                flagged=flagged,
            )
        )

    return trajectory, first_flagged_day is None, first_flagged_day


def check_srm(
    observed_counts: dict[str, int],
    expected_weights: dict[str, float],
    *,
    alpha: float = 0.001,
    exposure_df: pd.DataFrame | None = None,
    concentration: float = 500.0,
    control_variant: str = "control",
    treatment_variant: str = "treatment",
) -> SRMResult:
    """Run fixed Pearson Chi-Square SRM test and optional sequential SRM martingale monitor.

    Fixed SRM formula:
        chi2 = sum_j (O_j - E_j)^2 / E_j,   df = k - 1,   fail if p < alpha (default 0.001)
    """
    if set(observed_counts.keys()) != set(expected_weights.keys()):
        raise ValueError("observed_counts and expected_weights must have identical variant keys.")
    total_w = sum(expected_weights.values())
    if abs(total_w - 1.0) > 1e-6:
        raise ValueError(f"expected_weights must sum to 1.0, got {total_w:.6f}.")

    keys = list(expected_weights.keys())
    obs = np.array([observed_counts[k] for k in keys], dtype=np.float64)
    total_n = float(np.sum(obs))
    if total_n <= 0.0:
        raise ValueError("Total observed count must be positive for SRM check.")

    exp = np.array([expected_weights[k] * total_n for k in keys], dtype=np.float64)
    chi2_res = stats.chisquare(f_obs=obs, f_exp=exp)
    chi2_stat = float(chi2_res.statistic)
    p_value = float(chi2_res.pvalue)
    passed = p_value >= alpha

    seq_traj: list[SequentialSRMPoint] = []
    seq_passed = True
    first_flagged: int | None = None
    if exposure_df is not None and not exposure_df.empty:
        seq_traj, seq_passed, first_flagged = sequential_srm_monitor(
            exposure_df,
            expected_weights=expected_weights,
            alpha=alpha,
            concentration=concentration,
            control_variant=control_variant,
            treatment_variant=treatment_variant,
        )

    return SRMResult(
        observed_counts={k: int(observed_counts[k]) for k in keys},
        expected_counts={k: float(expected_weights[k] * total_n) for k in keys},
        chi2_stat=chi2_stat,
        p_value=p_value,
        alpha=alpha,
        passed=passed,
        sequential_passed=seq_passed,
        first_flagged_day=first_flagged,
        sequential_trajectory=seq_traj,
    )


def check_covariate_balance(
    df: pd.DataFrame,
    covariate_cols: Sequence[str],
    *,
    variant_col: str = "variant",
    control_variant: str = "control",
    treatment_variant: str = "treatment",
    threshold: float = 0.1,
) -> BalanceCheckResult:
    """Compute Standardized Mean Difference (SMD) across pre-experiment covariates.

    Formula:
        SMD_j = (mean_treat_j - mean_ctrl_j) / sqrt((var_treat_j + var_ctrl_j) / 2)
    Flags any covariate with |SMD_j| > threshold (default 0.1).
    """
    ctrl_df = df[df[variant_col] == control_variant]
    treat_df = df[df[variant_col] == treatment_variant]
    if len(ctrl_df) < 2 or len(treat_df) < 2:
        raise ValueError("Both control and treatment require >= 2 observations for SMD.")

    smds: dict[str, float] = {}
    flagged: list[str] = []

    for col in covariate_cols:
        if col not in df.columns:
            raise KeyError(f"Covariate column '{col}' missing from DataFrame.")
        xc = pd.to_numeric(ctrl_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        xt = pd.to_numeric(treat_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if xc.size < 2 or xt.size < 2:
            smds[col] = 0.0
            continue
        diff = float(np.mean(xt) - np.mean(xc))
        pooled_sd = math.sqrt((float(np.var(xt, ddof=1)) + float(np.var(xc, ddof=1))) / 2.0)
        if pooled_sd <= 1e-15:
            smd = 0.0 if abs(diff) <= 1e-15 else math.copysign(float("inf"), diff)
        else:
            smd = diff / pooled_sd
        smds[col] = float(smd)
        if abs(smd) > threshold:
            flagged.append(col)

    max_abs = max((abs(v) for v in smds.values()), default=0.0)
    return BalanceCheckResult(
        covariate_smds=smds,
        flagged_covariates=flagged,
        max_abs_smd=float(max_abs),
        threshold=threshold,
        passed=len(flagged) == 0,
    )


def winsorization_sensitivity(
    y_ctrl: npt.NDArray[np.float64],
    y_treat: npt.NDArray[np.float64],
    *,
    quantiles: Sequence[float] = (0.995, 0.99),
    alpha: float = 0.05,
) -> WinsorizationSensitivityResult:
    """Compare raw ATE/SE against pooled-quantile upper-winsorized estimates.

    Pooled quantiles preserve symmetric tail capping across control and treatment arms.
    """
    yc = np.asarray(y_ctrl, dtype=np.float64)
    yt = np.asarray(y_treat, dtype=np.float64)
    raw_ate, raw_se, raw_p, raw_ci = welch_t_test(yc, yt, alpha=alpha)

    points: list[WinsorizationPoint] = [
        WinsorizationPoint(
            label="raw",
            quantile=None,
            threshold_value=None,
            ate=float(raw_ate),
            se=float(raw_se),
            p_value=float(raw_p),
            ci_low=float(raw_ci[0]),
            ci_high=float(raw_ci[1]),
            ate_shift_pct=0.0,
            se_reduction_pct=0.0,
        )
    ]

    pooled = np.concatenate([yc, yt])
    raw_sig = raw_p < alpha
    sig_flipped = False
    sign_flipped = False

    for q in sorted(quantiles, reverse=True):
        if not (0.5 < q < 1.0):
            raise ValueError(f"Winsorization quantile must lie in (0.5, 1.0), got {q}.")
        cap = float(np.quantile(pooled, q))
        yc_w = np.minimum(yc, cap)
        yt_w = np.minimum(yt, cap)
        ate_w, se_w, p_w, ci_w = welch_t_test(yc_w, yt_w, alpha=alpha)

        shift_pct = ((ate_w - raw_ate) / abs(raw_ate) * 100.0) if abs(raw_ate) > 1e-12 else 0.0
        se_red_pct = ((1.0 - se_w / raw_se) * 100.0) if raw_se > 1e-15 else 0.0
        if (p_w < alpha) != raw_sig:
            sig_flipped = True
        if abs(raw_ate) > 1e-12 and abs(ate_w) > 1e-12 and (raw_ate * ate_w < 0.0):
            sign_flipped = True

        points.append(
            WinsorizationPoint(
                label=f"p{q * 100:.1f}",
                quantile=float(q),
                threshold_value=cap,
                ate=float(ate_w),
                se=float(se_w),
                p_value=float(p_w),
                ci_low=float(ci_w[0]),
                ci_high=float(ci_w[1]),
                ate_shift_pct=float(shift_pct),
                se_reduction_pct=float(se_red_pct),
            )
        )

    return WinsorizationSensitivityResult(
        raw_ate=float(raw_ate),
        raw_se=float(raw_se),
        points=points,
        significance_flipped=sig_flipped,
        sign_flipped=sign_flipped,
    )
