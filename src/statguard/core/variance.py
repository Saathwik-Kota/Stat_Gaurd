"""Variance reduction (CUPED, cross-fitted CUPAC) and Multivariate Delta Method ratio engine."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from lightgbm import LGBMRegressor
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from statguard.schemas import (
    RatioMetricResult,
    VarianceReductionConfig,
    VarianceReductionMethod,
    VarianceReductionResult,
    _validate_pre_covariates,
)


def welch_t_test(
    y_ctrl: npt.NDArray[np.float64],
    y_treat: npt.NDArray[np.float64],
    alpha: float = 0.05,
) -> tuple[float, float, float, tuple[float, float]]:
    """Two-sample Welch t-test returning (ate, se, p_value, (ci_low, ci_high)).

    Uses Welch-Satterthwaite effective degrees of freedom:
        df = (v0/n0 + v1/n1)^2 / ((v0/n0)^2 / (n0 - 1) + (v1/n1)^2 / (n1 - 1))
    """
    yc = np.asarray(y_ctrl, dtype=np.float64)
    yt = np.asarray(y_treat, dtype=np.float64)
    n0 = yc.size
    n1 = yt.size
    if n0 < 2 or n1 < 2:
        raise ValueError(f"Welch t-test requires >= 2 samples per arm (got {n0}, {n1}).")

    diff = float(np.mean(yt) - np.mean(yc))
    v0 = float(np.var(yc, ddof=1))
    v1 = float(np.var(yt, ddof=1))
    s0 = v0 / float(n0)
    s1 = v1 / float(n1)
    se2 = s0 + s1
    se = math.sqrt(max(se2, 0.0))

    if se <= 1e-15:
        p_val = 1.0 if abs(diff) <= 1e-15 else 0.0
        return diff, 0.0, p_val, (diff, diff)

    denom_df = (s0**2) / float(n0 - 1) + (s1**2) / float(n1 - 1)
    df = (se2**2) / denom_df if denom_df > 0.0 else float(n0 + n1 - 2)
    t_stat = diff / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    return diff, se, p_val, (diff - t_crit * se, diff + t_crit * se)


def _arm_ratio_variance(
    num: npt.NDArray[np.float64],
    den: npt.NDArray[np.float64],
) -> tuple[float, float]:
    """Compute sample ratio R = mean(Y)/mean(X) and Multivariate Delta Method variance.

    Formula:
        Var(R) ≈ (1 / N) * [Var(Y)/mean(X)^2 - 2*mean(Y)*Cov(Y, X)/mean(X)^3
                            + mean(Y)^2 * Var(X)/mean(X)^4]
    """
    n = num.size
    if n < 2:
        raise ValueError(f"Ratio variance requires >= 2 observations per arm, got {n}.")
    mean_y = float(np.mean(num))
    mean_x = float(np.mean(den))
    if mean_x <= 0.0:
        raise ValueError(f"Denominator mean must be strictly positive, got {mean_x}.")

    cov_mat = np.cov(num, den, ddof=1)
    var_y = float(cov_mat[0, 0])
    var_x = float(cov_mat[1, 1])
    cov_yx = float(cov_mat[0, 1])

    ratio = mean_y / mean_x
    var_ratio = (1.0 / float(n)) * (
        var_y / (mean_x**2)
        - (2.0 * mean_y * cov_yx) / (mean_x**3)
        + ((mean_y**2) * var_x) / (mean_x**4)
    )
    return ratio, max(var_ratio, 0.0)


def delta_method_ratio_test(
    num_ctrl: npt.NDArray[np.float64],
    den_ctrl: npt.NDArray[np.float64],
    num_treat: npt.NDArray[np.float64],
    den_treat: npt.NDArray[np.float64],
    alpha: float = 0.05,
) -> RatioMetricResult:
    """Two-sample clustered ratio metric inference via Multivariate Delta Method.

    Compares the user-clustered Delta Method SE and p-value against the naive
    event-level binomial/unclustered z-test SE to quantify clustering inflation.
    """
    yc = np.asarray(num_ctrl, dtype=np.float64)
    xc = np.asarray(den_ctrl, dtype=np.float64)
    yt = np.asarray(num_treat, dtype=np.float64)
    xt = np.asarray(den_treat, dtype=np.float64)

    if yc.shape != xc.shape or yt.shape != xt.shape:
        raise ValueError("Numerator and denominator arrays must have identical shapes per arm.")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}.")

    r0, var_r0 = _arm_ratio_variance(yc, xc)
    r1, var_r1 = _arm_ratio_variance(yt, xt)

    diff = r1 - r0
    rel_lift = (diff / abs(r0)) if abs(r0) > 1e-12 else 0.0
    delta_se = math.sqrt(var_r0 + var_r1)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    if delta_se <= 1e-15:
        delta_z = 0.0
        delta_p = 1.0 if abs(diff) <= 1e-15 else 0.0
    else:
        delta_z = diff / delta_se
        delta_p = float(2.0 * stats.norm.sf(abs(delta_z)))
    delta_ci = (diff - z_crit * delta_se, diff + z_crit * delta_se)

    sum_den_0 = float(np.sum(xc))
    sum_den_1 = float(np.sum(xt))
    if 0.0 <= r0 <= 1.0 and 0.0 <= r1 <= 1.0:
        naive_var = (r0 * (1.0 - r0) / sum_den_0) + (r1 * (1.0 - r1) / sum_den_1)
    else:
        mean_x0 = float(np.mean(xc))
        mean_x1 = float(np.mean(xt))
        naive_var = float(np.var(yc, ddof=1)) / (mean_x0 * sum_den_0) + float(
            np.var(yt, ddof=1)
        ) / (mean_x1 * sum_den_1)

    naive_se = math.sqrt(max(naive_var, 0.0))
    if naive_se <= 1e-15:
        naive_z = 0.0
        naive_p = 1.0 if abs(diff) <= 1e-15 else 0.0
        inflation = 1.0
    else:
        naive_z = diff / naive_se
        naive_p = float(2.0 * stats.norm.sf(abs(naive_z)))
        inflation = delta_se / naive_se

    return RatioMetricResult(
        n_control_users=int(yc.size),
        n_treatment_users=int(yt.size),
        control_denominator_sum=sum_den_0,
        treatment_denominator_sum=sum_den_1,
        control_ratio=float(r0),
        treatment_ratio=float(r1),
        diff=float(diff),
        rel_lift=float(rel_lift),
        delta_se=float(delta_se),
        delta_ci=delta_ci,
        delta_z_stat=float(delta_z),
        delta_p_value=float(delta_p),
        naive_se=float(naive_se),
        naive_z_stat=float(naive_z),
        naive_p_value=float(naive_p),
        se_inflation_factor=float(inflation),
    )


def cuped_adjust_arrays(
    y_ctrl: npt.NDArray[np.float64],
    y_treat: npt.NDArray[np.float64],
    x_ctrl: npt.NDArray[np.float64],
    x_treat: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    """Apply pooled-theta CUPED variance reduction (Deng et al., WSDM 2013).

    Computes theta strictly on the pooled sample to preserve unbiasedness:
        theta = Cov(Y_pool, X_pool) / Var(X_pool)
        Y_cuped = Y - theta * (X - mean(X_pool))
    """
    yc = np.asarray(y_ctrl, dtype=np.float64)
    yt = np.asarray(y_treat, dtype=np.float64)
    xc = np.asarray(x_ctrl, dtype=np.float64)
    xt = np.asarray(x_treat, dtype=np.float64)

    if yc.shape != xc.shape or yt.shape != xt.shape:
        raise ValueError("Outcome and covariate arrays must have matching shapes per arm.")

    y_pool = np.concatenate([yc, yt])
    x_pool = np.concatenate([xc, xt])
    x_mean = float(np.mean(x_pool))
    y_mean = float(np.mean(y_pool))

    dx = x_pool - x_mean
    dy = y_pool - y_mean
    sum_dx2 = float(np.dot(dx, dx))
    if sum_dx2 <= 1e-12:
        return yc.copy(), yt.copy(), 0.0

    theta = float(np.dot(dx, dy) / sum_dx2)
    yc_adj = yc - theta * (xc - x_mean)
    yt_adj = yt - theta * (xt - x_mean)
    return yc_adj, yt_adj, theta


def run_cuped(
    y_ctrl: npt.NDArray[np.float64],
    y_treat: npt.NDArray[np.float64],
    x_ctrl: npt.NDArray[np.float64],
    x_treat: npt.NDArray[np.float64],
    *,
    alpha: float = 0.05,
    method: VarianceReductionMethod = "cuped",
) -> tuple[VarianceReductionResult, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Run Welch inference before and after pooled-theta CUPED adjustment."""
    t0 = time.perf_counter()
    yc = np.asarray(y_ctrl, dtype=np.float64)
    yt = np.asarray(y_treat, dtype=np.float64)
    xc = np.asarray(x_ctrl, dtype=np.float64)
    xt = np.asarray(x_treat, dtype=np.float64)

    raw_ate, raw_se, raw_p, raw_ci = welch_t_test(yc, yt, alpha=alpha)
    yc_adj, yt_adj, theta = cuped_adjust_arrays(yc, yt, xc, xt)
    adj_ate, adj_se, adj_p, adj_ci = welch_t_test(yc_adj, yt_adj, alpha=alpha)

    vr = (1.0 - (adj_se**2) / (raw_se**2)) if raw_se > 1e-15 else 0.0
    eff_mult = 1.0 / max(1.0 - min(vr, 0.999), 1e-6)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    result = VarianceReductionResult(
        method=method,
        n_control=int(yc.size),
        n_treatment=int(yt.size),
        raw_ate=float(raw_ate),
        raw_se=float(raw_se),
        raw_ci=raw_ci,
        raw_p_value=float(raw_p),
        adjusted_ate=float(adj_ate),
        adjusted_se=float(adj_se),
        adjusted_ci=adj_ci,
        adjusted_p_value=float(adj_p),
        theta=float(theta),
        variance_reduction_pct=float(vr * 100.0),
        effective_sample_multiplier=float(eff_mult),
        estimated_days_saved_pct=float(vr * 100.0),
        fit_time_ms=float(elapsed_ms),
    )
    return result, yc_adj, yt_adj


def _build_feature_preprocessor(X_df: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    """Build out-of-fold safe preprocessor separating numeric and categorical features."""
    numeric_cols = [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]
    cat_cols = [c for c in X_df.columns if c not in numeric_cols]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_cols:
        num_pipe = (
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            if scale_numeric
            else Pipeline([("imputer", SimpleImputer(strategy="median"))])
        )
        transformers.append(("num", num_pipe, numeric_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    if not transformers:
        raise ValueError("No valid pre-experiment feature columns provided to CUPAC.")
    return ColumnTransformer(transformers=transformers, sparse_threshold=0.0)


def cross_fit_cupac_predictions(
    X_pre: pd.DataFrame,
    y: npt.NDArray[np.float64],
    treatment_mask: npt.NDArray[np.bool_],
    *,
    method: Literal["cupac_ridge", "cupac_lightgbm"] = "cupac_lightgbm",
    n_folds: int = 5,
    random_state: int = 42,
    n_jobs: int = 1,
) -> npt.NDArray[np.float64]:
    """Generate zero-leakage K-fold out-of-fold outcome predictions Y_hat(X_pre).

    Features ``X_pre`` are strictly validated to exclude post-experiment or assignment
    columns. Folds are stratified on ``treatment_mask`` without exposing treatment
    assignment to the predictor f_k, preserving E[Y_hat | T=1] = E[Y_hat | T=0].
    """
    _validate_pre_covariates(list(X_pre.columns))
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(treatment_mask, dtype=np.bool_)
    if len(X_pre) != y_arr.size or y_arr.size != t_arr.size:
        raise ValueError("X_pre, y, and treatment_mask must have identical lengths.")
    if n_folds < 2 or n_folds > y_arr.size:
        raise ValueError(f"n_folds must lie in [2, N], got {n_folds} for N={y_arr.size}.")

    min_arm_count = min(int(np.sum(t_arr)), int(np.sum(~t_arr)))
    if min_arm_count < 2:
        raise ValueError("Both arms require >= 2 observations for cross-fitted CUPAC.")
    eff_folds = min(n_folds, min_arm_count)

    oof_preds = np.zeros(y_arr.size, dtype=np.float64)
    skf = StratifiedKFold(n_splits=eff_folds, shuffle=True, random_state=random_state)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_pre, t_arr.astype(np.int8))):
        X_train_df = X_pre.iloc[train_idx]
        X_val_df = X_pre.iloc[val_idx]
        y_train = y_arr[train_idx]

        preprocessor = _build_feature_preprocessor(
            X_train_df, scale_numeric=(method == "cupac_ridge")
        )
        X_train = np.asarray(preprocessor.fit_transform(X_train_df), dtype=np.float64)
        X_val = np.asarray(preprocessor.transform(X_val_df), dtype=np.float64)

        if method == "cupac_ridge":
            ridge = RidgeCV(alphas=np.logspace(-3, 3, 13))
            ridge.fit(X_train, y_train)
            oof_preds[val_idx] = np.asarray(ridge.predict(X_val), dtype=np.float64)
        elif method == "cupac_lightgbm":
            min_child = max(10, min(50, len(train_idx) // 20))
            lgbm = LGBMRegressor(
                n_estimators=140,
                learning_rate=0.05,
                max_depth=5,
                num_leaves=23,
                min_child_samples=min_child,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=random_state + fold_idx,
                n_jobs=n_jobs,
                verbose=-1,
            )
            lgbm.fit(X_train, y_train)
            oof_preds[val_idx] = np.asarray(lgbm.predict(X_val), dtype=np.float64)
        else:
            raise ValueError(f"Unsupported CUPAC method '{method}'.")

    return oof_preds


def run_cupac(
    df: pd.DataFrame,
    target_col: str,
    covariate_cols: Sequence[str],
    *,
    method: Literal["cupac_ridge", "cupac_lightgbm"] = "cupac_lightgbm",
    n_folds: int = 5,
    random_state: int = 42,
    alpha: float = 0.05,
    variant_col: str = "variant",
    control_variant: str = "control",
    treatment_variant: str = "treatment",
    n_jobs: int = 1,
) -> tuple[VarianceReductionResult, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Run K-fold cross-fitted CUPAC + pooled-theta CUPED adjustment."""
    t0 = time.perf_counter()
    cov_list = _validate_pre_covariates(list(covariate_cols))
    missing = [c for c in [*cov_list, target_col, variant_col] if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in DataFrame: {missing}")

    sub = df[df[variant_col].isin([control_variant, treatment_variant])].copy()
    is_treat = (sub[variant_col] == treatment_variant).to_numpy(dtype=np.bool_)
    y = pd.to_numeric(sub[target_col], errors="raise").to_numpy(dtype=np.float64)
    X_pre = sub[cov_list]

    y_hat_oof = cross_fit_cupac_predictions(
        X_pre,
        y,
        is_treat,
        method=method,
        n_folds=n_folds,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    result, yc_adj, yt_adj = run_cuped(
        y[~is_treat],
        y[is_treat],
        y_hat_oof[~is_treat],
        y_hat_oof[is_treat],
        alpha=alpha,
        method=method,
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    updated = result.model_copy(update={"fit_time_ms": float(total_ms)})
    return updated, yc_adj, yt_adj


def analyze_variance_reduction(
    df: pd.DataFrame,
    target_col: str,
    config: VarianceReductionConfig,
    *,
    alpha: float = 0.05,
    variant_col: str = "variant",
    control_variant: str = "control",
    treatment_variant: str = "treatment",
    cuped_covariate: str | None = None,
    n_jobs: int = 1,
) -> tuple[VarianceReductionResult, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Dispatch raw, CUPED, Ridge CUPAC, or LightGBM CUPAC variance reduction."""
    sub = df[df[variant_col].isin([control_variant, treatment_variant])]
    yc = pd.to_numeric(
        sub.loc[sub[variant_col] == control_variant, target_col], errors="raise"
    ).to_numpy(dtype=np.float64)
    yt = pd.to_numeric(
        sub.loc[sub[variant_col] == treatment_variant, target_col], errors="raise"
    ).to_numpy(dtype=np.float64)

    if config.method == "none":
        t0 = time.perf_counter()
        ate, se, p_val, ci = welch_t_test(yc, yt, alpha=alpha)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        res = VarianceReductionResult(
            method="none",
            n_control=int(yc.size),
            n_treatment=int(yt.size),
            raw_ate=float(ate),
            raw_se=float(se),
            raw_ci=ci,
            raw_p_value=float(p_val),
            adjusted_ate=float(ate),
            adjusted_se=float(se),
            adjusted_ci=ci,
            adjusted_p_value=float(p_val),
            theta=0.0,
            variance_reduction_pct=0.0,
            effective_sample_multiplier=1.0,
            estimated_days_saved_pct=0.0,
            fit_time_ms=float(elapsed_ms),
        )
        return res, yc, yt

    if config.method == "cuped":
        cov_col = cuped_covariate or config.covariate_cols[0]
        _validate_pre_covariates([cov_col])
        if cov_col not in sub.columns:
            raise KeyError(f"CUPED covariate '{cov_col}' missing from DataFrame.")
        xc = pd.to_numeric(
            sub.loc[sub[variant_col] == control_variant, cov_col], errors="raise"
        ).to_numpy(dtype=np.float64)
        xt = pd.to_numeric(
            sub.loc[sub[variant_col] == treatment_variant, cov_col], errors="raise"
        ).to_numpy(dtype=np.float64)
        return run_cuped(yc, yt, xc, xt, alpha=alpha, method="cuped")

    if config.method in ("cupac_ridge", "cupac_lightgbm"):
        return run_cupac(
            sub,
            target_col=target_col,
            covariate_cols=config.covariate_cols,
            method=config.method,
            n_folds=config.n_folds,
            random_state=config.random_state,
            alpha=alpha,
            variant_col=variant_col,
            control_variant=control_variant,
            treatment_variant=treatment_variant,
            n_jobs=n_jobs,
        )

    raise ValueError(f"Unknown variance reduction method '{config.method}'.")
