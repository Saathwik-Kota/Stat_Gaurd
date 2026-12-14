"""Guarded Heterogeneous Treatment Effect (HTE) discovery: BH-FDR, Holm, DR-Learner, and BLP."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
import statsmodels.api as sm
from lightgbm import LGBMRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from statguard.core.variance import _build_feature_preprocessor, welch_t_test
from statguard.schemas import (
    BLPTestResult,
    HTEConfig,
    HTEResult,
    SubgroupEffect,
    _validate_pre_covariates,
)


def benjamini_hochberg(p_values: Sequence[float]) -> npt.NDArray[np.float64]:
    """Compute Benjamini-Hochberg FDR adjusted q-values.

    Formula:
        q_{(m)} = min_{k >= m} min(1, (M / k) * p_{(k)})
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranked_p = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = (float(m) / ranks) * ranked_p
    # Enforce monotonicity backward from largest p-value to smallest.
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    q_clipped = np.clip(monotone_q, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = q_clipped
    return out


def holm_bonferroni(p_values: Sequence[float]) -> npt.NDArray[np.float64]:
    """Compute Holm-Bonferroni FWER adjusted p-values.

    Formula:
        p^{Holm}_{(m)} = max_{k <= m} min(1, (M - k + 1) * p_{(k)})
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranked_p = p[order]
    multipliers = np.arange(m, 0, -1, dtype=np.float64)
    raw_holm = multipliers * ranked_p
    monotone_holm = np.maximum.accumulate(raw_holm)
    holm_clipped = np.clip(monotone_holm, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = holm_clipped
    return out


def cross_fitted_dr_learner_blp(
    X_pre: pd.DataFrame,
    y: npt.NDArray[np.float64],
    treatment_mask: npt.NDArray[np.bool_],
    *,
    n_folds: int = 5,
    alpha: float = 0.05,
    random_state: int = 42,
    use_econml_if_available: bool = False,
) -> tuple[npt.NDArray[np.float64], BLPTestResult, str]:
    """Estimate out-of-fold CATE via cross-fitted DR-Learner and test heterogeneity via BLP.

    Constructs cross-fitted AIPW doubly robust pseudo-outcomes:
        psi_i = mu1(X_i) - mu0(X_i)
                + T_i * (Y_i - mu1(X_i)) / e(X_i)
                - (1 - T_i) * (Y_i - mu0(X_i)) / (1 - e(X_i))
    then predicts out-of-fold CATE S_hat(X_i) and fits Chernozhukov et al. (2018) BLP:
        Y_i - m_hat(X_i) = alpha_0 + beta_ate * (T_i - e_i)
                           + beta_het * (T_i - e_i) * (S_hat(X_i) - mean(S_hat)) + eps_i
    with HC3 heteroskedasticity-robust standard errors.
    """
    _validate_pre_covariates(list(X_pre.columns))
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(treatment_mask, dtype=np.bool_)
    n = y_arr.size
    if len(X_pre) != n or t_arr.size != n:
        raise ValueError("X_pre, y, and treatment_mask must share identical sample size.")
    min_arm_count = min(int(np.sum(t_arr)), int(np.sum(~t_arr)))
    if n_folds < 2 or n < n_folds * 4 or min_arm_count < 2:
        raise ValueError(f"Insufficient samples (N={n}) for {n_folds}-fold DR-Learner.")

    eff_folds = min(n_folds, min_arm_count)
    skf = StratifiedKFold(n_splits=eff_folds, shuffle=True, random_state=random_state)
    t_int = t_arr.astype(np.int8)

    mu0_oof = np.zeros(n, dtype=np.float64)
    mu1_oof = np.zeros(n, dtype=np.float64)
    e_oof = np.full(n, float(np.mean(t_int)), dtype=np.float64)
    cate_oof = np.zeros(n, dtype=np.float64)

    backend = "native_crossfit_lgbm_dr"
    _ = use_econml_if_available

    # Stage 1: Cross-fitted nuisance models (mu0, mu1, propensity e).
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_pre, t_int)):
        X_tr_df = X_pre.iloc[train_idx]
        X_va_df = X_pre.iloc[val_idx]
        y_tr = y_arr[train_idx]
        t_tr = t_arr[train_idx]

        prep_prop = _build_feature_preprocessor(X_tr_df, scale_numeric=True)
        X_tr_scaled = np.asarray(prep_prop.fit_transform(X_tr_df), dtype=np.float64)
        X_va_scaled = np.asarray(prep_prop.transform(X_va_df), dtype=np.float64)

        if np.unique(t_tr).size == 2:
            prop_model = LogisticRegression(max_iter=500, random_state=random_state + fold_idx)
            prop_model.fit(X_tr_scaled, t_tr.astype(np.int8))
            e_oof[val_idx] = np.clip(prop_model.predict_proba(X_va_scaled)[:, 1], 0.02, 0.98)

        prep_out = _build_feature_preprocessor(X_tr_df, scale_numeric=False)
        X_tr_raw = np.asarray(prep_out.fit_transform(X_tr_df), dtype=np.float64)
        X_va_raw = np.asarray(prep_out.transform(X_va_df), dtype=np.float64)

        tr0 = ~t_tr
        tr1 = t_tr
        min_c0 = max(10, min(40, int(np.sum(tr0)) // 20))
        min_c1 = max(10, min(40, int(np.sum(tr1)) // 20))

        m0 = LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            min_child_samples=min_c0,
            subsample=0.8,
            subsample_freq=1,
            random_state=random_state + fold_idx,
            n_jobs=1,
            verbose=-1,
        )
        m1 = LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            min_child_samples=min_c1,
            subsample=0.8,
            subsample_freq=1,
            random_state=random_state + 100 + fold_idx,
            n_jobs=1,
            verbose=-1,
        )
        m0.fit(X_tr_raw[tr0], y_tr[tr0])
        m1.fit(X_tr_raw[tr1], y_tr[tr1])
        mu0_oof[val_idx] = np.asarray(m0.predict(X_va_raw), dtype=np.float64)
        mu1_oof[val_idx] = np.asarray(m1.predict(X_va_raw), dtype=np.float64)

    # AIPW doubly robust pseudo-outcomes.
    t_float = t_arr.astype(np.float64)
    psi = (
        (mu1_oof - mu0_oof)
        + (t_float * (y_arr - mu1_oof) / e_oof)
        - ((1.0 - t_float) * (y_arr - mu0_oof) / (1.0 - e_oof))
    )

    # Stage 2: Cross-fitted final CATE predictor so BLP evaluation is strictly out-of-fold.
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_pre, t_int)):
        X_tr_df = X_pre.iloc[train_idx]
        X_va_df = X_pre.iloc[val_idx]
        prep_cate = _build_feature_preprocessor(X_tr_df, scale_numeric=False)
        X_tr_c = np.asarray(prep_cate.fit_transform(X_tr_df), dtype=np.float64)
        X_va_c = np.asarray(prep_cate.transform(X_va_df), dtype=np.float64)
        min_cc = max(15, min(60, len(train_idx) // 25))
        cate_model = LGBMRegressor(
            n_estimators=80,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=7,
            min_child_samples=min_cc,
            subsample=0.8,
            subsample_freq=1,
            reg_lambda=5.0,
            random_state=random_state + 200 + fold_idx,
            n_jobs=1,
            verbose=-1,
        )
        cate_model.fit(X_tr_c, psi[train_idx])
        cate_oof[val_idx] = np.asarray(cate_model.predict(X_va_c), dtype=np.float64)

    # Stage 3: Chernozhukov Best Linear Predictor (BLP) omnibus heterogeneity test.
    m_hat = (1.0 - e_oof) * mu0_oof + e_oof * mu1_oof
    y_res = y_arr - m_hat
    t_res = t_float - e_oof
    s_std = float(np.std(cate_oof))

    if s_std <= 1e-12:
        ols_const = sm.OLS(y_res, np.column_stack([np.ones(n), t_res])).fit(cov_type="HC3")
        blp = BLPTestResult(
            beta_ate=float(ols_const.params[1]),
            ate_se=float(ols_const.bse[1]),
            ate_p_value=float(ols_const.pvalues[1]),
            beta_het=0.0,
            het_se=0.0,
            het_p_value=1.0,
            heterogeneity_detected=False,
        )
        return cate_oof, blp, backend

    s_centered = cate_oof - float(np.mean(cate_oof))
    design = np.column_stack([np.ones(n), t_res, t_res * s_centered])
    ols_fit = sm.OLS(y_res, design).fit(cov_type="HC3")
    beta_ate = float(ols_fit.params[1])
    ate_se = float(ols_fit.bse[1])
    ate_p = float(ols_fit.pvalues[1])
    beta_het = float(ols_fit.params[2])
    het_se = float(ols_fit.bse[2])
    het_p = float(ols_fit.pvalues[2])

    blp = BLPTestResult(
        beta_ate=beta_ate,
        ate_se=ate_se,
        ate_p_value=ate_p,
        beta_het=beta_het,
        het_se=het_se,
        het_p_value=het_p,
        heterogeneity_detected=bool(beta_het > 0.0 and het_p < alpha),
    )
    return cate_oof, blp, backend


def analyze_hte(
    df: pd.DataFrame,
    target_col: str,
    *,
    config: HTEConfig | None = None,
    variant_col: str = "variant",
    control_variant: str = "control",
    treatment_variant: str = "treatment",
) -> HTEResult:
    """Run multiplicity-controlled subgroup slicing and optional DR-Learner + BLP audit."""
    cfg = config or HTEConfig()
    if not cfg.enabled:
        return HTEResult(enabled=False)

    sub = (
        df[df[variant_col].isin([control_variant, treatment_variant])].copy().reset_index(drop=True)
    )
    y_all = pd.to_numeric(sub[target_col], errors="raise").to_numpy(dtype=np.float64)
    is_treat = (sub[variant_col] == treatment_variant).to_numpy(dtype=np.bool_)

    cate_oof: npt.NDArray[np.float64] | None = None
    blp_res: BLPTestResult | None = None
    dr_backend: str | None = None
    cate_summary: dict[str, float] = {}

    if cfg.use_dr_learner:
        avail_feats = [c for c in cfg.feature_cols if c in sub.columns]
        if avail_feats and len(sub) >= cfg.n_folds * 6:
            _validate_pre_covariates(avail_feats)
            cate_oof, blp_res, dr_backend = cross_fitted_dr_learner_blp(
                sub[avail_feats],
                y_all,
                is_treat,
                n_folds=cfg.n_folds,
                alpha=cfg.alpha,
                random_state=cfg.random_state,
            )
            cate_summary = {
                "mean": float(np.mean(cate_oof)),
                "std": float(np.std(cate_oof)),
                "p10": float(np.quantile(cate_oof, 0.10)),
                "p50": float(np.quantile(cate_oof, 0.50)),
                "p90": float(np.quantile(cate_oof, 0.90)),
            }

    raw_rows: list[tuple[str, str, int, int, float, float, float, float, float, float | None]] = []
    for seg_col in cfg.segment_cols:
        if seg_col not in sub.columns:
            continue
        for seg_val in sorted(sub[seg_col].astype(str).unique()):
            mask = sub[seg_col].astype(str).to_numpy() == seg_val
            yc = y_all[mask & (~is_treat)]
            yt = y_all[mask & is_treat]
            if yc.size < 5 or yt.size < 5:
                continue
            ate, se, p_raw, ci = welch_t_test(yc, yt, alpha=cfg.alpha)
            dr_mean = float(np.mean(cate_oof[mask])) if cate_oof is not None else None
            raw_rows.append(
                (
                    seg_col,
                    seg_val,
                    int(yc.size),
                    int(yt.size),
                    ate,
                    se,
                    ci[0],
                    ci[1],
                    p_raw,
                    dr_mean,
                )
            )

    if not raw_rows:
        return HTEResult(
            enabled=True,
            subgroups=[],
            blp_test=blp_res,
            dr_backend=dr_backend,
            cate_summary=cate_summary,
        )

    p_raw_arr = [r[8] for r in raw_rows]
    q_bh = benjamini_hochberg(p_raw_arr)
    p_holm = holm_bonferroni(p_raw_arr)

    subgroups: list[SubgroupEffect] = []
    for idx, row in enumerate(raw_rows):
        seg_col, seg_val, nc, nt, ate, se, ci_l, ci_h, p_r, dr_m = row
        q_val = float(q_bh[idx])
        h_val = float(p_holm[idx])
        subgroups.append(
            SubgroupEffect(
                segment_col=seg_col,
                segment_value=seg_val,
                n_control=nc,
                n_treatment=nt,
                ate=float(ate),
                se=float(se),
                ci_low=float(ci_l),
                ci_high=float(ci_h),
                p_raw=float(p_r),
                q_bh_fdr=q_val,
                p_holm=h_val,
                significant_raw=bool(p_r < cfg.alpha),
                significant_bh_fdr=bool(q_val < cfg.alpha),
                significant_holm=bool(h_val < cfg.alpha),
                dr_cate_mean=dr_m,
            )
        )

    return HTEResult(
        enabled=True,
        subgroups=subgroups,
        blp_test=blp_res,
        dr_backend=dr_backend,
        cate_summary=cate_summary,
    )
