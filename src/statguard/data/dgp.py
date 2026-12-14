"""Calibrated zero-inflated e-commerce synthetic data generating process (DGP)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from statguard.schemas import DataSummary, DGPConfig


def _sigmoid(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    clipped = np.clip(x, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float64)


def generate_synthetic_experiment(
    config: DGPConfig | None = None,
    out_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, DataSummary | None]:
    """Generate calibrated user-level and daily longitudinal experiment Parquet panels.

    Features zero-inflated heavy-tailed e-commerce behavior, nonlinear multi-feature
    pre-post correlation, clustered user-session CTR propensity, and deterministic
    fault/signal injectors (ATE, SRM skew, whale outliers, novelty decay, and HTE).
    """
    cfg = config or DGPConfig()
    rng = np.random.default_rng(cfg.seed)
    n_users = cfg.n_users
    n_days = cfg.n_days

    user_ids = np.array([f"user_{i:07d}" for i in range(n_users)], dtype=object)
    is_treat = rng.random(n_users) < cfg.treatment_prob
    variants = np.where(is_treat, "treatment", "control")

    # Segments and orthogonal attributes.
    seg_choices = np.array(["returning_buyer", "returning_browser", "new_visitor"], dtype=object)
    seg_idx = rng.choice(3, size=n_users, p=[0.15, 0.50, 0.35])
    user_segment = seg_choices[seg_idx]

    dev_choices = np.array(["mobile", "desktop", "tablet"], dtype=object)
    device_type = dev_choices[rng.choice(3, size=n_users, p=[0.60, 0.32, 0.08])]

    noise_choices = np.array(["seg_a", "seg_b", "seg_c", "seg_d"], dtype=object)
    noise_segment = noise_choices[rng.integers(0, 4, size=n_users)]

    # Latent baseline propensity with segment offsets.
    seg_offset = np.where(seg_idx == 0, 1.05, np.where(seg_idx == 1, 0.15, -0.65))
    u = rng.normal(0.0, 1.0, size=n_users) + seg_offset

    # Strictly pre-experiment covariates (zero for new visitors, rich history for returning users).
    is_buyer = seg_idx == 0
    is_returning = seg_idx != 2

    raw_pre_views = rng.poisson(np.exp(1.25 + 0.72 * np.clip(u, -2.5, 3.0)))
    pre_views = np.where(is_returning, np.maximum(1, raw_pre_views), 0).astype(np.int64)

    cart_p = _sigmoid(-2.15 + 0.50 * u)
    pre_carts = np.where(is_returning, rng.binomial(pre_views, cart_p), 0).astype(np.int64)

    tx_p = _sigmoid(-1.35 + 0.45 * u)
    raw_tx = rng.binomial(np.maximum(pre_carts, 1), tx_p)
    pre_transactions = np.where(is_buyer, np.maximum(1, raw_tx), 0).astype(np.int64)

    pre_cart_rate = (pre_carts / np.maximum(pre_views, 1)).astype(np.float64)
    pre_unique_items = np.where(
        is_returning,
        np.clip(rng.poisson(1.0 + 0.65 * pre_views), 1, np.maximum(pre_views, 1)),
        0,
    ).astype(np.int64)
    pre_active_days = np.where(
        is_returning,
        np.clip(rng.poisson(1.0 + 0.25 * pre_views), 1, n_days),
        0,
    ).astype(np.int64)
    pre_recency_days = np.where(
        is_returning,
        np.clip(
            rng.uniform(0.2, float(n_days), size=n_users) * np.exp(-0.08 * np.maximum(u, 0.0)),
            0.05,
            float(n_days),
        ),
        float(n_days),
    ).astype(np.float64)

    buyer_spend = pre_transactions * rng.lognormal(
        mean=3.20 + 0.35 * np.clip(u, -2.0, 2.5), sigma=0.28, size=n_users
    )
    pre_revenue_proxy = np.where(
        is_returning,
        buyer_spend + pre_carts * 5.5 + pre_views * 0.85,
        0.0,
    ).astype(np.float64)

    # Nonlinear multi-feature post-period latent signal so CUPAC outperforms linear CUPED.
    rev_z = (pre_revenue_proxy - float(np.mean(pre_revenue_proxy))) / max(
        float(np.std(pre_revenue_proxy)), 1e-6
    )
    is_desktop_carter = ((device_type == "desktop") & (pre_carts > 0)).astype(np.float64)
    recent_abandoner = (
        (pre_carts >= 1) & (pre_transactions == 0) & (pre_recency_days <= 5.0)
    ).astype(np.float64)
    intent_recency = np.tanh(pre_cart_rate * 5.0) * np.exp(-pre_recency_days / 5.0)
    sweet_spot_views = np.exp(-0.5 * np.square((np.log1p(pre_views) - 2.2) / 0.7))
    nl_signal = (
        0.28 * rev_z
        + 0.45 * np.log1p(pre_views)
        + 0.95 * intent_recency
        + 0.80 * recent_abandoner
        + 0.75 * is_desktop_carter
        + 0.65 * sweet_spot_views
        - 0.35 * np.log1p(pre_recency_days)
        + 0.60 * is_buyer.astype(np.float64)
        + 0.25 * u
    )
    nl_std = float(np.std(nl_signal))
    nl_z = (nl_signal - float(np.mean(nl_signal))) / (nl_std if nl_std > 1e-8 else 1.0)
    eps = rng.normal(0.0, 1.0, size=n_users)
    eta = cfg.pre_post_rho * nl_z + np.sqrt(max(0.0, 1.0 - cfg.pre_post_rho**2)) * eps

    # HTE relative lift map (falls back to ate_rel_lift if segment is not overridden).
    base_rel_lift = np.full(n_users, cfg.ate_rel_lift, dtype=np.float64)
    for seg_name, seg_lift in cfg.hte_segment_lifts.items():
        base_rel_lift = np.where(user_segment == seg_name, float(seg_lift), base_rel_lift)

    # First exposure day (staggered entry over days 0..min(4, n_days-1)).
    if cfg.staggered_entry and n_days > 1:
        entry_span = min(5, n_days)
        first_exposure_day = rng.integers(0, entry_span, size=n_users, dtype=np.int32)
    else:
        first_exposure_day = np.zeros(n_users, dtype=np.int32)

    # Clustered Beta-Binomial latent click propensity per user (controls intra-user correlation).
    beta_conc = max((1.0 / cfg.intra_user_corr) - 1.0, 0.2) if cfg.intra_user_corr > 1e-6 else 500.0
    mu_click = np.clip(0.08 * np.exp(0.25 * np.clip(eta, -2.5, 2.5)), 0.01, 0.60)
    p_click_user = rng.beta(mu_click * beta_conc, (1.0 - mu_click) * beta_conc)

    # Precompute daily active probability and whale target mask.
    p_active_day = _sigmoid(-1.35 + 0.75 * eta)
    whale_mask = np.zeros(n_users, dtype=bool)
    if cfg.whale_rate > 0.0:
        if cfg.whale_target == "treatment":
            eligible = is_treat
        elif cfg.whale_target == "control":
            eligible = ~is_treat
        else:
            eligible = np.ones(n_users, dtype=bool)
        whale_mask = eligible & (rng.random(n_users) < cfg.whale_rate)

    # Accumulators for user-level totals (guarantee exact reconciliation with daily_exposure).
    post_views = np.zeros(n_users, dtype=np.int64)
    post_clicks = np.zeros(n_users, dtype=np.int64)
    post_sessions = np.zeros(n_users, dtype=np.int64)
    post_carts = np.zeros(n_users, dtype=np.int64)
    post_transactions = np.zeros(n_users, dtype=np.int64)
    post_revenue_proxy = np.zeros(n_users, dtype=np.float64)
    post_latency_sum = np.zeros(n_users, dtype=np.float64)
    post_active_days_cnt = np.zeros(n_users, dtype=np.int64)

    daily_chunks: list[dict[str, npt.NDArray[Any]]] = []

    for cal_day in range(n_days):
        entered = first_exposure_day <= cal_day
        exp_day = cal_day - first_exposure_day
        is_entry_day = exp_day == 0
        active_today = entered & (is_entry_day | (rng.random(n_users) < p_active_day))
        idx = np.flatnonzero(active_today)
        if idx.size == 0:
            continue

        n_act = idx.size
        eta_act = eta[idx]
        treat_act = is_treat[idx]
        exp_act = exp_day[idx].astype(np.float64)

        novelty_term = np.where(
            treat_act,
            cfg.novelty_initial_delta * np.exp(-cfg.novelty_decay_lambda * exp_act),
            0.0,
        )
        lift_mult = np.where(
            treat_act,
            np.maximum(0.05, 1.0 + base_rel_lift[idx] + novelty_term),
            1.0,
        )

        # Views & sessions (Poisson-Gamma mixture / NegBin-like heavy tail).
        view_rate = np.exp(0.60 + 0.50 * np.clip(eta_act, -2.0, 2.5))
        gamma_noise = rng.gamma(shape=5.0, scale=0.2, size=n_act)
        d_views = np.maximum(1, rng.poisson(view_rate * gamma_noise)).astype(np.int64)
        d_sessions = np.maximum(1, rng.binomial(d_views, 0.45)).astype(np.int64)

        # Clustered clicks & carts.
        d_clicks = rng.binomial(d_views, np.clip(p_click_user[idx] * lift_mult, 0.0, 0.99)).astype(
            np.int64
        )
        p_cart_act = np.clip(
            0.065 * np.exp(0.35 * np.clip(eta_act, -2.0, 2.5)) * lift_mult,
            0.0,
            0.95,
        )
        d_carts = rng.binomial(d_views, p_cart_act).astype(np.int64)

        # Conversions & heavy-tailed lognormal spend.
        p_conv_act = np.clip(
            0.052 * np.exp(0.60 * np.clip(eta_act, -2.0, 2.3)) * lift_mult,
            0.001,
            0.88,
        )
        d_conv = (rng.random(n_act) < p_conv_act).astype(np.int8)
        d_tx = np.where(d_conv > 0, 1 + rng.poisson(0.10, size=n_act), 0).astype(np.int64)

        unit_spend = rng.lognormal(mean=3.20 + 0.35 * np.clip(eta_act, -2.0, 2.3), sigma=0.22)
        d_rev = (
            d_tx * unit_spend
            + np.where(treat_act & (exp_act == 0), cfg.ate_abs_lift, 0.0)
            + d_carts * 2.5 * lift_mult
            + d_views * 0.40
        ).astype(np.float64)

        # Whale spike injected deterministically on entry day so user & daily totals stay aligned.
        whale_entry = whale_mask[idx] & (exp_act == 0)
        if np.any(whale_entry):
            d_rev = np.where(
                whale_entry,
                np.maximum(d_rev, 50.0) * cfg.whale_multiplier,
                d_rev,
            )

        d_latency = (
            rng.lognormal(mean=np.log(180.0), sigma=0.22, size=n_act)
            + np.where(treat_act, cfg.guardrail_latency_shift_ms, 0.0)
        ).astype(np.float64)

        # Accumulate into user totals.
        post_views[idx] += d_views
        post_clicks[idx] += d_clicks
        post_sessions[idx] += d_sessions
        post_carts[idx] += d_carts
        post_transactions[idx] += d_tx
        post_revenue_proxy[idx] += d_rev
        post_latency_sum[idx] += d_latency
        post_active_days_cnt[idx] += 1

        daily_chunks.append(
            {
                "user_id": user_ids[idx],
                "variant": variants[idx],
                "calendar_day": np.full(n_act, cal_day, dtype=np.int32),
                "first_exposure_day": first_exposure_day[idx],
                "exposure_day": exp_day[idx].astype(np.int32),
                "daily_views": d_views,
                "daily_clicks": d_clicks,
                "daily_sessions": d_sessions,
                "daily_carts": d_carts,
                "daily_transactions": d_tx,
                "daily_converted": d_conv,
                "daily_revenue": d_rev,
                "daily_latency_ms": d_latency,
            }
        )

    post_converted = (post_transactions > 0).astype(np.int8)
    post_latency_ms = (post_latency_sum / np.maximum(post_active_days_cnt, 1)).astype(np.float64)
    post_bounce_rate = np.clip(
        0.38 - 0.08 * np.tanh(eta) + rng.normal(0.0, 0.08, size=n_users),
        0.0,
        1.0,
    ).astype(np.float64)

    users_df = pd.DataFrame(
        {
            "user_id": user_ids,
            "variant": variants,
            "first_exposure_day": first_exposure_day,
            "pre_views": pre_views,
            "pre_carts": pre_carts,
            "pre_transactions": pre_transactions,
            "pre_cart_rate": pre_cart_rate,
            "pre_unique_items": pre_unique_items,
            "pre_active_days": pre_active_days,
            "pre_recency_days": pre_recency_days,
            "pre_revenue_proxy": pre_revenue_proxy,
            "user_segment": user_segment,
            "device_type": device_type,
            "noise_segment": noise_segment,
            "post_views": post_views,
            "post_clicks": post_clicks,
            "post_sessions": post_sessions,
            "post_carts": post_carts,
            "post_transactions": post_transactions,
            "post_converted": post_converted,
            "post_revenue_proxy": post_revenue_proxy,
            "post_latency_ms": post_latency_ms,
            "post_bounce_rate": post_bounce_rate,
        }
    )

    daily_df = pd.concat([pd.DataFrame(chunk) for chunk in daily_chunks], ignore_index=True)

    summary: DataSummary | None = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        users_path = out_dir / "users.parquet"
        daily_path = out_dir / "daily_exposure.parquet"
        users_df.to_parquet(users_path, index=False)
        daily_df.to_parquet(daily_path, index=False)
        summary = DataSummary(
            source="synthetic",
            n_users=int(len(users_df)),
            n_daily_rows=int(len(daily_df)),
            users_path=str(users_path),
            daily_path=str(daily_path),
            pre_window_days=float(n_days),
            post_window_days=float(n_days),
        )

    return users_df, daily_df, summary
