"""DuckDB ETL pipelines for Retailrocket and Criteo Uplift event logs."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from statguard.core.assignment import assign_binary_variants, compute_bucket
from statguard.data.dgp import generate_synthetic_experiment
from statguard.schemas import DataSummary, DGPConfig

RETAILROCKET_INSTRUCTIONS = (
    "No raw Retailrocket events.csv found in '{raw_dir}'. Generated calibrated synthetic "
    "Parquet benchmark panels instead ({n_users:,} users across {n_days} days). "
    "To switch to real Retailrocket logs, place Kaggle 'events.csv' in '{raw_dir}' "
    "and re-run `statguard prepare-data`."
)


def _assign_orthogonal_category(
    user_ids: pd.Series,
    namespace: str,
    categories: tuple[str, ...],
    probs: tuple[float, ...],
) -> list[str]:
    """Assign deterministic device/noise attributes orthogonal to experiment salt."""
    thresholds = np.cumsum(np.asarray(probs, dtype=np.float64) * 10_000.0)
    out: list[str] = []
    for uid in user_ids.astype(str):
        b = compute_bucket(uid, experiment_salt=namespace)
        idx = int(np.searchsorted(thresholds, b, side="right"))
        idx = min(idx, len(categories) - 1)
        out.append(categories[idx])
    return out


def prepare_retailrocket_panel(
    raw_events_path: Path,
    out_dir: Path,
    salt: str = "statguard_retailrocket_v1",
    pre_window_fraction: float = 0.5,
    treatment_weight: float = 0.5,
    max_users: int | None = None,
) -> DataSummary:
    """Ingest Retailrocket events.csv via DuckDB with strict pre/post temporal partitioning.

    Parameters
    ----------
    raw_events_path:
        Path to Retailrocket ``events.csv`` containing ``timestamp,visitorid,event,itemid``.
    out_dir:
        Destination directory for ``users.parquet`` and ``daily_exposure.parquet``.
    salt:
        Experiment salt used for deterministic SHA-256 variant assignment.
    pre_window_fraction:
        Fraction of total calendar time span reserved strictly for pre-experiment features.
    treatment_weight:
        Target traffic share assigned to ``treatment`` (remainder to ``control``).
    max_users:
        Optional deterministic user cap for fast local experimentation.
    """
    if not raw_events_path.exists():
        raise FileNotFoundError(f"Retailrocket events file not found: {raw_events_path}")
    if not (0.1 <= pre_window_fraction <= 0.9):
        raise ValueError(f"pre_window_fraction must be in [0.1, 0.9], got {pre_window_fraction}")

    out_dir.mkdir(parents=True, exist_ok=True)
    users_path = out_dir / "users.parquet"
    daily_path = out_dir / "daily_exposure.parquet"

    con = duckdb.connect(database=":memory:")
    try:
        raw_path_sql = str(raw_events_path.resolve()).replace("'", "''")
        con.execute(
            f"""
            CREATE TEMP TABLE raw_events AS
            SELECT
                CAST(timestamp AS BIGINT) AS timestamp,
                CAST(visitorid AS VARCHAR) AS user_id,
                LOWER(TRIM(CAST(event AS VARCHAR))) AS event,
                CAST(itemid AS VARCHAR) AS item_id
            FROM read_csv_auto('{raw_path_sql}', header=true)
            WHERE visitorid IS NOT NULL AND timestamp IS NOT NULL
            """
        )

        bounds = con.execute(
            "SELECT MIN(timestamp) AS min_ts, MAX(timestamp) AS max_ts FROM raw_events"
        ).fetchone()
        if bounds is None or bounds[0] is None or bounds[1] is None:
            raise ValueError(f"No valid event rows found in {raw_events_path}")

        min_ts = int(bounds[0])
        max_ts = int(bounds[1])
        if max_ts <= min_ts:
            raise ValueError("Retailrocket timestamp span must be strictly positive.")

        split_ts = int(min_ts + (max_ts - min_ts) * pre_window_fraction)
        pre_days = (split_ts - min_ts) / 86_400_000.0
        post_days = (max_ts - split_ts) / 86_400_000.0

        # Strictly isolate pre-window (< split_ts) from experiment window (>= split_ts).
        con.execute(
            f"""
            CREATE TEMP TABLE pre_features AS
            SELECT
                user_id,
                COUNT(*) FILTER (WHERE event = 'view') AS pre_views,
                COUNT(*) FILTER (WHERE event = 'addtocart') AS pre_carts,
                COUNT(*) FILTER (WHERE event = 'transaction') AS pre_transactions,
                CAST(COUNT(*) FILTER (WHERE event = 'addtocart') AS DOUBLE)
                    / GREATEST(COUNT(*) FILTER (WHERE event = 'view'), 1) AS pre_cart_rate,
                COUNT(DISTINCT item_id) AS pre_unique_items,
                COUNT(DISTINCT CAST(FLOOR((timestamp - {min_ts}) / 86400000.0) AS INTEGER))
                    AS pre_active_days,
                CAST({split_ts} - MAX(timestamp) AS DOUBLE) / 86400000.0 AS pre_recency_days,
                (
                    COUNT(*) FILTER (WHERE event = 'transaction') * 45.0
                    + COUNT(*) FILTER (WHERE event = 'addtocart') * 4.5
                    + COUNT(*) FILTER (WHERE event = 'view') * 0.25
                ) AS pre_revenue_proxy
            FROM raw_events
            WHERE timestamp < {split_ts}
            GROUP BY user_id
            """
        )

        con.execute(
            f"""
            CREATE TEMP TABLE post_daily_base AS
            SELECT
                user_id,
                CAST(FLOOR((timestamp - {split_ts}) / 86400000.0) AS INTEGER) AS calendar_day,
                COUNT(*) FILTER (WHERE event = 'view') AS daily_views,
                COUNT(*) FILTER (WHERE event IN ('addtocart', 'transaction')) AS daily_clicks,
                GREATEST(
                    COUNT(DISTINCT CAST(FLOOR((timestamp - {split_ts}) / 1800000.0) AS BIGINT)),
                    1
                ) AS daily_sessions,
                COUNT(*) FILTER (WHERE event = 'addtocart') AS daily_carts,
                COUNT(*) FILTER (WHERE event = 'transaction') AS daily_transactions,
                CASE WHEN COUNT(*) FILTER (WHERE event = 'transaction') > 0 THEN 1 ELSE 0 END
                    AS daily_converted,
                (
                    COUNT(*) FILTER (WHERE event = 'transaction') * 45.0
                    + COUNT(*) FILTER (WHERE event = 'addtocart') * 4.5
                    + COUNT(*) FILTER (WHERE event = 'view') * 0.25
                ) AS daily_revenue,
                180.0 + 15.0 * LN(1.0 + COUNT(*)) AS daily_latency_ms
            FROM raw_events
            WHERE timestamp >= {split_ts}
            GROUP BY user_id, calendar_day
            """
        )

        con.execute(
            """
            CREATE TEMP TABLE post_user_agg AS
            SELECT
                user_id,
                MIN(calendar_day) AS first_exposure_day,
                SUM(daily_views) AS post_views,
                SUM(daily_clicks) AS post_clicks,
                SUM(daily_sessions) AS post_sessions,
                SUM(daily_carts) AS post_carts,
                SUM(daily_transactions) AS post_transactions,
                CASE WHEN SUM(daily_transactions) > 0 THEN 1 ELSE 0 END AS post_converted,
                SUM(daily_revenue) AS post_revenue_proxy,
                AVG(daily_latency_ms) AS post_latency_ms,
                CASE
                    WHEN SUM(daily_views) <= 1
                        AND SUM(daily_carts) = 0
                        AND SUM(daily_transactions) = 0
                    THEN 1.0 ELSE 0.0
                END AS post_bounce_rate
            FROM post_daily_base
            GROUP BY user_id
            """
        )

        limit_clause = (
            f"ORDER BY hash(p.user_id), p.user_id LIMIT {int(max_users)}"
            if max_users
            else "ORDER BY p.user_id"
        )
        users_df = con.execute(
            f"""
            SELECT
                p.user_id,
                CAST(p.first_exposure_day AS INTEGER) AS first_exposure_day,
                CAST(COALESCE(pre.pre_views, 0) AS BIGINT) AS pre_views,
                CAST(COALESCE(pre.pre_carts, 0) AS BIGINT) AS pre_carts,
                CAST(COALESCE(pre.pre_transactions, 0) AS BIGINT) AS pre_transactions,
                CAST(COALESCE(pre.pre_cart_rate, 0.0) AS DOUBLE) AS pre_cart_rate,
                CAST(COALESCE(pre.pre_unique_items, 0) AS BIGINT) AS pre_unique_items,
                CAST(COALESCE(pre.pre_active_days, 0) AS BIGINT) AS pre_active_days,
                CAST(COALESCE(pre.pre_recency_days, {pre_days}) AS DOUBLE) AS pre_recency_days,
                CAST(COALESCE(pre.pre_revenue_proxy, 0.0) AS DOUBLE) AS pre_revenue_proxy,
                CASE
                    WHEN COALESCE(pre.pre_transactions, 0) > 0 THEN 'returning_buyer'
                    WHEN COALESCE(pre.pre_views, 0) > 0 THEN 'returning_browser'
                    ELSE 'new_visitor'
                END AS user_segment,
                CAST(p.post_views AS BIGINT) AS post_views,
                CAST(p.post_clicks AS BIGINT) AS post_clicks,
                CAST(p.post_sessions AS BIGINT) AS post_sessions,
                CAST(p.post_carts AS BIGINT) AS post_carts,
                CAST(p.post_transactions AS BIGINT) AS post_transactions,
                CAST(p.post_converted AS TINYINT) AS post_converted,
                CAST(p.post_revenue_proxy AS DOUBLE) AS post_revenue_proxy,
                CAST(p.post_latency_ms AS DOUBLE) AS post_latency_ms,
                CAST(p.post_bounce_rate AS DOUBLE) AS post_bounce_rate
            FROM post_user_agg p
            LEFT JOIN pre_features pre ON p.user_id = pre.user_id
            {limit_clause}
            """
        ).df()

        users_df["variant"] = assign_binary_variants(
            users_df["user_id"].astype(str),
            experiment_salt=salt,
            treatment_weight=treatment_weight,
        )
        users_df["device_type"] = _assign_orthogonal_category(
            users_df["user_id"],
            namespace="device_attr",
            categories=("mobile", "desktop", "tablet"),
            probs=(0.60, 0.32, 0.08),
        )
        users_df["noise_segment"] = _assign_orthogonal_category(
            users_df["user_id"],
            namespace="noise_attr",
            categories=("seg_a", "seg_b", "seg_c", "seg_d"),
            probs=(0.25, 0.25, 0.25, 0.25),
        )

        # Register assignments in DuckDB so daily_exposure shares identical IDs and variants.
        user_meta_df = users_df[["user_id", "variant", "first_exposure_day"]]
        con.register("user_meta_df", user_meta_df)
        daily_df = con.execute(
            """
            SELECT
                d.user_id,
                u.variant,
                CAST(d.calendar_day AS INTEGER) AS calendar_day,
                CAST(u.first_exposure_day AS INTEGER) AS first_exposure_day,
                CAST(d.calendar_day - u.first_exposure_day AS INTEGER) AS exposure_day,
                CAST(d.daily_views AS BIGINT) AS daily_views,
                CAST(d.daily_clicks AS BIGINT) AS daily_clicks,
                CAST(d.daily_sessions AS BIGINT) AS daily_sessions,
                CAST(d.daily_carts AS BIGINT) AS daily_carts,
                CAST(d.daily_transactions AS BIGINT) AS daily_transactions,
                CAST(d.daily_converted AS TINYINT) AS daily_converted,
                CAST(d.daily_revenue AS DOUBLE) AS daily_revenue,
                CAST(d.daily_latency_ms AS DOUBLE) AS daily_latency_ms
            FROM post_daily_base d
            INNER JOIN user_meta_df u ON d.user_id = u.user_id
            ORDER BY d.calendar_day, d.user_id
            """
        ).df()

        users_df.to_parquet(users_path, index=False)
        daily_df.to_parquet(daily_path, index=False)

        return DataSummary(
            source="retailrocket",
            n_users=int(len(users_df)),
            n_daily_rows=int(len(daily_df)),
            users_path=str(users_path),
            daily_path=str(daily_path),
            pre_window_days=float(pre_days),
            post_window_days=float(post_days),
            split_timestamp_ms=split_ts,
        )
    finally:
        con.close()


def prepare_criteo_panel(
    raw_criteo_path: Path,
    out_dir: Path,
    sample_rows: int = 100_000,
    seed: int = 42,
) -> DataSummary:
    """Ingest a sampled Criteo Uplift dataset via DuckDB for HTE and CUPAC audits."""
    if not raw_criteo_path.exists():
        raise FileNotFoundError(f"Criteo uplift file not found: {raw_criteo_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "criteo_users.parquet"

    con = duckdb.connect(database=":memory:")
    try:
        path_sql = str(raw_criteo_path.resolve()).replace("'", "''")
        reader_expr = (
            f"read_parquet('{path_sql}')"
            if raw_criteo_path.suffix.lower() == ".parquet"
            else f"read_csv_auto('{path_sql}', header=true)"
        )
        criteo_df = con.execute(
            f"""
            SELECT
                CAST(ROW_NUMBER() OVER () AS VARCHAR) AS user_id,
                CASE WHEN CAST(treatment AS INTEGER) = 1 THEN 'treatment' ELSE 'control' END
                    AS variant,
                CAST(f0 AS DOUBLE) AS pre_f0,
                CAST(f1 AS DOUBLE) AS pre_f1,
                CAST(f2 AS DOUBLE) AS pre_f2,
                CAST(f3 AS DOUBLE) AS pre_f3,
                CAST(f4 AS DOUBLE) AS pre_f4,
                CAST(f5 AS DOUBLE) AS pre_f5,
                CAST(f6 AS DOUBLE) AS pre_f6,
                CAST(f7 AS DOUBLE) AS pre_f7,
                CAST(f8 AS DOUBLE) AS pre_f8,
                CAST(f9 AS DOUBLE) AS pre_f9,
                CAST(f10 AS DOUBLE) AS pre_f10,
                CAST(f11 AS DOUBLE) AS pre_f11,
                CAST(conversion AS TINYINT) AS post_converted,
                CAST(visit AS BIGINT) AS post_clicks,
                CAST(exposure AS BIGINT) AS post_views,
                (CAST(conversion AS DOUBLE) * 50.0 + CAST(visit AS DOUBLE) * 2.0)
                    AS post_revenue_proxy
            FROM {reader_expr}
            USING SAMPLE reservoir({int(sample_rows)} ROWS) REPEATABLE ({int(seed)})
            """
        ).df()
        criteo_df.to_parquet(out_path, index=False)
        return DataSummary(
            source="criteo",
            n_users=int(len(criteo_df)),
            n_daily_rows=0,
            users_path=str(out_path),
            daily_path=None,
        )
    finally:
        con.close()


def prepare_data(
    raw_dir: Path = Path("data/raw"),
    out_dir: Path = Path("data/processed"),
    dgp_config: DGPConfig | None = None,
    force_synthetic: bool = False,
) -> tuple[DataSummary, str]:
    """Prepare Parquet panels from Retailrocket logs if present, else calibrated synthetic DGP."""
    raw_events = raw_dir / "events.csv"
    if raw_events.exists() and not force_synthetic:
        summary = prepare_retailrocket_panel(raw_events, out_dir=out_dir)
        msg = (
            f"Processed real Retailrocket logs from '{raw_events}' -> "
            f"{summary.n_users:,} users, {summary.n_daily_rows:,} user-day rows."
        )
        return summary, msg

    cfg = dgp_config or DGPConfig()
    _, _, syn_summary = generate_synthetic_experiment(cfg, out_dir=out_dir)
    if syn_summary is None:
        raise RuntimeError("Synthetic DGP failed to emit DataSummary when out_dir was provided.")
    msg = RETAILROCKET_INSTRUCTIONS.format(
        raw_dir=str(raw_dir),
        n_users=syn_summary.n_users,
        n_days=cfg.n_days,
    )
    return syn_summary, msg
