"""Data processing pipeline for the ad marketplace recommendation system.

Phase 1: Polars + DuckDB (both doing substantive work)
  - Polars: load parquets, feature engineering, joins, negative sampling
  - DuckDB: analytical queries — advertiser exposure statistics, temporal
    aggregations, data quality checks, cold-start analysis

Phase 2: Polars-only (DuckDB dropped; code remains for git history)

Pipeline steps:
  1. Load raw data from parquet
  2. Validate against schema
  3. Compute user-level features (via Polars)
  4. Compute advertiser-level features (via Polars)
  5. Run DuckDB analytical queries (exposure stats, temporal aggs, quality checks)
  6. Compute cross features (user-advertiser affinity)
  7. Temporal train/test split (80/20 by timestamp)
  8. Negative sampling (4:1 negatives-to-positives ratio)
  9. Output: train/test DataFrames, user features, advertiser features
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from tqdm import tqdm

from src.data.schema import (
    BaseConfig,
    DataConfig,
    InteractionRecord,
    PipelineConfig,
)
from src.features.engineering import (
    compute_advertiser_features,
    compute_cross_features,
    compute_user_category_preferences,
    compute_user_features,
)


@dataclass
class PipelineOutput:
    """Container for all pipeline outputs."""

    train_df: pl.DataFrame
    test_df: pl.DataFrame
    user_features: pl.DataFrame
    advertiser_features: pl.DataFrame
    user_category_prefs: pl.DataFrame
    cross_features: pl.DataFrame
    duckdb_quality_report: dict | None = None


# ---------------------------------------------------------------------------
# Step 1 & 2: Load and validate
# ---------------------------------------------------------------------------


def load_raw_data(data_dir: str = "data/raw") -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Load raw parquet files produced by the generator."""
    path = Path(data_dir)
    users = pl.read_parquet(path / "users.parquet")
    advertisers = pl.read_parquet(path / "advertisers.parquet")
    interactions = pl.read_parquet(path / "interactions.parquet")
    print(
        f"Loaded: {len(users):,} users, {len(advertisers):,} advertisers, "
        f"{len(interactions):,} interactions"
    )
    return users, advertisers, interactions


def validate_interactions(interactions: pl.DataFrame) -> pl.DataFrame:
    """Validate interaction records against schema constraints.

    Filters out any rows that violate schema bounds and reports counts.
    """
    n_before = len(interactions)

    valid = interactions.filter(
        pl.col("position").is_between(1, 10)
        & pl.col("clicked").is_in([0, 1])
        & pl.col("hour_of_day").is_between(0, 23)
        & pl.col("day_of_week").is_between(0, 6)
        & pl.col("device_type").is_between(0, 3)
    )

    n_after = len(valid)
    if n_before != n_after:
        print(f"  Schema validation: dropped {n_before - n_after:,} invalid rows")
    else:
        print("  Schema validation: all rows valid")

    return valid


# ---------------------------------------------------------------------------
# Step 5: DuckDB analytical queries (Phase 1 only)
# ---------------------------------------------------------------------------


def run_duckdb_analytics(
    interactions: pl.DataFrame,
    advertisers: pl.DataFrame,
) -> dict:
    """Run substantive analytical queries via DuckDB.

    DuckDB handles:
    1. Advertiser exposure distribution statistics (Gini, percentiles, concentration)
    2. Temporal aggregations (hourly/daily activity patterns, trend detection)
    3. Data quality checks (orphan references, duplicate detection, coverage)
    4. Cold-start advertiser analysis
    5. Position-CTR relationship verification

    Returns a quality report dict used downstream for logging and dashboard.
    """
    con = duckdb.connect()

    # Register Polars DataFrames as DuckDB views
    con.register("interactions", interactions.to_arrow())
    con.register("advertisers", advertisers.to_arrow())

    report: dict = {}

    # -----------------------------------------------------------------------
    # 1. Advertiser exposure distribution — Gini coefficient & concentration
    # -----------------------------------------------------------------------
    exposure_stats = con.execute("""
        WITH adv_exposure AS (
            SELECT
                advertiser_id,
                COUNT(*) AS impressions,
                SUM(clicked) AS clicks,
                AVG(clicked) AS ctr
            FROM interactions
            GROUP BY advertiser_id
        ),
        ordered AS (
            SELECT
                impressions,
                ROW_NUMBER() OVER (ORDER BY impressions) AS rn,
                COUNT(*) OVER () AS n
            FROM adv_exposure
        ),
        gini_parts AS (
            SELECT
                SUM(impressions) AS total_imp,
                SUM(impressions * (2 * rn - n - 1)) AS gini_numerator,
                n
            FROM ordered
            GROUP BY n
        )
        SELECT
            gini_numerator * 1.0 / (n * total_imp) AS gini_coefficient,
            n AS n_advertisers_with_impressions
        FROM gini_parts
    """).fetchone()
    report["exposure_gini"] = exposure_stats[0]
    report["n_advertisers_with_impressions"] = exposure_stats[1]

    # Top-5% concentration ratio
    concentration = con.execute("""
        WITH adv_imp AS (
            SELECT advertiser_id, COUNT(*) AS impressions
            FROM interactions GROUP BY advertiser_id
        ),
        ranked AS (
            SELECT
                impressions,
                NTILE(20) OVER (ORDER BY impressions DESC) AS ventile
            FROM adv_imp
        )
        SELECT
            SUM(CASE WHEN ventile = 1 THEN impressions ELSE 0 END) * 1.0
            / SUM(impressions) AS top_5pct_share,
            PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY impressions) AS median_impressions,
            PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY impressions) AS p95_impressions,
            PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY impressions) AS p99_impressions
        FROM ranked
    """).fetchone()
    report["top_5pct_concentration"] = concentration[0]
    report["median_impressions"] = concentration[1]
    report["p95_impressions"] = concentration[2]
    report["p99_impressions"] = concentration[3]

    # -----------------------------------------------------------------------
    # 2. Temporal aggregations — hourly/daily activity and CTR trends
    # -----------------------------------------------------------------------
    hourly_patterns = con.execute("""
        SELECT
            hour_of_day,
            COUNT(*) AS impressions,
            SUM(clicked) AS clicks,
            AVG(clicked) AS ctr,
            COUNT(DISTINCT user_id) AS unique_users
        FROM interactions
        GROUP BY hour_of_day
        ORDER BY hour_of_day
    """).fetchdf()
    report["hourly_patterns"] = hourly_patterns

    daily_patterns = con.execute("""
        SELECT
            day_of_week,
            COUNT(*) AS impressions,
            SUM(clicked) AS clicks,
            AVG(clicked) AS ctr
        FROM interactions
        GROUP BY day_of_week
        ORDER BY day_of_week
    """).fetchdf()
    report["daily_patterns"] = daily_patterns

    # Weekly CTR trend over the 90-day window
    weekly_trend = con.execute("""
        WITH weekly AS (
            SELECT
                (timestamp - (SELECT MIN(timestamp) FROM interactions))
                    / (86400 * 7) AS week_num,
                AVG(clicked) AS weekly_ctr,
                COUNT(*) AS weekly_impressions
            FROM interactions
            GROUP BY week_num
        )
        SELECT
            week_num, weekly_ctr, weekly_impressions,
            weekly_ctr - LAG(weekly_ctr) OVER (ORDER BY week_num) AS ctr_delta
        FROM weekly
        ORDER BY week_num
    """).fetchdf()
    report["weekly_trend"] = weekly_trend

    # -----------------------------------------------------------------------
    # 3. Data quality checks — orphans, duplicates, coverage
    # -----------------------------------------------------------------------
    quality_checks = con.execute("""
        SELECT
            -- Users in interactions but not in advertiser table (should be 0)
            (SELECT COUNT(DISTINCT advertiser_id) FROM interactions
             WHERE advertiser_id NOT IN (SELECT advertiser_id FROM advertisers)
            ) AS orphan_advertisers,
            -- Duplicate exact rows (same user, advertiser, timestamp)
            (SELECT COUNT(*) FROM (
                SELECT user_id, advertiser_id, timestamp, COUNT(*) AS cnt
                FROM interactions
                GROUP BY user_id, advertiser_id, timestamp
                HAVING cnt > 1
            )) AS duplicate_groups,
            -- User coverage: fraction of users with at least 1 interaction
            (SELECT COUNT(DISTINCT user_id) FROM interactions) AS active_users,
            -- Advertiser coverage: fraction of advertisers with at least 1 interaction
            (SELECT COUNT(DISTINCT advertiser_id) FROM interactions) AS active_advertisers,
            -- Total interactions
            (SELECT COUNT(*) FROM interactions) AS total_interactions
    """).fetchone()
    report["orphan_advertisers"] = quality_checks[0]
    report["duplicate_groups"] = quality_checks[1]
    report["active_users"] = quality_checks[2]
    report["active_advertisers"] = quality_checks[3]
    report["total_interactions"] = quality_checks[4]

    # -----------------------------------------------------------------------
    # 4. Cold-start advertiser analysis
    # -----------------------------------------------------------------------
    cold_start_analysis = con.execute("""
        WITH cold AS (
            SELECT advertiser_id
            FROM advertisers
            WHERE account_age_days < 7
        ),
        cold_stats AS (
            SELECT
                i.advertiser_id,
                COUNT(*) AS n_interactions,
                SUM(i.clicked) AS n_clicks,
                AVG(i.clicked) AS ctr
            FROM interactions i
            INNER JOIN cold c ON i.advertiser_id = c.advertiser_id
            GROUP BY i.advertiser_id
        )
        SELECT
            COUNT(*) AS cold_advertisers_with_data,
            AVG(n_interactions) AS avg_interactions,
            MAX(n_interactions) AS max_interactions,
            AVG(ctr) AS avg_ctr,
            (SELECT COUNT(*) FROM cold) AS total_cold_advertisers,
            (SELECT COUNT(*) FROM cold
             WHERE advertiser_id NOT IN (SELECT advertiser_id FROM interactions)
            ) AS cold_with_zero_interactions
        FROM cold_stats
    """).fetchone()
    report["cold_start"] = {
        "with_data": cold_start_analysis[0],
        "avg_interactions": cold_start_analysis[1],
        "max_interactions": cold_start_analysis[2],
        "avg_ctr": cold_start_analysis[3],
        "total_cold": cold_start_analysis[4],
        "zero_interactions": cold_start_analysis[5],
    }

    # -----------------------------------------------------------------------
    # 5. Position-CTR relationship verification
    # -----------------------------------------------------------------------
    position_ctr = con.execute("""
        SELECT
            position,
            COUNT(*) AS impressions,
            AVG(clicked) AS ctr,
            -- Verify monotonic decrease: each position's CTR <= previous
            CASE
                WHEN LAG(AVG(clicked)) OVER (ORDER BY position) IS NULL THEN true
                WHEN AVG(clicked) <= LAG(AVG(clicked)) OVER (ORDER BY position) THEN true
                ELSE false
            END AS monotonic_decrease
        FROM interactions
        GROUP BY position
        ORDER BY position
    """).fetchdf()
    report["position_ctr"] = position_ctr
    report["position_bias_monotonic"] = bool(position_ctr["monotonic_decrease"].all())

    con.close()
    return report


def print_quality_report(report: dict) -> None:
    """Pretty-print the DuckDB quality report."""
    print("\n--- DuckDB Quality Report ---")
    print(f"  Exposure Gini coefficient:     {report['exposure_gini']:.4f}")
    print(f"  Top 5% concentration:          {report['top_5pct_concentration']:.4f}")
    print(f"  Median impressions/advertiser: {report['median_impressions']:.0f}")
    print(f"  P95 impressions/advertiser:    {report['p95_impressions']:.0f}")
    print(f"  P99 impressions/advertiser:    {report['p99_impressions']:.0f}")
    print(f"  Advertisers with impressions:  {report['n_advertisers_with_impressions']}")
    print(f"  Active users:                  {report['active_users']}")
    print(f"  Active advertisers:            {report['active_advertisers']}")
    print(f"  Orphan advertiser refs:        {report['orphan_advertisers']}")
    print(f"  Duplicate groups:              {report['duplicate_groups']}")
    print(f"  Position bias monotonic:       {report['position_bias_monotonic']}")

    cs = report["cold_start"]
    print(f"  Cold-start total:              {cs['total_cold']}")
    print(f"  Cold-start with data:          {cs['with_data']}")
    print(f"  Cold-start zero interactions:  {cs['zero_interactions']}")
    print(f"  Cold-start avg interactions:   {cs['avg_interactions']:.1f}")
    print(f"  Cold-start max interactions:   {cs['max_interactions']}")


# ---------------------------------------------------------------------------
# Step 7: Temporal train/test split
# ---------------------------------------------------------------------------


def temporal_split(
    interactions: pl.DataFrame,
    split_ratio: float = 0.8,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split interactions by timestamp: first 80% train, last 20% test.

    The split point is the timestamp at the split_ratio quantile.
    """
    # interactions should already be sorted by timestamp
    split_idx = int(len(interactions) * split_ratio)
    split_ts = interactions["timestamp"].sort().gather(split_idx)

    train = interactions.filter(pl.col("timestamp") <= split_ts)
    test = interactions.filter(pl.col("timestamp") > split_ts)

    print(f"  Temporal split: {len(train):,} train, {len(test):,} test")
    print(f"  Split timestamp: {split_ts}")

    return train, test


# ---------------------------------------------------------------------------
# Step 8: Negative sampling
# ---------------------------------------------------------------------------


def negative_sampling(
    interactions: pl.DataFrame,
    n_advertisers: int,
    neg_ratio: int = 4,
    seed: int = 42,
) -> pl.DataFrame:
    """Add negative samples to the interaction DataFrame.

    For each positive (clicked=1) interaction, sample neg_ratio advertisers
    that the user did NOT interact with in that context, and add them as
    clicked=0 rows. For existing clicked=0 rows (unclicked impressions),
    keep them as-is.

    This creates the 4:1 negative-to-positive ratio needed for implicit
    feedback training.
    """
    rng = np.random.default_rng(seed)

    positives = interactions.filter(pl.col("clicked") == 1)
    n_positives = len(positives)

    if n_positives == 0:
        return interactions

    # For each positive, we need to generate neg_ratio negatives
    n_negatives = n_positives * neg_ratio

    # Build set of (user_id, advertiser_id) pairs that already exist
    existing_pairs = set(
        zip(
            interactions["user_id"].to_list(),
            interactions["advertiser_id"].to_list(),
        )
    )

    # Vectorized negative generation with rejection of existing pairs
    pos_user_ids = positives["user_id"].to_numpy()
    pos_timestamps = positives["timestamp"].to_numpy()
    pos_hours = positives["hour_of_day"].to_numpy()
    pos_dows = positives["day_of_week"].to_numpy()
    pos_devices = positives["device_type"].to_numpy()

    # Repeat each positive neg_ratio times
    neg_user_ids = np.repeat(pos_user_ids, neg_ratio)
    neg_timestamps = np.repeat(pos_timestamps, neg_ratio)
    neg_hours = np.repeat(pos_hours, neg_ratio)
    neg_dows = np.repeat(pos_dows, neg_ratio)
    neg_devices = np.repeat(pos_devices, neg_ratio)

    # Sample random advertiser IDs
    neg_adv_ids = rng.integers(0, n_advertisers, size=n_negatives)

    # Rejection: replace collisions (where sampled negative is an existing pair)
    for i in range(n_negatives):
        attempts = 0
        while (neg_user_ids[i], neg_adv_ids[i]) in existing_pairs and attempts < 10:
            neg_adv_ids[i] = rng.integers(0, n_advertisers)
            attempts += 1

    # Random positions for negative samples
    neg_positions = rng.integers(1, 11, size=n_negatives)

    neg_df = pl.DataFrame(
        {
            "user_id": neg_user_ids.astype(np.int64),
            "advertiser_id": neg_adv_ids.astype(np.int64),
            "timestamp": neg_timestamps.astype(np.int64),
            "position": neg_positions.astype(np.int32),
            "clicked": np.zeros(n_negatives, dtype=np.int32),
            "hour_of_day": neg_hours.astype(np.int32),
            "day_of_week": neg_dows.astype(np.int32),
            "device_type": neg_devices.astype(np.int32),
        }
    )

    result = pl.concat([interactions, neg_df]).sort("timestamp")
    print(
        f"  Negative sampling: {n_positives:,} positives × {neg_ratio} = "
        f"{n_negatives:,} negatives added, total {len(result):,}"
    )
    return result


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------


def run_pipeline(
    config: BaseConfig,
    data_dir: str = "data/raw",
    output_dir: str = "data/processed",
) -> PipelineOutput:
    """Run the full data processing pipeline.

    Phase 1 (engine="polars+duckdb"): uses both Polars and DuckDB.
    Phase 2 (engine="polars"): Polars only.
    """
    pipeline_config = getattr(config, "pipeline", PipelineConfig())
    engine = pipeline_config.engine
    data_config = config.data

    print(f"=== Running pipeline (engine={engine}) ===\n")

    # Step 1: Load raw data (Polars)
    print("[1/8] Loading raw data...")
    users, advertisers, interactions = load_raw_data(data_dir)

    # Step 2: Validate schema (Polars)
    print("[2/8] Validating schema...")
    interactions = validate_interactions(interactions)

    # Step 3: Compute user features (Polars)
    print("[3/8] Computing user features...")
    user_features = compute_user_features(interactions, users)
    user_cat_prefs = compute_user_category_preferences(
        interactions, advertisers, n_categories=data_config.n_ad_categories
    )
    print(f"  User features: {user_features.shape}")

    # Step 4: Compute advertiser features (Polars)
    print("[4/8] Computing advertiser features...")
    advertiser_features = compute_advertiser_features(interactions, advertisers)
    print(f"  Advertiser features: {advertiser_features.shape}")

    # Step 5: DuckDB analytics (Phase 1 only)
    quality_report = None
    if engine == "polars+duckdb":
        print("[5/8] Running DuckDB analytical queries...")
        quality_report = run_duckdb_analytics(interactions, advertisers)
        print_quality_report(quality_report)
    else:
        print("[5/8] Skipping DuckDB analytics (Polars-only mode)")

    # Step 6: Compute cross features (Polars)
    print("[6/8] Computing cross features...")
    cross_features = compute_cross_features(interactions, advertisers)
    print(f"  Cross features: {cross_features.shape}")

    # Step 7: Temporal train/test split (Polars)
    print("[7/8] Temporal train/test split...")
    train_df, test_df = temporal_split(
        interactions, split_ratio=data_config.temporal_split_ratio
    )

    # Step 8: Negative sampling on train set (Polars + NumPy)
    print("[8/8] Negative sampling (4:1 ratio)...")
    train_df = negative_sampling(
        train_df,
        n_advertisers=data_config.n_advertisers,
        neg_ratio=4,
        seed=config.seed,
    )

    # Save processed data
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_df.write_parquet(out_path / "train.parquet")
    test_df.write_parquet(out_path / "test.parquet")
    user_features.write_parquet(out_path / "user_features.parquet")
    advertiser_features.write_parquet(out_path / "advertiser_features.parquet")
    user_cat_prefs.write_parquet(out_path / "user_category_prefs.parquet")
    cross_features.write_parquet(out_path / "cross_features.parquet")

    print(f"\nSaved processed data to {out_path}/")
    print(f"  Train: {train_df.shape}, Test: {test_df.shape}")

    return PipelineOutput(
        train_df=train_df,
        test_df=test_df,
        user_features=user_features,
        advertiser_features=advertiser_features,
        user_category_prefs=user_cat_prefs,
        cross_features=cross_features,
        duckdb_quality_report=quality_report,
    )
