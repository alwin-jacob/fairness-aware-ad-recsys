"""Feature extraction for users, advertisers, and cross features.

Computes:
- User-level: click history, category preferences, activity recency
- Advertiser-level: historical CTR, impression count, budget utilization
- Cross features: user-advertiser affinity from historical interactions
"""

from __future__ import annotations

import numpy as np
import polars as pl


def compute_user_features(
    interactions: pl.DataFrame,
    users: pl.DataFrame,
) -> pl.DataFrame:
    """Compute user-level features from interaction history.

    Features:
    - total_clicks: total number of clicks by the user
    - total_impressions: total number of impressions seen
    - user_ctr: user's historical click-through rate
    - n_unique_advertisers: number of distinct advertisers interacted with
    - n_unique_categories: number of distinct ad categories clicked
    - activity_recency: seconds since last interaction (relative to max timestamp)
    - avg_position_clicked: average position of clicked ads
    - click_entropy: entropy of click distribution across categories
    - preferred_hour: most common hour of day for interactions
    - preferred_device: most common device type
    """
    max_ts = interactions["timestamp"].max()

    user_stats = interactions.group_by("user_id").agg(
        pl.col("clicked").sum().alias("total_clicks"),
        pl.col("clicked").count().alias("total_impressions"),
        pl.col("clicked").mean().alias("user_ctr"),
        pl.col("advertiser_id").n_unique().alias("n_unique_advertisers"),
        pl.col("timestamp").max().alias("last_interaction_ts"),
        pl.col("hour_of_day").mode().first().alias("preferred_hour"),
        pl.col("device_type").mode().first().alias("preferred_device"),
    )

    # Average position of clicked ads
    clicked_pos = (
        interactions.filter(pl.col("clicked") == 1)
        .group_by("user_id")
        .agg(pl.col("position").mean().alias("avg_position_clicked"))
    )

    # Category click distribution per user (need advertiser info for category)
    # This will be joined later in the pipeline; here compute what we can
    # from the interactions alone

    user_stats = user_stats.with_columns(
        (max_ts - pl.col("last_interaction_ts")).alias("activity_recency"),
    ).drop("last_interaction_ts")

    user_stats = user_stats.join(clicked_pos, on="user_id", how="left").with_columns(
        pl.col("avg_position_clicked").fill_null(5.5),
    )

    # Join back with user demographics
    result = users.join(user_stats, on="user_id", how="left")

    # Fill nulls for users with no interactions
    result = result.with_columns(
        pl.col("total_clicks").fill_null(0),
        pl.col("total_impressions").fill_null(0),
        pl.col("user_ctr").fill_null(0.0),
        pl.col("n_unique_advertisers").fill_null(0),
        pl.col("activity_recency").fill_null(pl.col("activity_recency").max()),
        pl.col("preferred_hour").fill_null(12),
        pl.col("preferred_device").fill_null(0),
    )

    return result


def compute_user_category_preferences(
    interactions: pl.DataFrame,
    advertisers: pl.DataFrame,
    n_categories: int = 50,
) -> pl.DataFrame:
    """Compute per-user click distribution across ad categories.

    Returns DataFrame with user_id and category_pref_0..category_pref_{n-1}
    representing the fraction of clicks in each category.
    """
    # Join interactions with advertiser categories
    with_cats = interactions.join(
        advertisers.select("advertiser_id", "ad_category"),
        on="advertiser_id",
        how="left",
    )

    # Count clicks per user per category
    user_cat_clicks = (
        with_cats.filter(pl.col("clicked") == 1)
        .group_by("user_id", "ad_category")
        .agg(pl.col("clicked").sum().alias("cat_clicks"))
    )

    # Total clicks per user
    user_total = user_cat_clicks.group_by("user_id").agg(
        pl.col("cat_clicks").sum().alias("total_cat_clicks")
    )

    user_cat_clicks = user_cat_clicks.join(user_total, on="user_id", how="left")
    user_cat_clicks = user_cat_clicks.with_columns(
        (pl.col("cat_clicks") / pl.col("total_cat_clicks")).alias("cat_fraction")
    )

    # Pivot to wide format — one column per category
    user_cat_wide = user_cat_clicks.pivot(
        on="ad_category",
        index="user_id",
        values="cat_fraction",
    )

    # Rename columns and fill nulls
    rename_map = {}
    for col_name in user_cat_wide.columns:
        if col_name != "user_id":
            rename_map[col_name] = f"category_pref_{col_name}"
    user_cat_wide = user_cat_wide.rename(rename_map)

    # Ensure all category columns exist
    for i in range(n_categories):
        col = f"category_pref_{i}"
        if col not in user_cat_wide.columns:
            user_cat_wide = user_cat_wide.with_columns(pl.lit(0.0).alias(col))

    # Fill nulls with 0
    cat_cols = [f"category_pref_{i}" for i in range(n_categories)]
    user_cat_wide = user_cat_wide.with_columns(
        [pl.col(c).fill_null(0.0) for c in cat_cols]
    ).select(["user_id"] + cat_cols)

    return user_cat_wide


def compute_advertiser_features(
    interactions: pl.DataFrame,
    advertisers: pl.DataFrame,
) -> pl.DataFrame:
    """Compute advertiser-level features from interaction history.

    Features:
    - historical_ctr: advertiser's overall click-through rate
    - impression_count: total number of impressions
    - click_count: total number of clicks
    - budget_utilization: estimated fraction of daily budget consumed
    - avg_position: average position in which the ad was shown
    - unique_users_reached: number of distinct users who saw this ad
    - ctr_position_1: CTR when shown at position 1 (premium placement performance)
    - ctr_trend: difference in CTR between second half and first half of data
    """
    max_ts = interactions["timestamp"].max()
    min_ts = interactions["timestamp"].min()
    mid_ts = (max_ts + min_ts) // 2
    n_days = max(1, (max_ts - min_ts) / 86400)

    adv_stats = interactions.group_by("advertiser_id").agg(
        pl.col("clicked").mean().alias("historical_ctr"),
        pl.col("clicked").count().alias("impression_count"),
        pl.col("clicked").sum().alias("click_count"),
        pl.col("position").mean().alias("avg_position"),
        pl.col("user_id").n_unique().alias("unique_users_reached"),
    )

    # CTR at position 1
    pos1_ctr = (
        interactions.filter(pl.col("position") == 1)
        .group_by("advertiser_id")
        .agg(pl.col("clicked").mean().alias("ctr_position_1"))
    )

    # CTR trend: second half minus first half
    first_half_ctr = (
        interactions.filter(pl.col("timestamp") <= mid_ts)
        .group_by("advertiser_id")
        .agg(pl.col("clicked").mean().alias("ctr_first_half"))
    )
    second_half_ctr = (
        interactions.filter(pl.col("timestamp") > mid_ts)
        .group_by("advertiser_id")
        .agg(pl.col("clicked").mean().alias("ctr_second_half"))
    )

    adv_stats = (
        adv_stats.join(pos1_ctr, on="advertiser_id", how="left")
        .join(first_half_ctr, on="advertiser_id", how="left")
        .join(second_half_ctr, on="advertiser_id", how="left")
    )

    adv_stats = adv_stats.with_columns(
        (pl.col("ctr_second_half") - pl.col("ctr_first_half")).alias("ctr_trend"),
    ).drop("ctr_first_half", "ctr_second_half")

    # Join with advertiser metadata
    result = advertisers.join(adv_stats, on="advertiser_id", how="left")

    # Budget utilization: (impression_count * bid_price / n_days) / daily_budget
    result = result.with_columns(
        (
            pl.col("impression_count") * pl.col("bid_price") / n_days / pl.col("daily_budget")
        ).alias("budget_utilization"),
    )

    # Fill nulls for advertisers with no interactions (cold-start)
    result = result.with_columns(
        pl.col("historical_ctr").fill_null(0.0),
        pl.col("impression_count").fill_null(0),
        pl.col("click_count").fill_null(0),
        pl.col("avg_position").fill_null(5.5),
        pl.col("unique_users_reached").fill_null(0),
        pl.col("ctr_position_1").fill_null(0.0),
        pl.col("ctr_trend").fill_null(0.0),
        pl.col("budget_utilization").fill_null(0.0),
    )

    return result


def compute_cross_features(
    interactions: pl.DataFrame,
    advertisers: pl.DataFrame,
) -> pl.DataFrame:
    """Compute user-advertiser affinity scores from historical interactions.

    For each (user_id, advertiser_id) pair in the data, computes:
    - pair_impressions: number of times this user saw this advertiser's ad
    - pair_clicks: number of times this user clicked this advertiser's ad
    - pair_ctr: historical CTR for this specific pair
    - user_category_affinity: user's CTR for this advertiser's category
    """
    # Direct pair statistics
    pair_stats = interactions.group_by("user_id", "advertiser_id").agg(
        pl.col("clicked").count().alias("pair_impressions"),
        pl.col("clicked").sum().alias("pair_clicks"),
        pl.col("clicked").mean().alias("pair_ctr"),
    )

    # User-category affinity: user's CTR for the advertiser's ad_category
    with_cats = interactions.join(
        advertisers.select("advertiser_id", "ad_category"),
        on="advertiser_id",
        how="left",
    )

    user_cat_ctr = (
        with_cats.group_by("user_id", "ad_category")
        .agg(pl.col("clicked").mean().alias("user_category_affinity"))
    )

    # Join category affinity back to pair stats via advertiser's category
    pair_stats = pair_stats.join(
        advertisers.select("advertiser_id", "ad_category"),
        on="advertiser_id",
        how="left",
    )

    pair_stats = pair_stats.join(
        user_cat_ctr,
        on=["user_id", "ad_category"],
        how="left",
    ).with_columns(
        pl.col("user_category_affinity").fill_null(0.0),
    )

    return pair_stats
