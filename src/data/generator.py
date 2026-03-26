"""Synthetic data generation for the ad marketplace recommendation system.

Generates 50K users, 5K advertisers, and 2M+ interactions with:
- Power-law advertiser popularity (top 5% capture ~80% impressions)
- Temporal patterns over 90 days (hourly/daily seasonality)
- Position-biased clicks (higher positions → more clicks)
- Cold-start advertisers (10% with <5 interactions)
- Realistic CTR (~2-5% overall)
- Budget-constrained advertiser exposure
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl
from tqdm import tqdm

from src.data.schema import DataConfig


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def generate_users(
    n_users: int,
    n_segments: int = 8,
    interest_dim: int = 16,
    rng: np.random.Generator | None = None,
) -> pl.DataFrame:
    """Generate user profiles with mixture-of-Gaussians interest vectors."""
    if rng is None:
        rng = np.random.default_rng(42)

    age_buckets = rng.integers(0, 6, size=n_users)
    genders = rng.integers(0, 3, size=n_users)
    location_tiers = rng.integers(0, 3, size=n_users)

    # Mixture of Gaussians for interest vectors — creates user segments
    segment_assignments = rng.integers(0, n_segments, size=n_users)
    segment_centers = rng.standard_normal((n_segments, interest_dim)) * 1.5
    interest_vectors = np.zeros((n_users, interest_dim), dtype=np.float32)
    for seg in range(n_segments):
        mask = segment_assignments == seg
        count = mask.sum()
        if count > 0:
            interest_vectors[mask] = (
                segment_centers[seg] + rng.standard_normal((count, interest_dim)) * 0.5
            )

    # Normalize to unit vectors for stable dot products
    norms = np.linalg.norm(interest_vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    interest_vectors = interest_vectors / norms

    return pl.DataFrame(
        {
            "user_id": np.arange(n_users, dtype=np.int64),
            "age_bucket": age_buckets.astype(np.int32),
            "gender": genders.astype(np.int32),
            "location_tier": location_tiers.astype(np.int32),
        }
    ).with_columns(
        pl.Series(
            "interest_vector",
            [row.tolist() for row in interest_vectors],
            dtype=pl.List(pl.Float32),
        )
    ), interest_vectors


def generate_advertisers(
    n_advertisers: int,
    n_ad_categories: int,
    bid_range: list[float],
    budget_range: list[float],
    cold_start_frac: float,
    rng: np.random.Generator | None = None,
) -> pl.DataFrame:
    """Generate advertiser profiles with log-normal bids/budgets and Beta quality."""
    if rng is None:
        rng = np.random.default_rng(42)

    ad_categories = rng.integers(0, n_ad_categories, size=n_advertisers)

    # Log-normal bid prices clipped to range
    raw_bids = rng.lognormal(mean=0.5, sigma=0.8, size=n_advertisers)
    bid_min, bid_max = bid_range
    bid_prices = np.clip(raw_bids, bid_min, bid_max).astype(np.float64)

    # Log-normal daily budgets clipped to range
    raw_budgets = rng.lognormal(mean=6.0, sigma=1.2, size=n_advertisers)
    budget_min, budget_max = budget_range
    daily_budgets = np.clip(raw_budgets, budget_min, budget_max).astype(np.float64)

    # Quality score from Beta distribution
    quality_scores = rng.beta(2.0, 5.0, size=n_advertisers).astype(np.float64)

    # Account age: cold-start advertisers (10%) get <7 days
    n_cold = int(n_advertisers * cold_start_frac)
    account_age_days = np.zeros(n_advertisers, dtype=np.int32)
    account_age_days[:n_cold] = rng.integers(0, 7, size=n_cold)
    account_age_days[n_cold:] = rng.integers(7, 365, size=n_advertisers - n_cold)
    # Shuffle so cold-start advertisers are not all at the front
    rng.shuffle(account_age_days)

    return pl.DataFrame(
        {
            "advertiser_id": np.arange(n_advertisers, dtype=np.int64),
            "ad_category": ad_categories.astype(np.int32),
            "bid_price": bid_prices,
            "daily_budget": daily_budgets,
            "quality_score": quality_scores,
            "account_age_days": account_age_days,
        }
    )


def _build_category_embeddings(
    n_categories: int,
    interest_dim: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create normalized category embeddings in the same space as user interests."""
    embeddings = rng.standard_normal((n_categories, interest_dim)).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-8)


def _hourly_activity_weight(hour: int) -> float:
    """More activity in evenings (17-22), less in early morning (2-6)."""
    if 2 <= hour <= 6:
        return 0.3
    elif 7 <= hour <= 9:
        return 0.7
    elif 10 <= hour <= 16:
        return 0.8
    elif 17 <= hour <= 22:
        return 1.0
    else:
        return 0.5


def _daily_activity_weight(day_of_week: int) -> float:
    """Weekdays slightly more active than weekends."""
    if day_of_week < 5:  # Mon-Fri
        return 1.0
    return 0.7


def generate_interactions(
    users_df: pl.DataFrame,
    user_interest_vectors: np.ndarray,
    advertisers_df: pl.DataFrame,
    n_interactions: int,
    n_ad_categories: int,
    power_law_alpha: float,
    rng: np.random.Generator | None = None,
) -> pl.DataFrame:
    """Generate 2M+ interactions with power-law popularity and realistic click model.

    Click probability: P(click) = sigmoid(relevance + position_bias + quality_bonus + noise)
      - relevance = dot(user_interest, category_embedding)
      - position_bias = -0.3 * log(position)
      - quality_bonus = 0.2 * quality_score
      - noise ~ N(0, 0.1)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n_users = len(users_df)
    n_advertisers = len(advertisers_df)
    interest_dim = user_interest_vectors.shape[1]

    # Category embeddings for relevance computation
    category_embeddings = _build_category_embeddings(n_ad_categories, interest_dim, rng)

    # Per-advertiser embeddings: each advertiser gets its own vector in user-interest
    # space, composed of its category embedding + a small individual offset.
    # This creates learnable user-item affinity patterns for ALS.
    adv_categories_arr = advertisers_df["ad_category"].to_numpy()
    advertiser_embeddings = category_embeddings[adv_categories_arr].copy()
    adv_individual_offset = rng.standard_normal((n_advertisers, interest_dim)).astype(np.float32) * 0.3
    advertiser_embeddings += adv_individual_offset
    adv_norms = np.linalg.norm(advertiser_embeddings, axis=1, keepdims=True)
    advertiser_embeddings /= np.maximum(adv_norms, 1e-8)

    # Advertiser arrays for vectorized access
    adv_categories = adv_categories_arr
    adv_quality = advertisers_df["quality_score"].to_numpy()
    adv_bid = advertisers_df["bid_price"].to_numpy()
    adv_daily_budget = advertisers_df["daily_budget"].to_numpy()

    # Power-law advertiser popularity distribution
    # P(advertiser_i) ~ (rank_i)^(-alpha)
    ranks = np.arange(1, n_advertisers + 1, dtype=np.float64)
    popularity = ranks ** (-power_law_alpha)
    popularity /= popularity.sum()

    # Temporal setup: 90-day span
    base_timestamp = 1_700_000_000  # ~Nov 2023
    seconds_per_day = 86400
    total_seconds = 90 * seconds_per_day

    # Pre-compute hourly and daily weights for acceptance-rejection sampling
    hourly_weights = np.array([_hourly_activity_weight(h) for h in range(24)])
    daily_weights = np.array([_daily_activity_weight(d) for d in range(7)])

    # Generate in chunks for memory efficiency
    chunk_size = 500_000
    n_chunks = math.ceil(n_interactions / chunk_size)

    all_chunks = []
    # Track daily budget consumption per advertiser (simplified: per-day counter)
    # We use a running budget factor that penalizes high-spend advertisers
    advertiser_impression_count = np.zeros(n_advertisers, dtype=np.int64)

    for chunk_idx in tqdm(range(n_chunks), desc="Generating interactions"):
        current_chunk_size = min(chunk_size, n_interactions - chunk_idx * chunk_size)
        if current_chunk_size <= 0:
            break

        # Sample users uniformly
        user_ids = rng.integers(0, n_users, size=current_chunk_size)

        # Sample advertisers with power-law popularity
        advertiser_ids = rng.choice(n_advertisers, size=current_chunk_size, p=popularity)

        # Budget exhaustion: reduce probability of selecting over-budget advertisers
        # by re-sampling those whose impression cost exceeds daily budget
        impressions_per_day = advertiser_impression_count / 90.0  # avg daily
        cost_per_day = impressions_per_day * adv_bid
        budget_ratio = cost_per_day / np.maximum(adv_daily_budget, 1e-8)
        over_budget_mask = budget_ratio[advertiser_ids] > 1.0
        if over_budget_mask.any():
            n_resample = over_budget_mask.sum()
            # Resample from advertisers that are not over budget
            under_budget = budget_ratio < 1.0
            if under_budget.any():
                adjusted_pop = popularity.copy()
                adjusted_pop[~under_budget] = 0
                adj_sum = adjusted_pop.sum()
                if adj_sum > 0:
                    adjusted_pop /= adj_sum
                    advertiser_ids[over_budget_mask] = rng.choice(
                        n_advertisers, size=n_resample, p=adjusted_pop
                    )

        advertiser_impression_count += np.bincount(
            advertiser_ids, minlength=n_advertisers
        )

        # Timestamps with temporal patterns
        raw_offsets = rng.integers(0, total_seconds, size=current_chunk_size)
        timestamps = base_timestamp + raw_offsets

        # Apply temporal acceptance-rejection to create hourly/daily patterns
        hours = (raw_offsets % seconds_per_day) // 3600
        # Day of week: base_timestamp is a Monday-ish day
        days_since_start = raw_offsets // seconds_per_day
        day_of_week = days_since_start % 7

        temporal_weights = hourly_weights[hours] * daily_weights[day_of_week]
        accept = rng.random(current_chunk_size) < temporal_weights
        # For rejected samples, shift to a nearby accepted time
        rejected_mask = ~accept
        if rejected_mask.any():
            n_rejected = rejected_mask.sum()
            # Shift rejected to evening hours (18-21) on weekdays
            new_hours = rng.integers(17, 22, size=n_rejected)
            new_day_offsets = rng.integers(0, 90, size=n_rejected)
            # Bias toward weekdays
            new_dow = new_day_offsets % 7
            weekday_mask = new_dow < 5
            if not weekday_mask.all():
                adjust = rng.integers(1, 3, size=(~weekday_mask).sum())
                new_day_offsets[~weekday_mask] += adjust
                new_day_offsets[~weekday_mask] = np.minimum(
                    new_day_offsets[~weekday_mask], 89
                )
            new_offsets = new_day_offsets * seconds_per_day + new_hours * 3600
            raw_offsets[rejected_mask] = new_offsets
            timestamps[rejected_mask] = base_timestamp + new_offsets
            hours[rejected_mask] = new_hours
            day_of_week[rejected_mask] = new_day_offsets % 7

        # Positions 1-10 (uniform)
        positions = rng.integers(1, 11, size=current_chunk_size)

        # Device types 0-3
        device_types = rng.integers(0, 4, size=current_chunk_size)

        # Click probability model
        # relevance = dot(user_interest, advertiser_embedding) — per-advertiser affinity
        user_vecs = user_interest_vectors[user_ids]  # (chunk, 16)
        adv_vecs = advertiser_embeddings[advertiser_ids]  # (chunk, 16)
        relevance = np.sum(user_vecs * adv_vecs, axis=1)

        # Amplify relevance so user-item affinity dominates the click decision.
        # This creates strong, learnable patterns that ALS can recover.
        # With 2.5x amplification on normalized vectors, high-affinity pairs
        # get relevance ~2.5 while low-affinity pairs get ~0 or negative.
        relevance = relevance * 2.0

        # position_bias = -0.3 * log(position)
        position_bias = -0.3 * np.log(positions.astype(np.float64))

        # quality_bonus = 0.2 * quality_score
        quality_bonus = 0.2 * adv_quality[advertiser_ids]

        # noise ~ N(0, 0.1)
        noise = rng.normal(0, 0.1, size=current_chunk_size)

        # P(click) = sigmoid(relevance + position_bias + quality_bonus + noise)
        logits = relevance + position_bias + quality_bonus + noise
        # Shift logits to target ~2-5% CTR
        # sigmoid(-3) ≈ 0.047, sigmoid(-3.5) ≈ 0.029
        logits = logits - 3.2
        click_probs = _sigmoid(logits)
        clicked = (rng.random(current_chunk_size) < click_probs).astype(np.int32)

        chunk_df = pl.DataFrame(
            {
                "user_id": user_ids.astype(np.int64),
                "advertiser_id": advertiser_ids.astype(np.int64),
                "timestamp": timestamps.astype(np.int64),
                "position": positions.astype(np.int32),
                "clicked": clicked,
                "hour_of_day": hours.astype(np.int32),
                "day_of_week": day_of_week.astype(np.int32),
                "device_type": device_types.astype(np.int32),
            }
        )
        all_chunks.append(chunk_df)

    interactions_df = pl.concat(all_chunks)

    # Sort by timestamp for temporal ordering
    interactions_df = interactions_df.sort("timestamp")

    return interactions_df


def enforce_cold_start(
    interactions_df: pl.DataFrame,
    advertisers_df: pl.DataFrame,
    max_interactions: int = 4,
) -> pl.DataFrame:
    """Ensure cold-start advertisers (account_age_days < 7) have < 5 interactions."""
    cold_start_ids = (
        advertisers_df.filter(pl.col("account_age_days") < 7)
        .select("advertiser_id")
        .to_series()
        .to_numpy()
    )
    cold_start_set = set(cold_start_ids.tolist())

    if not cold_start_set:
        return interactions_df

    # Split into cold-start and non-cold-start interactions
    is_cold = interactions_df["advertiser_id"].is_in(list(cold_start_set))
    cold_interactions = interactions_df.filter(is_cold)
    non_cold_interactions = interactions_df.filter(~is_cold)

    # For each cold-start advertiser, keep at most max_interactions
    cold_limited = (
        cold_interactions.with_row_index("_row_idx")
        .with_columns(
            pl.col("_row_idx")
            .cum_count()
            .over("advertiser_id")
            .alias("_adv_count")
        )
        .filter(pl.col("_adv_count") <= max_interactions)
        .drop("_row_idx", "_adv_count")
    )

    result = pl.concat([non_cold_interactions, cold_limited]).sort("timestamp")
    return result


def validate_data_properties(
    users_df: pl.DataFrame,
    advertisers_df: pl.DataFrame,
    interactions_df: pl.DataFrame,
) -> dict:
    """Validate that generated data exhibits required properties."""
    stats = {}

    # Overall CTR
    total_clicks = interactions_df["clicked"].sum()
    total_impressions = len(interactions_df)
    stats["overall_ctr"] = total_clicks / total_impressions

    # CTR by position
    ctr_by_position = (
        interactions_df.group_by("position")
        .agg(
            pl.col("clicked").mean().alias("ctr"),
            pl.col("clicked").count().alias("count"),
        )
        .sort("position")
    )
    stats["ctr_by_position"] = ctr_by_position

    # Advertiser exposure distribution
    exposure_counts = (
        interactions_df.group_by("advertiser_id")
        .agg(pl.col("user_id").count().alias("impressions"))
        .sort("impressions", descending=True)
    )
    total_exp = exposure_counts["impressions"].sum()
    n_advertisers = len(advertisers_df)
    top_5_pct = max(1, int(n_advertisers * 0.05))
    top_5_exposure = exposure_counts["impressions"][:top_5_pct].sum()
    stats["top_5pct_exposure_share"] = top_5_exposure / total_exp

    # Cold-start advertiser interaction counts
    cold_start_ids = (
        advertisers_df.filter(pl.col("account_age_days") < 7)
        .select("advertiser_id")
        .to_series()
        .to_list()
    )
    if cold_start_ids:
        cold_interactions = interactions_df.filter(
            pl.col("advertiser_id").is_in(cold_start_ids)
        )
        cold_counts = (
            cold_interactions.group_by("advertiser_id")
            .agg(pl.col("user_id").count().alias("n_interactions"))
        )
        stats["cold_start_max_interactions"] = cold_counts["n_interactions"].max()
        stats["cold_start_count"] = len(cold_start_ids)

    # Temporal span
    ts_min = interactions_df["timestamp"].min()
    ts_max = interactions_df["timestamp"].max()
    stats["temporal_span_days"] = (ts_max - ts_min) / 86400

    stats["n_users"] = len(users_df)
    stats["n_advertisers"] = n_advertisers
    stats["n_interactions"] = total_impressions

    return stats


def generate_dataset(
    config: DataConfig,
    seed: int = 42,
    output_dir: str = "data/raw",
) -> dict[str, pl.DataFrame]:
    """Generate the complete synthetic dataset and save to parquet.

    Returns dict with 'users', 'advertisers', 'interactions' DataFrames.
    """
    rng = np.random.default_rng(seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Generating {config.n_users:,} users...")
    users_df, user_interest_vectors = generate_users(
        n_users=config.n_users,
        rng=rng,
    )

    print(f"Generating {config.n_advertisers:,} advertisers...")
    advertisers_df = generate_advertisers(
        n_advertisers=config.n_advertisers,
        n_ad_categories=config.n_ad_categories,
        bid_range=config.bid_range,
        budget_range=config.budget_range,
        cold_start_frac=config.cold_start_advertiser_frac,
        rng=rng,
    )

    # Over-generate by 15% to ensure 2M+ after cold-start trimming
    n_generate = int(config.n_interactions * 1.15)
    print(f"Generating {n_generate:,} interactions (with 15% buffer for cold-start trimming)...")
    interactions_df = generate_interactions(
        users_df=users_df,
        user_interest_vectors=user_interest_vectors,
        advertisers_df=advertisers_df,
        n_interactions=n_generate,
        n_ad_categories=config.n_ad_categories,
        power_law_alpha=config.power_law_alpha,
        rng=rng,
    )

    print("Enforcing cold-start constraints...")
    interactions_df = enforce_cold_start(interactions_df, advertisers_df)

    # Trim back to target if over-generated too much
    if len(interactions_df) > config.n_interactions:
        interactions_df = interactions_df.head(config.n_interactions)

    # Save to parquet
    users_df.write_parquet(output_path / "users.parquet")
    advertisers_df.write_parquet(output_path / "advertisers.parquet")
    interactions_df.write_parquet(output_path / "interactions.parquet")

    print(f"Saved to {output_path}/")

    # Validate and print stats
    stats = validate_data_properties(users_df, advertisers_df, interactions_df)
    print(f"\n--- Dataset Statistics ---")
    print(f"Users:        {stats['n_users']:,}")
    print(f"Advertisers:  {stats['n_advertisers']:,}")
    print(f"Interactions: {stats['n_interactions']:,}")
    print(f"Overall CTR:  {stats['overall_ctr']:.4f}")
    print(f"Top 5% advertiser exposure share: {stats['top_5pct_exposure_share']:.4f}")
    print(f"Temporal span: {stats['temporal_span_days']:.1f} days")
    if "cold_start_count" in stats:
        print(f"Cold-start advertisers: {stats['cold_start_count']}")
        print(f"Cold-start max interactions: {stats['cold_start_max_interactions']}")
    print(f"\nCTR by position:")
    print(stats["ctr_by_position"])

    return {
        "users": users_df,
        "advertisers": advertisers_df,
        "interactions": interactions_df,
    }
