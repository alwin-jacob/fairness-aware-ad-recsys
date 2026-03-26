"""Entry point: run the full evaluation suite across all models."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import polars as pl

from src.data.schema import load_config, Phase1Config
from src.evaluation.runner import run_full_evaluation
from src.models.als import ALSRecommender
from src.models.baselines import PopularityBaseline, RandomBaseline, VanillaMF
from src.training.trainer import _FairALSWrapper


def main():
    parser = argparse.ArgumentParser(description="Run evaluation suite")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to phase config YAML",
    )
    parser.add_argument(
        "--base-config",
        type=str,
        default="configs/base.yaml",
        help="Path to base config YAML",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed",
        help="Directory with processed parquets",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Evaluate all models including baselines",
    )
    parser.add_argument(
        "--n-eval-users",
        type=int,
        default=1000,
        help="Number of users for evaluation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    # ALS hyperparams (allow overriding for quick tests)
    parser.add_argument("--als-factors", type=int, default=None)
    parser.add_argument("--als-iterations", type=int, default=None)
    parser.add_argument("--mf-epochs", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.base_config, args.config)
    data_dir = Path(args.data_dir)

    print("Loading data...")
    train_data = pl.read_parquet(data_dir / "train.parquet")
    test_data = pl.read_parquet(data_dir / "test.parquet")
    print(f"  Train: {train_data.shape}, Test: {test_data.shape}")

    # Cold-start mask
    cold_start_mask = None
    adv_path = data_dir / "advertiser_features.parquet"
    if adv_path.exists():
        adv_df = pl.read_parquet(adv_path)
        if "account_age_days" in adv_df.columns:
            cold_start_mask = adv_df["account_age_days"].to_numpy() < 7

    n_advertisers = int(train_data["advertiser_id"].max()) + 1

    # --- Train all models ---
    models: dict = {}

    print("\nTraining models...")

    # Random
    print("  [1/4] Random baseline...")
    rand = RandomBaseline(seed=args.seed)
    rand.fit(train_data)
    models["Random"] = rand

    # Popularity
    print("  [2/4] Popularity baseline...")
    pop = PopularityBaseline()
    pop.fit(train_data)
    models["Popularity"] = pop

    # VanillaMF
    mf_epochs = args.mf_epochs or 10
    print(f"  [3/4] VanillaMF (BPR, {mf_epochs} epochs)...")
    mf = VanillaMF(n_factors=64, n_epochs=mf_epochs, seed=args.seed)
    mf.fit(train_data)
    models["VanillaMF"] = mf

    # ALS + cvxpy
    if isinstance(config, Phase1Config):
        als_factors = args.als_factors or config.model.n_factors
        als_iters = args.als_iterations or config.model.n_iterations
        print(f"  [4/4] ALS (factors={als_factors}, iters={als_iters}) + cvxpy fairness...")
        als = ALSRecommender(
            n_factors=als_factors,
            regularization=config.model.regularization,
            n_iterations=als_iters,
            seed=args.seed,
        )
        als.fit(train_data)
        fair_als = _FairALSWrapper(
            als_model=als,
            lambda_fairness=config.fairness.lambda_fairness,
            k=config.evaluation.primary_k,
            seed=args.seed,
        )
        models["ALS+cvxpy"] = fair_als

    # --- Run evaluation ---
    print("\nRunning evaluation suite...")
    results_df = run_full_evaluation(
        models=models,
        test_data=test_data,
        train_data=train_data,
        k_values=config.evaluation.k_values,
        primary_k=config.evaluation.primary_k,
        n_eval_users=args.n_eval_users,
        n_advertisers=n_advertisers,
        cold_start_mask=cold_start_mask,
        control_name="Popularity",
        treatment_name="ALS+cvxpy",
        seed=args.seed,
    )

    # Save results
    output_path = Path("results")
    output_path.mkdir(exist_ok=True)
    results_df.to_csv(output_path / "evaluation_results.csv", index=False)
    print(f"\nResults saved to {output_path / 'evaluation_results.csv'}")


if __name__ == "__main__":
    main()
