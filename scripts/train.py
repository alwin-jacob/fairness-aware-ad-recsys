"""Entry point: train models for Phase 1 or Phase 2."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import polars as pl

from src.data.schema import Phase1Config, load_config


def main():
    parser = argparse.ArgumentParser(description="Train recommendation models")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to phase config YAML (e.g. configs/phase1.yaml)",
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
        help="Directory with processed train/test parquets",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run Optuna hyperparameter tuning before final training",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Number of Optuna trials (overrides config)",
    )
    parser.add_argument(
        "--n-eval-users",
        type=int,
        default=1000,
        help="Number of users to sample for evaluation",
    )
    args = parser.parse_args()

    config = load_config(args.base_config, args.config)
    data_dir = Path(args.data_dir)

    print(f"Loading data from {data_dir}...")
    train_data = pl.read_parquet(data_dir / "train.parquet")
    test_data = pl.read_parquet(data_dir / "test.parquet")
    print(f"  Train: {train_data.shape}, Test: {test_data.shape}")

    # Load advertiser features for cold-start mask
    adv_features_path = data_dir / "advertiser_features.parquet"
    cold_start_mask = None
    if adv_features_path.exists():
        adv_df = pl.read_parquet(adv_features_path)
        if "account_age_days" in adv_df.columns:
            cold_start_mask = (adv_df["account_age_days"].to_numpy() < 7)
            print(f"  Cold-start advertisers: {cold_start_mask.sum()}")

    if isinstance(config, Phase1Config):
        if args.tune:
            from src.training.optuna_tuning import (
                run_phase1_tuning,
                train_with_best_params,
            )

            study, best_params = run_phase1_tuning(
                config=config,
                train_data=train_data,
                val_data=test_data,
                n_trials=args.n_trials,
                n_eval_users=args.n_eval_users,
                cold_start_mask=cold_start_mask,
            )

            results = train_with_best_params(
                config=config,
                best_params=best_params,
                train_data=train_data,
                test_data=test_data,
                n_eval_users=args.n_eval_users,
                cold_start_mask=cold_start_mask,
            )
        else:
            from src.training.trainer import Trainer

            trainer = Trainer(config=config, seed=config.seed)
            results = trainer.train_phase1(
                train_data=train_data,
                test_data=test_data,
                n_eval_users=args.n_eval_users,
                cold_start_mask=cold_start_mask,
            )

        print("\n" + "=" * 60)
        print("Phase 1 Training Complete")
        print("=" * 60)
        print(f"  Before fairness: nDCG@10={results['before_fairness']['ndcg']:.4f}, "
              f"Gini={results['before_fairness']['gini']:.4f}")
        print(f"  After fairness:  nDCG@10={results['after_fairness']['ndcg']:.4f}, "
              f"Gini={results['after_fairness']['gini']:.4f}")
        print(f"  Gini improvement: {results['gini_improvement_pct']:.1f}%")
    else:
        print("Phase 2 training not yet implemented.")
        sys.exit(1)


if __name__ == "__main__":
    main()
