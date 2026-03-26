"""Entry point: launch the FastAPI recommendation server.

Usage:
    python scripts/serve.py --config configs/phase1.yaml
    python scripts/serve.py --config configs/phase1.yaml --checkpoint checkpoints/als_phase1.pt
    python scripts/serve.py --config configs/phase1.yaml --train-on-start

If --train-on-start is given, trains a fresh ALS model from data before serving.
If --checkpoint is given, loads from the checkpoint file.
Otherwise, attempts to load from the config's model_path.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    parser = argparse.ArgumentParser(description="Launch recommendation server")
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
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (overrides config)",
    )
    parser.add_argument(
        "--train-on-start",
        action="store_true",
        help="Train a fresh model from data before serving",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed",
        help="Directory with processed parquets (for --train-on-start)",
    )
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    from src.data.schema import Phase1Config, load_config

    config = load_config(args.base_config, args.config)
    host = args.host or config.serving.host
    port = args.port or config.serving.port

    # Import the app and its shared state
    from src.serving.app import app, cache, engine

    # Configure Redis
    cache.host = config.serving.redis_host
    cache.port = config.serving.redis_port
    cache.ttl = config.serving.redis_ttl

    # Load model
    checkpoint_path = args.checkpoint or config.serving.model_path

    if args.train_on_start:
        print("Training fresh model before serving...")
        import polars as pl

        from src.models.als import ALSRecommender

        data_dir = Path(args.data_dir)
        train_data = pl.read_parquet(data_dir / "train.parquet")

        if isinstance(config, Phase1Config):
            als = ALSRecommender(
                n_factors=config.model.n_factors,
                regularization=config.model.regularization,
                n_iterations=config.model.n_iterations,
                seed=config.seed,
            )
        else:
            als = ALSRecommender(n_factors=128, seed=config.seed)

        als.fit(train_data)
        engine.load_model(als)
        print(f"Model trained: {engine.n_users} users, {engine.n_advertisers} advertisers")

    elif Path(checkpoint_path).exists():
        print(f"Loading model from {checkpoint_path}...")
        engine.load_checkpoint(checkpoint_path)
        print(f"Model loaded: {engine.n_users} users, {engine.n_advertisers} advertisers")

    else:
        print(f"WARNING: No model checkpoint found at {checkpoint_path}")
        print("Server will start but /recommend will return 503 until a model is loaded.")

    print(f"\nStarting server on {host}:{port}")
    print(f"Redis: {cache.host}:{cache.port}")

    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
