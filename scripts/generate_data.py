"""Entry point: generate synthetic ad marketplace dataset."""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.schema import load_config, DataConfig
from src.data.generator import generate_dataset


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic dataset")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--phase-config",
        type=str,
        default=None,
        help="Path to phase-specific config YAML (optional)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/raw",
        help="Output directory for generated data",
    )
    args = parser.parse_args()

    config = load_config(args.config, args.phase_config)

    generate_dataset(
        config=config.data,
        seed=config.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
