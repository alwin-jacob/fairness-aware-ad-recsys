"""Entry point: launch the Plotly Dash monitoring dashboard."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    parser = argparse.ArgumentParser(description="Launch monitoring dashboard")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phase1.yaml",
        help="Path to phase config YAML",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed",
        help="Directory with processed data",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory with evaluation results",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    from src.dashboard.app import create_dashboard

    print(f"Loading data from {args.data_dir}/ and {args.results_dir}/")
    dash_app = create_dashboard(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
    )

    print(f"Dashboard running at http://{args.host}:{args.port}")
    dash_app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
