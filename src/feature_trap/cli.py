"""CLI entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from .experiment import REPO_ROOT, morocco_collinearity, us_monthly_ablation
from .plotting import plot_us_ablation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Forecast Feature Trap ablations (US GP + Morocco collinearity)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs",
        help="Directory for metrics CSV and plots",
    )
    parser.add_argument(
        "--n-restarts",
        type=int,
        default=3,
        help="GP optimizer restarts for the US monthly run (Morocco uses 1)",
    )
    parser.add_argument(
        "--skip-morocco",
        action="store_true",
        help="Skip the Morocco daily ablation",
    )
    args = parser.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    print("Running U.S. monthly GP ablation...")
    us = us_monthly_ablation(n_restarts=args.n_restarts)
    us_path = out / "us_gp_ablation.csv"
    us.to_csv(us_path, index=False)
    print(us.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Wrote {us_path}")

    plot_path = out / "us_gp_ablation.png"
    plot_us_ablation(us, plot_path)
    print(f"Wrote {plot_path}")

    if not args.skip_morocco:
        print("\nRunning Morocco daily collinearity ablation...")
        ma = morocco_collinearity(n_restarts=1)
        ma_path = out / "morocco_ablation.csv"
        ma.to_csv(ma_path, index=False)
        print(ma.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"Wrote {ma_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
