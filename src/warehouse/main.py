"""
CLI entrypoint for the Warehouse Discrete-Event Simulation.

Supports two execution modes:
1. Ad-hoc terminal sweeps via CLI parameter flags (--lambda-g, --q-g, --workers, ...).
2. Reproducible pipeline execution via an external JSON configuration (--input)
   with structured JSON KPI export (--output).

Usage
-----
Default 1-week simulation (20 replications):
    python -m warehouse.main

Pipeline mode with JSON input and export:
    python -m warehouse.main --input examples/warehouse_config.json --output results/warehouse_run.json
"""

import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path

from warehouse.models import BatchResult, WarehouseConfig
from warehouse.simulator import run_replications


def format_batch_summary(result: BatchResult) -> str:
    """
    Format aggregated simulation KPIs and 95% CIs into a readable console report.

    Implemented as a pure function returning a string (rather than printing directly)
    so report formatting remains decoupled from I/O and easy to test.
    """
    cfg = result.config
    s = result.summary
    obs_hours = cfg.horizon - cfg.warmup

    def fmt(key: str, scale: float = 1.0, suffix: str = "") -> str:
        """Render a `MetricSummary` entry consistently as 'mean +/- ci95'."""
        m = s[key]
        return f"{m.mean * scale:6.2f} +/- {m.ci95_half_width * scale:5.2f}{suffix}"

    lines = [
        "=" * 78,
        "WAREHOUSE QUEUE SIMULATION - PERFORMANCE SUMMARY",
        "=" * 78,
        f"Horizon / Warmup:        {cfg.horizon:.1f} h / {cfg.warmup:.1f} h (Observed: {obs_hours:.1f} h)",
        f"Replications (MC):       {result.n_replications}",
        f"Workforce / Tie-Breaker: {cfg.n_workers} workers (LQF, tie={cfg.tie_breaker})",
        f"Groceries Params:        lambda_g={cfg.lambda_g:.2f}/h, p_g={cfg.p_g:.2f}h, "
        f"Q_g={cfg.q_g} (a_g={cfg.offered_load_g:.2f})",
        f"Frozen Params:           lambda_f={cfg.lambda_f:.2f}/h, p_f={cfg.p_f:.2f}h, "
        f"Q_f={cfg.q_f} (a_f={cfg.offered_load_f:.2f})",
        f"Nominal Traffic (rho):   {cfg.nominal_rho:.3f}",
        "-" * 78,
        "OVERALL SYSTEM KPIs (Mean +/- 95% CI):",
        f"  Worker Utilization:    {fmt('total_utilization', 100.0, '%')}",
        f"  Order Fulfillment:     {fmt('total_fulfillment_rate', 100.0, '%')}",
        f"  Total Rejected Items:  {fmt('total_rejected')}",
        "-" * 78,
        "CATEGORY BREAKDOWN (Mean +/- 95% CI):",
        f"  {'Metric':<24} | {'Groceries':>22} | {'Frozen Goods':>22}",
        "  " + "-" * 74,
        f"  {'Rejection / Stockout':<24} | {fmt('groceries_rejection_rate', 100.0, '%'):>22} | "
        f"{fmt('frozen_rejection_rate', 100.0, '%'):>22}",
        f"  {'Avg Wait Time (h)':<24} | {fmt('groceries_mean_wait'):>22} | "
        f"{fmt('frozen_mean_wait'):>22}",
        f"  {'Avg Queue Length':<24} | {fmt('groceries_avg_queue'):>22} | "
        f"{fmt('frozen_avg_queue'):>22}",
        "=" * 78,
    ]
    return "\n".join(lines)


def save_result_to_json(result: BatchResult, output_path: str | Path) -> None:
    """
    Serialize configuration and aggregated Monte Carlo metrics to JSON.

    Creates parent directories automatically if they do not exist yet and converts
    slotted dataclasses via `asdict()` into standard JSON-serializable dicts.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "config": asdict(result.config),
        "n_replications": result.n_replications,
        "summary": {k: asdict(v) for k, v in result.summary.items()},
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the headless warehouse simulation runner."""
    parser = argparse.ArgumentParser(
        description="Simulate two-category warehouse operations with bounded queues and LQF workers."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to JSON config file (overrides CLI system parameter flags)",
    )
    parser.add_argument("--lambda-g", type=float, default=6.0, help="Grocery arrival rate /h (default: 6.0)")
    parser.add_argument("--lambda-f", type=float, default=3.0, help="Frozen arrival rate /h (default: 3.0)")
    parser.add_argument("--p-g", type=float, default=0.40, help="Mean grocery processing time in h (default: 0.40)")
    parser.add_argument("--p-f", type=float, default=0.50, help="Mean frozen processing time in h (default: 0.50)")
    parser.add_argument("--q-g", type=int, default=8, help="Max grocery queue capacity (default: 8)")
    parser.add_argument("--q-f", type=int, default=4, help="Max frozen queue capacity (default: 4)")
    parser.add_argument("--workers", type=int, default=4, help="Number of shared workers (default: 4)")
    parser.add_argument("--horizon", type=float, default=168.0, help="Simulation horizon in h (default: 168.0)")
    parser.add_argument("--warmup", type=float, default=24.0, help="Warm-up duration in h (default: 24.0)")
    parser.add_argument(
        "--tie-breaker",
        type=str,
        choices=["longest_wait", "frozen_first", "groceries_first"],
        default="longest_wait",
        help="Tie-breaking rule when L_g == L_f > 0 (default: longest_wait)",
    )
    parser.add_argument("--replications", type=int, default=20, help="Monte Carlo replications (default: 20)")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42)")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON export path")
    return parser.parse_args()


def main() -> None:
    """Execute warehouse simulation loading, Monte Carlo runs, and reporting."""
    # `logging` writes to stderr by default, keeping stdout clean for the KPI report table
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger(__name__)
    args = parse_args()

    # Load parameters either from a validated JSON file or directly from CLI flags
    if args.input is not None:
        logger.info("Loading warehouse config from JSON: %s", args.input)
        config = WarehouseConfig.from_json(args.input)
    else:
        config = WarehouseConfig(
            lambda_g=args.lambda_g,
            lambda_f=args.lambda_f,
            p_g=args.p_g,
            p_f=args.p_f,
            q_g=args.q_g,
            q_f=args.q_f,
            n_workers=args.workers,
            horizon=args.horizon,
            warmup=args.warmup,
            tie_breaker=args.tie_breaker,
        )

    logger.info(
        "Running %d replications (horizon=%.1fh, rho=%.3f, Q_g=%d, Q_f=%d, n=%d)",
        args.replications,
        config.horizon,
        config.nominal_rho,
        config.q_g,
        config.q_f,
        config.n_workers,
    )

    result = run_replications(
        config,
        n_replications=args.replications,
        base_seed=args.seed,
    )

    print("\n" + format_batch_summary(result))

    if args.output is not None:
        save_result_to_json(result, args.output)
        logger.info("Exported results to %s", args.output)


if __name__ == "__main__":
    main()