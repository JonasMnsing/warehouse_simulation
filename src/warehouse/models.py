"""
Data structures and configuration models for the Warehouse DES.

Separates immutable simulation inputs (`WarehouseConfig`) from a three-level output
hierarchy (`CategoryMetrics` -> `SimulationResult` -> `BatchResult`).
"""

from dataclasses import dataclass, field, fields
import json
from pathlib import Path
from typing import Literal, Self

TieBreaker = Literal["longest_wait", "frozen_first", "groceries_first"]

@dataclass(frozen=True, slots=True)
class WarehouseConfig:
    """
    Immutable parameter specification for the two-category warehouse simulation.

    Using frozen=True guarantees that configurations cannot be mutated mid-run
    and can be safely cloned during sensitivity sweeps via dataclasses.replace().

    Parameters
    ----------
    lambda_g : float
        Poisson arrival rate for groceries (shipments / hour), >= 0.
    lambda_f : float
        Poisson arrival rate for frozen goods (shipments / hour), >= 0.
    p_g : float
        Mean exponential processing time for groceries (hours / shipment), > 0.
    p_f : float
        Mean exponential processing time for frozen goods (hours / shipment), > 0.
    q_g : int
        Maximum waiting queue capacity for groceries (excluding active workers), >= 0.
    q_f : int
        Maximum waiting queue capacity for frozen goods (excluding active workers), >= 0.
    n_workers : int
        Number of shared workers processing both queues via Longest Queue First, >= 1.
    horizon : float, optional
        Total simulation duration in hours, by default 168.0 (1 week).
    warmup : float, optional
        Initial warm-up duration in hours excluded from KPIs, by default 24.0 (1 day).
    tie_breaker : {"longest_wait", "frozen_first", "groceries_first"}, optional
        Rule used when both queues have equal non-zero length, by default "longest_wait".
    """

    lambda_g: float
    lambda_f: float
    p_g: float
    p_f: float
    q_g: int
    q_f: int
    n_workers: int
    horizon: float = 168.0
    warmup: float = 24.0
    tie_breaker: TieBreaker = "longest_wait"

    def __post_init__(self) -> None:
        """Fail fast on physically invalid or nonsensical simulation parameters."""
        if self.lambda_g < 0.0 or self.lambda_f < 0.0:
            raise ValueError("Arrival rates lambda_g and lambda_f must be non-negative.")
        if self.lambda_g + self.lambda_f <= 0.0:
            raise ValueError("At least one arrival rate (lambda_g or lambda_f) must be > 0.")
        if self.p_g <= 0.0 or self.p_f <= 0.0:
            raise ValueError("Mean processing times p_g and p_f must be strictly positive.")
        if self.q_g < 0 or self.q_f < 0:
            raise ValueError("Queue capacities q_g and q_f must be non-negative integers.")
        if self.n_workers < 1:
            raise ValueError(f"n_workers must be >= 1, got {self.n_workers}.")
        if self.warmup < 0.0 or self.horizon <= self.warmup:
            raise ValueError("Require horizon > warmup >= 0.")
        if self.tie_breaker not in ("longest_wait", "frozen_first", "groceries_first"):
            raise ValueError(
                f"Invalid tie_breaker '{self.tie_breaker}'. "
                "Expected 'longest_wait', 'frozen_first', or 'groceries_first'."
            )

    @property
    def offered_load_g(self) -> float:
        """Dimensionless offered load a_g = lambda_g * p_g (average workers needed for groceries)."""
        return self.lambda_g * self.p_g

    @property
    def offered_load_f(self) -> float:
        """Dimensionless offered load a_f = lambda_f * p_f (average workers needed for frozen)."""
        return self.lambda_f * self.p_f

    @property
    def nominal_rho(self) -> float:
        """Nominal traffic intensity rho = (a_g + a_f) / n_workers (values >= 1 imply overload)."""
        return (self.offered_load_g + self.offered_load_f) / self.n_workers

    @classmethod
    def from_json(cls, file_path: str | Path) -> Self:
        """Load and validate a configuration from a JSON file for pipeline execution."""
        path = Path(file_path)
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        required = {"lambda_g", "lambda_f", "p_g", "p_f", "q_g", "q_f", "n_workers"}
        if missing := required - payload.keys():
            raise ValueError(f"Config JSON {path} is missing required keys: {sorted(missing)}")

        # Reject unknown keys so typos in JSON configs (e.g., "q_groceries") never fail silently
        valid_keys = {f.name for f in fields(cls)}
        if unknown := payload.keys() - valid_keys:
            raise ValueError(f"Config JSON {path} contains unknown keys: {sorted(unknown)}")

        return cls(**payload)


@dataclass(frozen=True, slots=True)
class CategoryMetrics:
    """
    Post-warmup KPIs for a single product category (groceries or frozen goods).

    Avoids duplicating metric fields across categories on `SimulationResult`.
    """

    arrivals: int
    accepted: int
    rejected: int
    completed: int
    rejection_rate: float      # Share of arriving shipments blocked due to full queue
    fulfillment_rate: float    # Complement of rejection_rate (1 - rejection_rate)
    mean_wait: float           # Mean queue waiting time across accepted shipments (hours)
    p95_wait: float            # 95th percentile queue waiting time (hours)
    avg_queue_length: float    # Exact continuous-time average number of waiting items
    worker_share: float        # Fraction of total workforce capacity spent on this category


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """
    Outputs from a single seeded replication of the DES engine.

    Time-series traces are disabled by default (empty lists) so Monte Carlo
    sweeps incur zero trajectory memory overhead unless explicitly requested.
    """

    seed: int
    groceries: CategoryMetrics
    frozen: CategoryMetrics
    total_utilization: float
    total_fulfillment_rate: float
    total_rejected: int
    time_trace: list[float] = field(default_factory=list)
    queue_g_trace: list[int] = field(default_factory=list)
    queue_f_trace: list[int] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class MetricSummary:
    """Sample mean, standard deviation, and 95% Student-t CI half-width across replications."""

    mean: float
    std: float
    ci95_half_width: float


@dataclass(frozen=True, slots=True)
class BatchResult:
    """
    Aggregated Monte Carlo results across multiple independent RNG seeds.

    Quantifies stochastic uncertainty via confidence intervals rather than relying
    on a single noisy simulation trajectory.
    """

    config: WarehouseConfig
    replications: list[SimulationResult]
    summary: dict[str, MetricSummary]

    @property
    def n_replications(self) -> int:
        """Number of independent simulation runs in this batch."""
        return len(self.replications)