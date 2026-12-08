"""
Unit and analytical verification tests for the Warehouse DES.

Structured in three verification tiers:
1. Configuration guardrails and strict JSON schema loading.
2. Universal conservation laws (accounting identities, flow conservation, work conservation).
3. Exact closed-form steady-state limits derived from detailed balance
   (Single-Category Limit and Zero-Capacity Limit).
"""

import json
import numpy as np
from pathlib import Path
import pytest

from warehouse.models import WarehouseConfig
from warehouse.simulator import run_replications, run_simulation


# ---------------------------------------------------------------------------
# Analytical reference helpers
# ---------------------------------------------------------------------------

def _single_category_exact(lam: float, mean_service: float, n_servers: int, q_cap: int,) -> dict[str, float]:
    """
    Exact steady-state KPIs for a single category (lambda_f = 0) via detailed balance.

    Balancing probability fluxes between adjacent occupancy states j - 1 and j
    (lam * pi_{j-1} = min(j, n) * mu * pi_j) yields unnormalized state weights
    for j in {0, ..., n_servers + q_cap}, valid for any rho > 0 (even rho >= 1).
    """
    a = lam * mean_service
    rho = a / n_servers
    k_total = n_servers + q_cap

    weights = [0.0] * (k_total + 1)
    weights[0] = 1.0
    for j in range(1, n_servers + 1):
        weights[j] = weights[j - 1] * (a / j)
    for j in range(n_servers + 1, k_total + 1):
        weights[j] = weights[j - 1] * rho

    norm = sum(weights)
    pi = [w / norm for w in weights]

    blocking = pi[k_total]
    lam_eff = lam * (1.0 - blocking)
    avg_queue = sum((j - n_servers) * pi[j] for j in range(n_servers + 1, k_total + 1))
    mean_wait = avg_queue / lam_eff if lam_eff > 0.0 else 0.0
    utilization = (lam_eff * mean_service) / n_servers

    return {
        "blocking": blocking,
        "avg_queue": avg_queue,
        "mean_wait": mean_wait,
        "utilization": utilization,
    }


def _zero_capacity_blocking(n_servers: int, offered_load: float) -> float:
    """
    Exact steady-state rejection probability when both queues have zero waiting space.

    Evaluates pi_n = (a^n / n!) / sum_{j=0}^n (a^j / j!) via its inverse recurrence
    to avoid factorial overflow for large worker counts.
    """
    inv_b = 1.0
    for j in range(1, n_servers + 1):
        inv_b = 1.0 + (j / offered_load) * inv_b
    return 1.0 / inv_b


# ---------------------------------------------------------------------------
# 1. Configuration validation & JSON I/O tests
# ---------------------------------------------------------------------------

def test_config_validation_rejects_invalid_inputs() -> None:
    """Verify physical and parameter guardrails in WarehouseConfig.__post_init__."""
    base = dict(lambda_g=4.0, lambda_f=2.0, p_g=0.5, p_f=0.5, q_g=5, q_f=3, n_workers=3)

    with pytest.raises(ValueError, match="non-negative"):
        WarehouseConfig(**{**base, "lambda_g": -1.0})

    with pytest.raises(ValueError, match="At least one arrival rate"):
        WarehouseConfig(**{**base, "lambda_g": 0.0, "lambda_f": 0.0})

    with pytest.raises(ValueError, match="strictly positive"):
        WarehouseConfig(**{**base, "p_f": 0.0})

    with pytest.raises(ValueError, match="non-negative integers"):
        WarehouseConfig(**{**base, "q_g": -1})

    with pytest.raises(ValueError, match="n_workers"):
        WarehouseConfig(**{**base, "n_workers": 0})

    with pytest.raises(ValueError, match="horizon > warmup"):
        WarehouseConfig(**{**base, "horizon": 24.0, "warmup": 24.0})

    with pytest.raises(ValueError, match="Invalid tie_breaker"):
        WarehouseConfig(**{**base, "tie_breaker": "random"})  # type: ignore[arg-type]


def test_config_from_json_valid_missing_and_unknown_keys(tmp_path: Path) -> None:
    """Verify JSON loading, missing-key checks, and unknown-key rejection."""
    valid_payload = {
        "lambda_g": 6.0,
        "lambda_f": 3.0,
        "p_g": 0.4,
        "p_f": 0.5,
        "q_g": 8,
        "q_f": 4,
        "n_workers": 4,
        "tie_breaker": "frozen_first",
    }
    valid_file = tmp_path / "valid.json"
    valid_file.write_text(json.dumps(valid_payload), encoding="utf-8")

    cfg = WarehouseConfig.from_json(valid_file)
    assert cfg.n_workers == 4
    assert cfg.tie_breaker == "frozen_first"
    assert np.isclose(cfg.nominal_rho, (6.0 * 0.4 + 3.0 * 0.5) / 4.0)

    # Missing required key
    missing_file = tmp_path / "missing.json"
    missing_file.write_text(json.dumps({"lambda_g": 5.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required keys"):
        WarehouseConfig.from_json(missing_file)

    # Unknown extra key (catches typos in config files early)
    extra_file = tmp_path / "extra.json"
    extra_file.write_text(json.dumps({**valid_payload, "typo_param": 123}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        WarehouseConfig.from_json(extra_file)


# ---------------------------------------------------------------------------
# 2. Structural invariants, reproducibility & Little's Law
# ---------------------------------------------------------------------------

def test_reproducibility_bounds_and_trace_consistency() -> None:
    """Verify deterministic seeding, strict queue bounds, and exact horizon flushing."""
    cfg = WarehouseConfig(
        lambda_g=6.0, lambda_f=3.0, p_g=0.4, p_f=0.5,
        q_g=5, q_f=3, n_workers=4, horizon=72.0, warmup=12.0,
    )

    res_a = run_simulation(cfg, seed=123, record_trace=True)
    res_b = run_simulation(cfg, seed=123, record_trace=True)
    assert res_a == res_b

    # Accounting identities: every arrival is either accepted or rejected
    for cat in (res_a.groceries, res_a.frozen):
        assert cat.arrivals == cat.accepted + cat.rejected
        assert np.isclose(cat.rejection_rate + cat.fulfillment_rate, 1.0)
        assert 0.0 <= cat.worker_share <= 1.0

    assert 0.0 <= res_a.total_utilization <= 1.0 + 1e-12
    assert res_a.total_rejected == res_a.groceries.rejected + res_a.frozen.rejected

    # Trace bounds and horizon flush
    assert res_a.time_trace[0] == 0.0
    assert res_a.time_trace[-1] == cfg.horizon
    assert all(0 <= q <= cfg.q_g for q in res_a.queue_g_trace)
    assert all(0 <= q <= cfg.q_f for q in res_a.queue_f_trace)


def test_conservation_laws_general_two_class() -> None:
    """Verify queue flow conservation and worker utilization identity on an asymmetric LQF system."""
    cfg = WarehouseConfig(
        lambda_g=6.0, lambda_f=3.0, p_g=0.4, p_f=0.55,
        q_g=8, q_f=4, n_workers=4, horizon=3000.0, warmup=200.0,
    )
    res = run_simulation(cfg, seed=7)
    obs = cfg.horizon - cfg.warmup

    lam_eff_g = res.groceries.accepted / obs
    lam_eff_f = res.frozen.accepted / obs

    # Queue flow conservation: L_q,k == lambda_eff,k * W_q,k
    assert res.groceries.avg_queue_length == pytest.approx(
        lam_eff_g * res.groceries.mean_wait, rel=0.03
    )
    assert res.frozen.avg_queue_length == pytest.approx(
        lam_eff_f * res.frozen.mean_wait, rel=0.03
    )

    # Exact work-conservation utilization identity
    expected_util = (lam_eff_g * cfg.p_g + lam_eff_f * cfg.p_f) / cfg.n_workers
    assert res.total_utilization == pytest.approx(expected_util, rel=0.025)


# ---------------------------------------------------------------------------
# 3. Closed-form steady-state benchmarks
# ---------------------------------------------------------------------------

def test_matches_single_category_limit() -> None:
    """
    When lambda_f = 0, steady-state metrics must match the exact detailed-balance
    solution for a single category with finite buffer Q_g (tested at rho = 1.0).
    """
    cfg = WarehouseConfig(
        lambda_g=4.0, lambda_f=0.0, p_g=0.5, p_f=0.5,
        q_g=3, q_f=0, n_workers=2, horizon=4000.0, warmup=200.0,
    )
    exact = _single_category_exact(lam=4.0, mean_service=0.5, n_servers=2, q_cap=3)
    res = run_simulation(cfg, seed=99)

    assert res.frozen.arrivals == 0
    assert res.groceries.rejection_rate == pytest.approx(exact["blocking"], abs=0.015)
    assert res.groceries.avg_queue_length == pytest.approx(exact["avg_queue"], rel=0.05)
    assert res.groceries.mean_wait == pytest.approx(exact["mean_wait"], rel=0.05)
    assert res.total_utilization == pytest.approx(exact["utilization"], abs=0.015)


def test_matches_zero_capacity_limit() -> None:
    """
    With q_g = q_f = 0, shipments never wait and both categories experience the
    exact busy-worker probability pi_n for total load a = lambda_g * p_g + lambda_f * p_f,
    even when p_g != p_f.
    """
    cfg = WarehouseConfig(
        lambda_g=3.0, lambda_f=2.0, p_g=0.4, p_f=0.9,
        q_g=0, q_f=0, n_workers=3, horizon=4000.0, warmup=200.0,
    )
    expected_blocking = _zero_capacity_blocking(
        n_servers=3, offered_load=cfg.offered_load_g + cfg.offered_load_f
    )
    res = run_simulation(cfg, seed=21)

    assert res.groceries.mean_wait == 0.0
    assert res.frozen.mean_wait == 0.0
    assert res.groceries.avg_queue_length == 0.0
    assert res.frozen.avg_queue_length == 0.0
    assert res.groceries.rejection_rate == pytest.approx(expected_blocking, abs=0.02)
    assert res.frozen.rejection_rate == pytest.approx(expected_blocking, abs=0.02)


def test_batch_replications_and_tie_breaker_effect() -> None:
    """Verify multi-replication CI calculation and directional tie-breaker bias."""
    common = dict(
        lambda_g=4.0, lambda_f=4.0, p_g=0.5, p_f=0.5,
        q_g=2, q_f=2, n_workers=3, horizon=240.0, warmup=24.0,
    )
    batch_frozen = run_replications(
        WarehouseConfig(**common, tie_breaker="frozen_first"),
        n_replications=15,
        base_seed=10,
    )
    batch_groceries = run_replications(
        WarehouseConfig(**common, tie_breaker="groceries_first"),
        n_replications=15,
        base_seed=10,
    )

    assert batch_frozen.n_replications == 15
    assert batch_frozen.summary["total_utilization"].ci95_half_width > 0.0
    # Prioritizing frozen goods on ties must strictly reduce frozen rejections under equal load
    assert (
        batch_frozen.summary["frozen_rejection_rate"].mean
        < batch_groceries.summary["frozen_rejection_rate"].mean
    )