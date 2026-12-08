"""
Discrete-Event Simulation (DES) engine for warehouse operations.

Models two bounded First In, First Out (FIFO) receiving queues (groceries and frozen goods) served by
a shared pool of workers following a greedy Longest Queue First (LQF) policy.
Uses a next-event binary min-heap (`heapq`) and `collections.deque` buffers.
"""

from collections import deque
import heapq
import math
import numpy as np

from warehouse.models import BatchResult, CategoryMetrics, MetricSummary, SimulationResult, TieBreaker, WarehouseConfig

# Event type identifiers
_ARRIVAL_G = 0
_ARRIVAL_F = 1
_COMPLETE_G = 2
_COMPLETE_F = 3

def _select_next_category(queue_g: deque[tuple[float, bool]], queue_f: deque[tuple[float, bool]],
                          tie_breaker: TieBreaker) -> str | None:
    """
    Apply the greedy Longest Queue First (LQF) scheduling rule.

    Workers always pull the head-of-line shipment from whichever queue currently
    holds more waiting items. Returns "g", "f", or None if idle.
    """
    len_g = len(queue_g)
    len_f = len(queue_f)
    if len_g == 0 and len_f == 0:
        return None
    if len_g > len_f:
        return "g"
    if len_f > len_g:
        return "f"

    # Tie: both queues have equal non-zero length
    if tie_breaker == "frozen_first":
        return "f"
    if tie_breaker == "groceries_first":
        return "g"
    # Default ("longest_wait"): compare arrival timestamps at the head of each deque in O(1)
    if queue_g[0][0] <= queue_f[0][0]:
        return "g"
    else:
        return "f"

def _build_category_metrics(arrivals: int, accepted: int, rejected: int, completed: int, waits: list[float],
                            area_queue: float, area_busy: float, obs_window: float, n_workers: int) -> CategoryMetrics:
    """Convert raw post-warmup counters and time integrals into a `CategoryMetrics` record."""
    if arrivals > 0:
        rejection_rate = rejected / arrivals
        fulfillment_rate = accepted / arrivals
    else:
        rejection_rate = 0.0
        fulfillment_rate = 1.0

    if waits:
        waits_arr = np.asarray(waits, dtype=float)
        mean_wait = float(np.mean(waits_arr))
        p95_wait = float(np.percentile(waits_arr, 95))
    else:
        mean_wait = 0.0
        p95_wait = 0.0

    return CategoryMetrics(
        arrivals=arrivals,
        accepted=accepted,
        rejected=rejected,
        completed=completed,
        rejection_rate=rejection_rate,
        fulfillment_rate=fulfillment_rate,
        mean_wait=mean_wait,
        p95_wait=p95_wait,
        avg_queue_length=area_queue / obs_window,
        worker_share=area_busy / (n_workers * obs_window),
    )

def run_simulation(config: WarehouseConfig, seed: int = 42, record_trace: bool = False) -> SimulationResult:
    """
    Run one replication of the warehouse discrete-event simulation.

    Parameters
    ----------
    config : WarehouseConfig
        System rates, queue capacities, workforce size, and time horizon.
    seed : int, optional
        Random seed for reproducibility, by default 42.
    record_trace : bool, optional
        If True, records (time, len(queue_g), len(queue_f)) at every event
        for step-plot visualization, by default False.

    Returns
    -------
    SimulationResult
        Post-warmup operational KPIs and optional queue-length trace.
    """
    rng = np.random.default_rng(seed)

    # -------------------------------------------------------------------------
    # 1. Dynamic System State
    # -------------------------------------------------------------------------
    t = 0.0        # Continuous simulation clock (in hours)
    busy_g = 0     # Workers currently processing groceries (0 <= busy_g + busy_f <= n_workers)
    busy_f = 0     # Workers currently processing frozen goods

    # Bounded FIFO waiting queues implemented as double-ended queues (`deque`) for O(1)
    # append (tail) and O(1) popleft (head), avoiding O(N) memory shifts of list.pop(0).
    # Each waiting shipment is stored as (arrival_time, arrived_in_observation_window)
    queue_g: deque[tuple[float, bool]] = deque()
    queue_f: deque[tuple[float, bool]] = deque()

    # -------------------------------------------------------------------------
    # 2. Future Event List (FEL) & Just-in-Time Scheduling Helper
    # -------------------------------------------------------------------------
    # Binary min-heap storing upcoming events as (event_time, seq, event_type).
    # - `heapq` keeps the chronologically earliest event at index 0 in O(log N).
    # - `seq` is a strictly increasing: if two events receive identical timestamps,
    #   Python resolves ties deterministically in FIFO order without comparing event-type integers.
    fel: list[tuple[float, int, int]] = []
    seq = 0

    def schedule(event_time: float, event_type: int) -> None:
        nonlocal seq
        if event_time <= config.horizon:
            seq += 1
            heapq.heappush(fel, (event_time, seq, event_type))

    # Seed ONLY the very first arrival of each active category (Just-in-Time chaining).
    if config.lambda_g > 0.0:
        schedule(float(rng.exponential(1.0 / config.lambda_g)), _ARRIVAL_G)
    if config.lambda_f > 0.0:
        schedule(float(rng.exponential(1.0 / config.lambda_f)), _ARRIVAL_F)

    # -------------------------------------------------------------------------
    # 3. Post-Warmup KPI Accumulators & Time-Integral Helper
    # -------------------------------------------------------------------------
    # Events occurring before `config.warmup` let the empty warehouse reach steady state
    # without biasing KPIs (cold-start / initialization bias removal).
    arr_g = acc_g = rej_g = comp_g = 0
    arr_f = acc_f = rej_f = comp_f = 0
    waits_g: list[float] = []
    waits_f: list[float] = []

    # Continuous-time area accumulators: integral of L_k(t) dt and B_k(t) dt over [warmup, horizon]
    area_q_g = area_q_f = 0.0
    area_b_g = area_b_f = 0.0

    # Optional trajectory buffers for step plots (disabled during batch sweeps to save memory)
    time_trace: list[float] = [0.0] if record_trace else []
    q_g_trace: list[int] = [0] if record_trace else []
    q_f_trace: list[int] = [0] if record_trace else []

    def advance_integrals(next_t: float) -> None:
        """
        Integrate piecewise-constant queue lengths and busy-worker counts over [t, next_t].
        """
        nonlocal area_q_g, area_q_f, area_b_g, area_b_f
        if next_t > config.warmup:
            dt = next_t - max(t, config.warmup)
            if dt > 0.0:
                area_q_g += len(queue_g) * dt
                area_q_f += len(queue_f) * dt
                area_b_g += busy_g * dt
                area_b_f += busy_f * dt

    # -------------------------------------------------------------------------
    # 4. Main Next-Event Simulation Loop
    # -------------------------------------------------------------------------
    while fel:
        # Pop the earliest upcoming event and jump the simulation clock directly to `next_t`
        next_t, _, event_type = heapq.heappop(fel)

        # Integrate state areas BEFORE changing queues or worker counts as previous
        # state remained constant across the entire interval [t, next_t].
        advance_integrals(next_t)
        t = next_t
        is_obs = t >= config.warmup

        if event_type == _ARRIVAL_G:
            # Chain the next grocery arrival
            schedule(t + float(rng.exponential(1.0 / config.lambda_g)), _ARRIVAL_G)
            if is_obs:
                arr_g += 1

            # Admission & dispatch decision:
            if busy_g + busy_f < config.n_workers:
                # Case A: At least one worker is idle -> start processing immediately (0 wait)
                busy_g += 1
                if is_obs:
                    acc_g += 1
                    waits_g.append(0.0)
                schedule(t + float(rng.exponential(config.p_g)), _COMPLETE_G)
            elif len(queue_g) < config.q_g:
                # Case B: All workers busy, waiting room available -> join tail of FIFO queue
                queue_g.append((t, is_obs))
                if is_obs:
                    acc_g += 1
            else:
                # Case C: Queue at maximum capacity Q_g -> reject incoming shipment (stockout)
                if is_obs:
                    rej_g += 1

        elif event_type == _ARRIVAL_F:
            # Chain the next frozen-goods arrival
            schedule(t + float(rng.exponential(1.0 / config.lambda_f)), _ARRIVAL_F)
            if is_obs:
                arr_f += 1

            if busy_g + busy_f < config.n_workers:
                busy_f += 1
                if is_obs:
                    acc_f += 1
                    waits_f.append(0.0)
                schedule(t + float(rng.exponential(config.p_f)), _COMPLETE_F)
            elif len(queue_f) < config.q_f:
                queue_f.append((t, is_obs))
                if is_obs:
                    acc_f += 1
            else:
                if is_obs:
                    rej_f += 1

        else:
            # Service completion (_COMPLETE_G or _COMPLETE_F): free the finishing worker
            if event_type == _COMPLETE_G:
                busy_g -= 1
                if is_obs:
                    comp_g += 1
            else:
                busy_f -= 1
                if is_obs:
                    comp_f += 1

            # Greedy Longest Queue First (LQF): pull oldest item from the longer queue
            next_cat = _select_next_category(queue_g, queue_f, config.tie_breaker)
            if next_cat == "g":
                arr_time, was_obs = queue_g.popleft()
                if was_obs:
                    waits_g.append(t - arr_time)
                busy_g += 1
                schedule(t + float(rng.exponential(config.p_g)), _COMPLETE_G)
            elif next_cat == "f":
                arr_time, was_obs = queue_f.popleft()
                if was_obs:
                    waits_f.append(t - arr_time)
                busy_f += 1
                schedule(t + float(rng.exponential(config.p_f)), _COMPLETE_F)
            # If `next_cat is None`, both queues are empty and the worker remains idle.

        if record_trace:
            time_trace.append(t)
            q_g_trace.append(len(queue_g))
            q_f_trace.append(len(queue_f))

    # -------------------------------------------------------------------------
    # 5. Horizon Flush (Close Remaining Interval [t_last, horizon])
    # -------------------------------------------------------------------------
    # The final event occurred at some t <= config.horizon; flush the state integrals
    # across the remaining silent gap up to `config.horizon` so denominators match `obs_window`.
    advance_integrals(config.horizon)
    if record_trace and t < config.horizon:
        time_trace.append(config.horizon)
        q_g_trace.append(len(queue_g))
        q_f_trace.append(len(queue_f))

    # -------------------------------------------------------------------------
    # 6. Aggregate Post-Warmup Category & System KPIs
    # -------------------------------------------------------------------------
    obs_window = config.horizon - config.warmup
    groceries = _build_category_metrics(
        arr_g, acc_g, rej_g, comp_g, waits_g, area_q_g, area_b_g, obs_window, config.n_workers
    )
    frozen = _build_category_metrics(
        arr_f, acc_f, rej_f, comp_f, waits_f, area_q_f, area_b_f, obs_window, config.n_workers
    )

    total_arrivals = arr_g + arr_f
    total_accepted = acc_g + acc_f
    total_fulfillment = (total_accepted / total_arrivals) if total_arrivals > 0 else 1.0

    return SimulationResult(seed=seed,
        groceries=groceries,
        frozen=frozen,
        total_utilization=groceries.worker_share + frozen.worker_share,
        total_fulfillment_rate=total_fulfillment,
        total_rejected=rej_g + rej_f,
        time_trace=time_trace,
        queue_g_trace=q_g_trace,
        queue_f_trace=q_f_trace,
    )

def _t_crit_95(df: int) -> float:
    """
    Return two-sided 95% Student-t critical value without requiring SciPy.

    Uses exact values for df <= 10 and a asymptotic expansion above.
    """
    T_CRIT_95 = {
        1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
        6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    }
    if df in T_CRIT_95:
        return T_CRIT_95[df]
    return 1.95996 + 2.37226 / df + 2.82265 / (df * df)

def _summarize(values: list[float]) -> MetricSummary:
    """Compute sample mean, sample std (ddof=1), and 95% Student-t CI half-width."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    if n <= 1:
        return MetricSummary(mean=mean, std=0.0, ci95_half_width=0.0)
    std = float(np.std(arr, ddof=1))
    t_crit = _t_crit_95(n - 1)
    return MetricSummary(mean=mean, std=std, ci95_half_width=t_crit * std / math.sqrt(n))

def run_replications(config: WarehouseConfig, n_replications: int = 20, base_seed: int = 42) -> BatchResult:
    """
    Execute multiple independent replications and aggregate 95% confidence intervals.

    Parameters
    ----------
    config : WarehouseConfig
        Warehouse simulation configuration.
    n_replications : int, optional
        Number of independent Monte Carlo seeds to run, by default 20.
    base_seed : int, optional
        Starting seed (uses base_seed, ..., base_seed + n_replications - 1),
        by default 42.

    Returns
    -------
    BatchResult
        Individual replication outputs and aggregated KPI summaries.
    """
    if n_replications < 1:
        raise ValueError(f"n_replications must be >= 1, got {n_replications}.")

    reps = [
        run_simulation(config, seed=base_seed + i, record_trace=False)
        for i in range(n_replications)
    ]

    summary = {
        "total_utilization": _summarize([r.total_utilization for r in reps]),
        "total_fulfillment_rate": _summarize([r.total_fulfillment_rate for r in reps]),
        "total_rejected": _summarize([float(r.total_rejected) for r in reps]),
        "groceries_rejection_rate": _summarize([r.groceries.rejection_rate for r in reps]),
        "groceries_mean_wait": _summarize([r.groceries.mean_wait for r in reps]),
        "groceries_avg_queue": _summarize([r.groceries.avg_queue_length for r in reps]),
        "frozen_rejection_rate": _summarize([r.frozen.rejection_rate for r in reps]),
        "frozen_mean_wait": _summarize([r.frozen.mean_wait for r in reps]),
        "frozen_avg_queue": _summarize([r.frozen.avg_queue_length for r in reps]),
    }

    return BatchResult(
        config=config,
        replications=reps,
        summary=summary,
    )