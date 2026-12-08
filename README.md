# Warehouse Operations Simulation (`warehouse_simulation`)

Standalone Python implementation of an event-driven Discrete-Event Simulation (DES) engine for multi-category warehouse order fulfillment with bounded FIFO queues, shared workers, and Longest Queue First (LQF) dispatching.

## Repository Structure

```text
.
├── docs/
│   └── warehouse_sim.md        # Queueing formulation, DES mechanics & conservation laws
├── examples/
│   └── warehouse_config.json   # Sample configuration for pipeline execution
├── notebooks/
│   └── warehouse_sim.ipynb     # Queue dynamics, LQF starvation & workforce sizing analysis
├── src/
│   └── warehouse/
│       ├── __init__.py
│       ├── models.py           # Simulation parameters, state structures & summary metrics
│       ├── simulator.py        # JIT event-driven DES engine (`heapq` + `deque`) & LQF policy
│       └── main.py             # Headless CLI entrypoint & JSON export
├── tests/
│   └── test_warehouse.py       # Conservation laws, detailed-balance limits & edge-case tests
├── .dockerignore
├── .gitignore
├── Dockerfile                  # Headless container image for the CLI simulator
└── pyproject.toml              # Package metadata, dependencies & pytest config
```

## Architecture Principles

* **Minimal Core Dependencies:** The `warehouse` package depends solely on Python's standard library (`heapq`, `collections.deque`) and `numpy`. Plotting and notebook packages (`matplotlib`, `jupyter`) live in optional extras (`[notebook]`).
* **Just-in-Time Event Scheduling:** Avoids fixed time-step overhead by jumping directly between Poisson arrivals and exponential service completions, tracking time-averaged queue lengths and utilization via exact continuous-time area integration after a warm-up period.
* **Headless CLI & Pipeline I/O:** Supports both CLI parameter overrides and JSON-driven pipeline runs via `--input` and `--output`.
* **Invariant-Driven Testing:** Verified against flow conservation, work conservation, and analytical closed-form limits derived from detailed balance (`pytest`).

## Installation

Requires Python >= 3.11.

```bash
python -m venv .venv
source .venv/bin/activate

# Core package only (numpy)
pip install -e .

# With test suite (adds pytest)
pip install -e ".[dev]"

# Full setup including notebooks (adds matplotlib, jupyter)
pip install -e ".[dev,notebook]"
```

## Usage

### Local Python CLI

```bash
# Parameterized simulation run
python -m warehouse.main --workers 5 --horizon 1000 --warmup 24 --output results/warehouse_run.json

# Pipeline mode using a JSON configuration file
python -m warehouse.main --input examples/warehouse_config.json --output results/warehouse_out.json
```

### Docker

```bash
# Build image from repository root
docker build -t warehouse_simulation .

# Standalone run
docker run --rm warehouse_simulation --workers 5 --horizon 1000

# Pipeline mode with mounted input and output directories
docker run --rm \
  -v "$(pwd)/examples:/data/in:ro" \
  -v "$(pwd)/results:/data/out" \
  warehouse_simulation --input /data/in/warehouse_config.json --output /data/out/warehouse_docker.json
```

## Testing

```bash
pytest -v
```