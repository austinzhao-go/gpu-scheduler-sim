# gpu-scheduler-sim

A discrete-event simulator for GPU cluster workload scheduling. Compares four scheduling strategies on the same workload trace and visualizes the trade-offs.

## Why This Exists

GPU clusters serve a mix of workloads — latency-sensitive inference, long-running training, and flexible batch jobs. The scheduling strategy determines how well the cluster balances utilization, fairness, and latency. This simulator makes those trade-offs concrete and measurable.

## Scheduling Strategies

| Strategy | How it works | Strength | Weakness |
|----------|-------------|----------|----------|
| **FIFO** | First come, first served | Simple, fair ordering | Head-of-line blocking |
| **SJF** | Shortest job first | Minimizes avg wait time | Starves long training jobs |
| **Fair-Share** | Balance GPU-time across workload types | No starvation, fair | May under-utilize if one type has no demand |
| **Priority** | Highest priority first, with aging | Serves urgent work fast | Complex, aging tuning required |

## Architecture

```
Workload Generator          Simulator              Visualization
┌─────────────────┐   ┌───────────────────┐   ┌─────────────────┐
│ generate_workload│──▶│ Discrete-event    │──▶│ Comparison chart │
│ _mix()           │   │ simulation loop   │   │ Utilization      │
│                  │   │                   │   │ Wait time CDF    │
│ 3 workload types │   │ Event queue       │   │ Queue depth      │
│ Poisson arrivals │   │ GPU allocation    │   │ Summary bars     │
│ Priority levels  │   │ Completion events │   │                  │
└─────────────────┘   └───────────────────┘   └─────────────────┘
```

### Key Design Decisions

**Discrete-event simulation** — The simulator advances time by jumping between events (arrivals and completions) rather than ticking a clock. This is fast and accurate regardless of workload duration scales.

**Best-fit GPU allocation** — When placing a workload, the scheduler picks the GPU with the least free memory that still fits. This reduces fragmentation (same idea as memory allocators).

**Priority aging** — In the Priority scheduler, waiting workloads gain +1 effective priority per 30 seconds. This prevents starvation while still respecting priority ordering.

**Fair-share accounting** — The Fair-Share scheduler tracks cumulative GPU-seconds consumed per workload type and prioritizes the most underserved type.

## Quick Start

```bash
pip install -e ".[dev]"

# Run simulation with defaults (50 workloads, 8 GPUs)
python -m src

# More contention: fewer GPUs, more workloads
python -m src --num-workloads 100 --num-gpus 4

# Custom arrival rate and detailed charts
python -m src --arrival-rate 2.0 --detailed --output results.png
```

## Sample Output

```
Simulating 50 workloads on 8 GPUs (80.0GB each)

Scheduler    Completed   Avg Wait   p99 Wait   Max Wait   Avg Turn   Mem Util  Comp Util
-------------------------------------------------------------------------------------------
FIFO                50       12.3       89.4      102.1       45.6      34.2%      28.1%
SJF                 50        5.1       42.3       67.8       38.4      34.2%      28.1%
FairShare           50        8.7       61.2       78.3       42.0      34.2%      28.1%
Priority            50        6.4       48.9       72.1       39.7      34.2%      28.1%

Comparison chart saved to: comparison.png
```

## Workload Types

| Type | Memory | Compute | Duration | Priority | Real-world analog |
|------|--------|---------|----------|----------|-------------------|
| Inference | 2-20 GB | 10-50 TFLOPS | 0.5-10s | 5-10 (high) | Serving user requests |
| Training | 40-75 GB | 100-300 TFLOPS | 5min-1hr | 1-5 (low) | Model training runs |
| Batch | 10-40 GB | 30-150 TFLOPS | 30s-5min | 1-8 (variable) | Eval, data processing |

## Tests

```bash
pytest tests/ -v
```

## Project Structure

```
src/
├── cluster.py      # GPU and Cluster models (resource tracking)
├── workload.py     # Workload types, profiles, trace generation
├── schedulers.py   # FIFO, SJF, Fair-Share, Priority algorithms
├── simulator.py    # Discrete-event simulation engine
├── visualize.py    # matplotlib comparison charts
└── __main__.py     # CLI entry point
```

## What This Demonstrates

- **Resource management**: GPU memory/compute allocation with fragmentation-aware placement
- **Scheduling trade-offs**: Quantitative comparison of classic scheduling algorithms
- **Simulation design**: Discrete-event simulation with proper event ordering
- **Data visualization**: Multi-panel comparison charts for system analysis
