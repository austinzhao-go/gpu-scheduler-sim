"""Run the GPU scheduler simulator.

Usage:
    python -m src                        # Default: 50 workloads, 8 GPUs, all schedulers
    python -m src --num-workloads 100    # More workloads
    python -m src --num-gpus 4           # Smaller cluster (more contention)
    python -m src --output results.png   # Custom output path
"""

import argparse
import copy

from .cluster import Cluster
from .schedulers import FIFOScheduler, SJFScheduler, FairShareScheduler, PriorityScheduler
from .simulator import Simulator
from .visualize import plot_comparison, plot_detailed, print_comparison_table
from .workload import generate_workload_mix


def main():
    parser = argparse.ArgumentParser(description="GPU Scheduler Simulator")
    parser.add_argument("--num-workloads", type=int, default=50, help="Number of workloads")
    parser.add_argument("--num-gpus", type=int, default=8, help="Number of GPUs in cluster")
    parser.add_argument("--gpu-memory", type=float, default=80.0, help="GPU memory (GB)")
    parser.add_argument("--arrival-rate", type=float, default=1.0, help="Workload arrivals per second")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=str, default="comparison.png", help="Output chart path")
    parser.add_argument("--detailed", action="store_true", help="Generate detailed 3x2 chart")
    args = parser.parse_args()

    # Generate workload trace (same for all schedulers)
    workloads = generate_workload_mix(
        num_workloads=args.num_workloads,
        arrival_rate=args.arrival_rate,
        seed=args.seed,
    )

    print(f"\nSimulating {args.num_workloads} workloads on {args.num_gpus} GPUs "
          f"({args.gpu_memory}GB each)\n")

    # Run each scheduler on the same workload trace
    schedulers = [
        FIFOScheduler(),
        SJFScheduler(),
        FairShareScheduler(),
        PriorityScheduler(),
    ]

    results = []
    for sched in schedulers:
        # Each run needs a fresh cluster and workload copy
        cluster = Cluster.create(num_gpus=args.num_gpus, memory_gb=args.gpu_memory)
        workload_copy = [copy.copy(w) for w in workloads]
        for w in workload_copy:
            w.start_time = None
            w.end_time = None
            w.gpu_id = None

        sim = Simulator(cluster, sched)
        result = sim.run(workload_copy)
        results.append(result)

    # Print comparison table
    print_comparison_table(results)

    # Generate charts
    if args.detailed:
        path = plot_detailed(results, args.output.replace(".png", "_detailed.png"))
        print(f"\nDetailed chart saved to: {path}")
    path = plot_comparison(results, args.output)
    print(f"Comparison chart saved to: {path}")


if __name__ == "__main__":
    main()
