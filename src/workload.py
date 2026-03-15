"""Workload definitions for the GPU scheduler simulator.

Three workload types with different resource profiles and SLO requirements:
- Inference: low latency, moderate memory, short duration
- Training: high throughput, high memory, long duration
- Batch: flexible latency, variable resources, medium duration
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import random


class WorkloadType(Enum):
    INFERENCE = "inference"
    TRAINING = "training"
    BATCH = "batch"


@dataclass
class Workload:
    """A single workload (job) to be scheduled."""

    workload_id: int
    workload_type: WorkloadType
    memory_gb: float          # GPU memory required
    compute_tflops: float     # Compute required
    duration_s: float         # How long the workload runs
    priority: int = 0         # Higher = more important
    arrival_time: float = 0.0 # When the workload arrives

    # Filled by scheduler
    start_time: float | None = None
    end_time: float | None = None
    gpu_id: int | None = None

    @property
    def wait_time(self) -> float:
        """Time spent waiting in queue."""
        if self.start_time is None:
            return 0.0
        return self.start_time - self.arrival_time

    @property
    def turnaround_time(self) -> float:
        """Total time from arrival to completion."""
        if self.end_time is None:
            return 0.0
        return self.end_time - self.arrival_time

    @property
    def is_completed(self) -> bool:
        return self.end_time is not None


# --- Workload profiles ---

WORKLOAD_PROFILES = {
    WorkloadType.INFERENCE: {
        "memory_gb": (2.0, 20.0),      # Small models to medium
        "compute_tflops": (10.0, 50.0),
        "duration_s": (0.5, 10.0),      # Sub-second to seconds
        "priority": (5, 10),             # High priority (latency-sensitive)
    },
    WorkloadType.TRAINING: {
        "memory_gb": (40.0, 75.0),      # Large memory footprint
        "compute_tflops": (100.0, 300.0),
        "duration_s": (300.0, 3600.0),   # Minutes to hours
        "priority": (1, 5),              # Lower priority
    },
    WorkloadType.BATCH: {
        "memory_gb": (10.0, 40.0),      # Moderate memory
        "compute_tflops": (30.0, 150.0),
        "duration_s": (30.0, 300.0),     # Seconds to minutes
        "priority": (1, 8),              # Variable priority
    },
}


def generate_workload(
    workload_id: int,
    workload_type: WorkloadType,
    arrival_time: float,
    rng: random.Random | None = None,
) -> Workload:
    """Generate a workload with random parameters within its type profile."""
    rng = rng or random.Random()
    profile = WORKLOAD_PROFILES[workload_type]

    return Workload(
        workload_id=workload_id,
        workload_type=workload_type,
        memory_gb=rng.uniform(*profile["memory_gb"]),
        compute_tflops=rng.uniform(*profile["compute_tflops"]),
        duration_s=rng.uniform(*profile["duration_s"]),
        priority=rng.randint(*profile["priority"]),
        arrival_time=arrival_time,
    )


def generate_workload_mix(
    num_workloads: int = 50,
    mix: dict[WorkloadType, float] | None = None,
    arrival_rate: float = 1.0,
    seed: int = 42,
) -> list[Workload]:
    """Generate a mixed workload trace.

    Args:
        num_workloads: Total number of workloads.
        mix: Proportion of each type (must sum to 1.0).
            Default: 60% inference, 20% training, 20% batch.
        arrival_rate: Average arrivals per second (Poisson process).
        seed: Random seed for reproducibility.
    """
    rng = random.Random(seed)

    if mix is None:
        mix = {
            WorkloadType.INFERENCE: 0.6,
            WorkloadType.TRAINING: 0.2,
            WorkloadType.BATCH: 0.2,
        }

    # Build type sequence
    types: list[WorkloadType] = []
    for wtype, fraction in mix.items():
        count = int(num_workloads * fraction)
        types.extend([wtype] * count)
    # Fill remainder with inference
    while len(types) < num_workloads:
        types.append(WorkloadType.INFERENCE)
    rng.shuffle(types)

    # Generate Poisson arrivals
    workloads = []
    current_time = 0.0
    for i, wtype in enumerate(types):
        workload = generate_workload(i, wtype, current_time, rng)
        workloads.append(workload)
        # Exponential inter-arrival time
        current_time += rng.expovariate(arrival_rate)

    return workloads
