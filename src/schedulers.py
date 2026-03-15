"""Scheduling algorithms for GPU workloads.

Four strategies with different trade-offs:
- FIFO: Simple, fair ordering, but head-of-line blocking
- SJF: Minimizes average wait time, but starves long jobs
- FairShare: Balances utilization across workload types
- Priority: Serves highest-priority first, with aging to prevent starvation
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Protocol

from .cluster import Cluster, GPU
from .workload import Workload, WorkloadType


class Scheduler(ABC):
    """Base class for scheduling algorithms."""

    name: str

    @abstractmethod
    def select_next(self, queue: list[Workload], cluster: Cluster, current_time: float) -> Workload | None:
        """Select the next workload to schedule from the queue.

        Returns None if no workload can be scheduled (e.g., no capacity).
        """
        ...

    def find_gpu_for(self, workload: Workload, cluster: Cluster) -> GPU | None:
        """Find a GPU that can run this workload. Uses best-fit by default."""
        return cluster.find_gpu_best_fit(workload.memory_gb, workload.compute_tflops)


class FIFOScheduler(Scheduler):
    """First-In, First-Out scheduling.

    Simple and fair: workloads are served in arrival order.
    Weakness: a large job at the head blocks all smaller jobs behind it.
    """

    name = "FIFO"

    def select_next(self, queue: list[Workload], cluster: Cluster, current_time: float) -> Workload | None:
        for workload in queue:
            gpu = self.find_gpu_for(workload, cluster)
            if gpu is not None:
                return workload
            # FIFO: only try the first job. If it can't fit, wait.
            return None
        return None


class SJFScheduler(Scheduler):
    """Shortest Job First scheduling.

    Minimizes average wait time by running the shortest job that fits.
    Weakness: long-running training jobs may starve.
    """

    name = "SJF"

    def select_next(self, queue: list[Workload], cluster: Cluster, current_time: float) -> Workload | None:
        # Sort candidates by duration (ascending)
        candidates = sorted(queue, key=lambda w: w.duration_s)
        for workload in candidates:
            gpu = self.find_gpu_for(workload, cluster)
            if gpu is not None:
                return workload
        return None


class FairShareScheduler(Scheduler):
    """Fair-share scheduling across workload types.

    Tracks how much GPU-time each workload type has consumed and
    prioritizes the type that's furthest below its fair share.
    """

    name = "FairShare"

    def __init__(self, shares: dict[WorkloadType, float] | None = None) -> None:
        # Target share of total GPU-time per type
        self.shares = shares or {
            WorkloadType.INFERENCE: 0.4,
            WorkloadType.TRAINING: 0.4,
            WorkloadType.BATCH: 0.2,
        }
        self.consumed: dict[WorkloadType, float] = {t: 0.0 for t in WorkloadType}

    def select_next(self, queue: list[Workload], cluster: Cluster, current_time: float) -> Workload | None:
        total_consumed = sum(self.consumed.values()) or 1.0

        # Compute deficit: target_share - actual_share (higher deficit = more underserved)
        type_deficit: dict[WorkloadType, float] = {}
        for wtype in WorkloadType:
            actual = self.consumed[wtype] / total_consumed
            target = self.shares.get(wtype, 0.0)
            type_deficit[wtype] = target - actual

        # Sort queue by type deficit (most underserved first), then by arrival time
        candidates = sorted(
            queue,
            key=lambda w: (-type_deficit.get(w.workload_type, 0.0), w.arrival_time),
        )

        for workload in candidates:
            gpu = self.find_gpu_for(workload, cluster)
            if gpu is not None:
                return workload
        return None

    def record_completion(self, workload: Workload) -> None:
        """Track consumed GPU-time for fair-share accounting."""
        self.consumed[workload.workload_type] += workload.duration_s


class PriorityScheduler(Scheduler):
    """Priority scheduling with aging.

    Serves highest-priority workloads first. To prevent starvation,
    waiting workloads gain +1 effective priority per `aging_interval` seconds.
    """

    name = "Priority"

    def __init__(self, aging_interval: float = 30.0) -> None:
        self.aging_interval = aging_interval

    def _effective_priority(self, workload: Workload, current_time: float) -> float:
        """Priority + aging bonus for time spent waiting."""
        wait = current_time - workload.arrival_time
        aging_bonus = wait / self.aging_interval
        return workload.priority + aging_bonus

    def select_next(self, queue: list[Workload], cluster: Cluster, current_time: float) -> Workload | None:
        # Sort by effective priority (descending)
        candidates = sorted(
            queue,
            key=lambda w: -self._effective_priority(w, current_time),
        )
        for workload in candidates:
            gpu = self.find_gpu_for(workload, cluster)
            if gpu is not None:
                return workload
        return None


# Registry for easy access
SCHEDULERS: dict[str, type[Scheduler]] = {
    "fifo": FIFOScheduler,
    "sjf": SJFScheduler,
    "fair-share": FairShareScheduler,
    "priority": PriorityScheduler,
}
