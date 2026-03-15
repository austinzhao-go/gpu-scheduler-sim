"""Discrete-event simulator for GPU workload scheduling.

Drives the clock forward event-by-event:
1. Process arrivals up to the current time
2. Complete any running workloads that have finished
3. Ask the scheduler to pick the next job from the queue
4. Record metrics at each time step
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from .cluster import Cluster
from .schedulers import Scheduler, FairShareScheduler
from .workload import Workload


@dataclass
class SimulationResult:
    """Results from a simulation run."""

    scheduler_name: str
    num_workloads: int
    num_completed: int
    makespan: float           # Total time from first arrival to last completion
    avg_wait_time: float
    avg_turnaround_time: float
    p99_wait_time: float
    max_wait_time: float
    avg_memory_utilization: float
    avg_compute_utilization: float
    timeline: list[dict]      # Per-timestep metrics for visualization


@dataclass(order=True)
class Event:
    """A simulation event, ordered by time."""

    time: float
    event_type: str = field(compare=False)    # "arrival" or "completion"
    workload: Workload = field(compare=False)


class Simulator:
    """Discrete-event simulator.

    Args:
        cluster: The GPU cluster to simulate.
        scheduler: The scheduling algorithm to use.
    """

    def __init__(self, cluster: Cluster, scheduler: Scheduler) -> None:
        self.cluster = cluster
        self.scheduler = scheduler

    def run(self, workloads: list[Workload]) -> SimulationResult:
        """Run the simulation on a list of workloads."""
        if not workloads:
            return SimulationResult(
                scheduler_name=self.scheduler.name,
                num_workloads=0, num_completed=0, makespan=0.0,
                avg_wait_time=0.0, avg_turnaround_time=0.0,
                p99_wait_time=0.0, max_wait_time=0.0,
                avg_memory_utilization=0.0, avg_compute_utilization=0.0,
                timeline=[],
            )

        # Initialize event queue with arrivals
        event_queue: list[Event] = []
        for w in workloads:
            heapq.heappush(event_queue, Event(w.arrival_time, "arrival", w))

        queue: list[Workload] = []       # Waiting queue
        running: dict[int, Workload] = {} # workload_id -> workload
        completed: list[Workload] = []
        timeline: list[dict] = []

        current_time = 0.0
        sample_interval = max(1.0, workloads[-1].arrival_time / 200)  # ~200 samples
        next_sample = 0.0

        while event_queue or queue or running:
            # Get next event time
            if event_queue:
                next_event_time = event_queue[0].time
            else:
                # No more events — fast-forward to earliest completion
                if running:
                    next_event_time = min(
                        w.start_time + w.duration_s for w in running.values()
                    )
                else:
                    break

            current_time = next_event_time

            # Process all events at current_time
            while event_queue and event_queue[0].time <= current_time:
                event = heapq.heappop(event_queue)
                if event.event_type == "arrival":
                    queue.append(event.workload)
                elif event.event_type == "completion":
                    self._complete_workload(event.workload, current_time, running, completed)

            # Check for completions among running workloads
            newly_completed = [
                w for w in running.values()
                if w.start_time is not None and w.start_time + w.duration_s <= current_time
            ]
            for w in newly_completed:
                self._complete_workload(w, current_time, running, completed)

            # Schedule from queue
            scheduled = True
            while scheduled and queue:
                scheduled = False
                selected = self.scheduler.select_next(queue, self.cluster, current_time)
                if selected is not None:
                    gpu = self.scheduler.find_gpu_for(selected, self.cluster)
                    if gpu is not None:
                        # Start the workload
                        queue.remove(selected)
                        gpu.allocate(selected.memory_gb, selected.compute_tflops)
                        selected.start_time = current_time
                        selected.gpu_id = gpu.gpu_id
                        running[selected.workload_id] = selected

                        # Schedule completion event
                        completion_time = current_time + selected.duration_s
                        heapq.heappush(
                            event_queue,
                            Event(completion_time, "completion", selected),
                        )
                        scheduled = True

            # Record timeline sample
            if current_time >= next_sample:
                timeline.append({
                    "time": current_time,
                    "queue_depth": len(queue),
                    "running": len(running),
                    "completed": len(completed),
                    "memory_util": self.cluster.avg_memory_utilization,
                    "compute_util": self.cluster.avg_compute_utilization,
                })
                next_sample = current_time + sample_interval

        # Compute aggregate metrics
        wait_times = [w.wait_time for w in completed]
        turnaround_times = [w.turnaround_time for w in completed]
        memory_utils = [t["memory_util"] for t in timeline] if timeline else [0.0]
        compute_utils = [t["compute_util"] for t in timeline] if timeline else [0.0]

        sorted_waits = sorted(wait_times) if wait_times else [0.0]
        p99_idx = min(int(len(sorted_waits) * 0.99), len(sorted_waits) - 1)

        return SimulationResult(
            scheduler_name=self.scheduler.name,
            num_workloads=len(workloads),
            num_completed=len(completed),
            makespan=current_time - workloads[0].arrival_time if completed else 0.0,
            avg_wait_time=sum(wait_times) / len(wait_times) if wait_times else 0.0,
            avg_turnaround_time=sum(turnaround_times) / len(turnaround_times) if turnaround_times else 0.0,
            p99_wait_time=sorted_waits[p99_idx],
            max_wait_time=max(wait_times) if wait_times else 0.0,
            avg_memory_utilization=sum(memory_utils) / len(memory_utils),
            avg_compute_utilization=sum(compute_utils) / len(compute_utils),
            timeline=timeline,
        )

    def _complete_workload(
        self,
        workload: Workload,
        current_time: float,
        running: dict[int, Workload],
        completed: list[Workload],
    ) -> None:
        """Handle workload completion: release GPU resources, record metrics."""
        if workload.workload_id not in running:
            return
        running.pop(workload.workload_id)
        workload.end_time = current_time

        # Release GPU resources
        if workload.gpu_id is not None:
            gpu = self.cluster.gpus[workload.gpu_id]
            gpu.release(workload.memory_gb, workload.compute_tflops)

        # Track fair-share accounting
        if isinstance(self.scheduler, FairShareScheduler):
            self.scheduler.record_completion(workload)

        completed.append(workload)
