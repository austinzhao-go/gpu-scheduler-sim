"""Tests for scheduling algorithms."""

import copy

from src.cluster import Cluster
from src.schedulers import FIFOScheduler, SJFScheduler, FairShareScheduler, PriorityScheduler
from src.simulator import Simulator
from src.workload import Workload, WorkloadType, generate_workload_mix


def _make_workloads() -> list[Workload]:
    """Create a small deterministic workload set."""
    return [
        Workload(0, WorkloadType.INFERENCE, memory_gb=10.0, compute_tflops=20.0, duration_s=5.0, priority=8, arrival_time=0.0),
        Workload(1, WorkloadType.TRAINING, memory_gb=60.0, compute_tflops=200.0, duration_s=100.0, priority=2, arrival_time=1.0),
        Workload(2, WorkloadType.INFERENCE, memory_gb=5.0, compute_tflops=10.0, duration_s=2.0, priority=9, arrival_time=2.0),
        Workload(3, WorkloadType.BATCH, memory_gb=30.0, compute_tflops=80.0, duration_s=30.0, priority=5, arrival_time=3.0),
        Workload(4, WorkloadType.INFERENCE, memory_gb=8.0, compute_tflops=15.0, duration_s=3.0, priority=7, arrival_time=4.0),
    ]


def _run_scheduler(scheduler, workloads):
    cluster = Cluster.create(num_gpus=4, memory_gb=80.0)
    sim = Simulator(cluster, scheduler)
    wl_copy = [copy.copy(w) for w in workloads]
    for w in wl_copy:
        w.start_time = None
        w.end_time = None
        w.gpu_id = None
    return sim.run(wl_copy)


def test_fifo_completes_all():
    result = _run_scheduler(FIFOScheduler(), _make_workloads())
    assert result.num_completed == 5
    assert result.makespan > 0


def test_sjf_lower_avg_wait_than_fifo():
    workloads = _make_workloads()
    fifo = _run_scheduler(FIFOScheduler(), workloads)
    sjf = _run_scheduler(SJFScheduler(), workloads)
    # SJF should have lower or equal average wait time
    assert sjf.avg_wait_time <= fifo.avg_wait_time + 0.01


def test_fair_share_completes_all():
    result = _run_scheduler(FairShareScheduler(), _make_workloads())
    assert result.num_completed == 5


def test_priority_completes_all():
    result = _run_scheduler(PriorityScheduler(), _make_workloads())
    assert result.num_completed == 5


def test_all_schedulers_on_generated_workload():
    """Smoke test: all schedulers handle a generated workload mix."""
    workloads = generate_workload_mix(num_workloads=20, seed=123)
    for sched in [FIFOScheduler(), SJFScheduler(), FairShareScheduler(), PriorityScheduler()]:
        result = _run_scheduler(sched, workloads)
        assert result.num_completed == 20, f"{sched.name} didn't complete all workloads"
        assert result.avg_wait_time >= 0
        assert result.avg_memory_utilization >= 0
