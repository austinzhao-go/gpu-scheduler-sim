"""GPU cluster model.

Simulates a cluster of GPU devices, each with memory and compute capacity.
Tracks allocation state and utilization over time.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GPU:
    """A single GPU device."""

    gpu_id: int
    memory_gb: float = 80.0   # e.g., A100 80GB
    compute_tflops: float = 312.0  # A100 FP16 peak
    memory_used_gb: float = 0.0
    compute_used_tflops: float = 0.0

    @property
    def memory_free_gb(self) -> float:
        return self.memory_gb - self.memory_used_gb

    @property
    def memory_utilization(self) -> float:
        return self.memory_used_gb / self.memory_gb if self.memory_gb > 0 else 0.0

    @property
    def compute_utilization(self) -> float:
        return self.compute_used_tflops / self.compute_tflops if self.compute_tflops > 0 else 0.0

    def can_fit(self, memory_gb: float, compute_tflops: float) -> bool:
        """Check if this GPU has enough resources for a workload."""
        return (
            self.memory_free_gb >= memory_gb
            and self.compute_tflops - self.compute_used_tflops >= compute_tflops
        )

    def allocate(self, memory_gb: float, compute_tflops: float) -> None:
        """Reserve resources on this GPU."""
        assert self.can_fit(memory_gb, compute_tflops), "Insufficient resources"
        self.memory_used_gb += memory_gb
        self.compute_used_tflops += compute_tflops

    def release(self, memory_gb: float, compute_tflops: float) -> None:
        """Free resources on this GPU."""
        self.memory_used_gb = max(0.0, self.memory_used_gb - memory_gb)
        self.compute_used_tflops = max(0.0, self.compute_used_tflops - compute_tflops)


@dataclass
class Cluster:
    """A cluster of GPU devices."""

    gpus: list[GPU] = field(default_factory=list)

    @classmethod
    def create(cls, num_gpus: int = 8, memory_gb: float = 80.0, compute_tflops: float = 312.0) -> Cluster:
        """Create a homogeneous GPU cluster."""
        return cls(gpus=[
            GPU(gpu_id=i, memory_gb=memory_gb, compute_tflops=compute_tflops)
            for i in range(num_gpus)
        ])

    @property
    def num_gpus(self) -> int:
        return len(self.gpus)

    @property
    def avg_memory_utilization(self) -> float:
        if not self.gpus:
            return 0.0
        return sum(g.memory_utilization for g in self.gpus) / len(self.gpus)

    @property
    def avg_compute_utilization(self) -> float:
        if not self.gpus:
            return 0.0
        return sum(g.compute_utilization for g in self.gpus) / len(self.gpus)

    def find_gpu(self, memory_gb: float, compute_tflops: float) -> GPU | None:
        """Find a GPU with enough free resources (first-fit)."""
        for gpu in self.gpus:
            if gpu.can_fit(memory_gb, compute_tflops):
                return gpu
        return None

    def find_gpu_best_fit(self, memory_gb: float, compute_tflops: float) -> GPU | None:
        """Find the GPU with least free memory that still fits (best-fit)."""
        candidates = [g for g in self.gpus if g.can_fit(memory_gb, compute_tflops)]
        if not candidates:
            return None
        return min(candidates, key=lambda g: g.memory_free_gb)

    def total_free_memory_gb(self) -> float:
        return sum(g.memory_free_gb for g in self.gpus)

    def snapshot(self) -> dict:
        """Capture current cluster state for metrics."""
        return {
            "avg_memory_util": self.avg_memory_utilization,
            "avg_compute_util": self.avg_compute_utilization,
            "total_free_memory_gb": self.total_free_memory_gb(),
            "per_gpu": [
                {"id": g.gpu_id, "mem_util": g.memory_utilization, "compute_util": g.compute_utilization}
                for g in self.gpus
            ],
        }
