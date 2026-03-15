"""Tests for GPU cluster model."""

from src.cluster import GPU, Cluster


def test_gpu_allocate_release():
    gpu = GPU(gpu_id=0, memory_gb=80.0, compute_tflops=312.0)
    assert gpu.memory_free_gb == 80.0

    gpu.allocate(40.0, 100.0)
    assert gpu.memory_free_gb == 40.0
    assert gpu.memory_utilization == 0.5

    gpu.release(40.0, 100.0)
    assert gpu.memory_free_gb == 80.0


def test_gpu_can_fit():
    gpu = GPU(gpu_id=0, memory_gb=80.0, compute_tflops=312.0)
    gpu.allocate(60.0, 200.0)
    assert gpu.can_fit(20.0, 100.0)
    assert not gpu.can_fit(30.0, 50.0)  # not enough memory


def test_cluster_create():
    cluster = Cluster.create(num_gpus=4, memory_gb=40.0)
    assert cluster.num_gpus == 4
    assert cluster.gpus[0].memory_gb == 40.0


def test_cluster_find_gpu():
    cluster = Cluster.create(num_gpus=2, memory_gb=80.0, compute_tflops=312.0)
    cluster.gpus[0].allocate(70.0, 300.0)

    gpu = cluster.find_gpu(20.0, 50.0)
    assert gpu is not None
    assert gpu.gpu_id == 1  # first GPU is nearly full

    gpu = cluster.find_gpu(90.0, 50.0)
    assert gpu is None  # no GPU has 90GB free


def test_cluster_best_fit():
    cluster = Cluster.create(num_gpus=3, memory_gb=80.0)
    cluster.gpus[0].allocate(30.0, 0.0)  # 50GB free
    cluster.gpus[1].allocate(60.0, 0.0)  # 20GB free
    cluster.gpus[2].allocate(10.0, 0.0)  # 70GB free

    gpu = cluster.find_gpu_best_fit(15.0, 0.0)
    assert gpu is not None
    assert gpu.gpu_id == 1  # best fit: 20GB free, needs 15GB


def test_cluster_snapshot():
    cluster = Cluster.create(num_gpus=2)
    snap = cluster.snapshot()
    assert snap["avg_memory_util"] == 0.0
    assert len(snap["per_gpu"]) == 2
