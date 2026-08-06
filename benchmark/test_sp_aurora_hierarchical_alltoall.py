#!/usr/bin/env python3
"""
Test script for sp_aurora hierarchical all-to-all implementation.

Tests correctness and performance of hierarchical all-to-all vs baseline.

Usage:
    # Test with 12 ranks (6 GPUs × 2 tiles)
    mpirun -n 12 python benchmarks/test_sp_aurora_hierarchical_alltoall.py

    # Test with debug logging
    XDIT_DEBUG_ALLTOALL=1 mpirun -n 12 python benchmarks/test_sp_aurora_hierarchical_alltoall.py
"""

import os
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from mpi4py import MPI

# Initialize MPI
mpi_comm = MPI.COMM_WORLD
rank = mpi_comm.Get_rank()
world_size = mpi_comm.Get_size()

# Setup distributed environment
os.environ['RANK'] = str(rank)
os.environ['WORLD_SIZE'] = str(world_size)

if rank == 0:
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29514'

master_addr = mpi_comm.bcast(os.environ.get('MASTER_ADDR'), root=0)
master_port = mpi_comm.bcast(os.environ.get('MASTER_PORT'), root=0)
os.environ['MASTER_ADDR'] = master_addr
os.environ['MASTER_PORT'] = master_port
os.environ['CCL_ALLTOALL'] = os.getenv('CCL_ALLTOALL', 'topo')

mpi_comm.Barrier()

# Import Intel GPU support
try:
    import intel_extension_for_pytorch as ipex
    import oneccl_bindings_for_pytorch
    INTEL_GPU_AVAILABLE = torch.xpu.is_available()
except ImportError:
    INTEL_GPU_AVAILABLE = False

if not INTEL_GPU_AVAILABLE:
    if rank == 0:
        print("ERROR: Intel XPU not detected. This test requires Intel GPUs.")
    sys.exit(1)

visible_xpus = torch.xpu.device_count()
if visible_xpus < world_size:
    if rank == 0:
        print(f"ERROR: Requested {world_size} ranks but only {visible_xpus} XPUs visible.")
    sys.exit(1)

device = torch.device(f'xpu:{rank}')
torch.xpu.set_device(device)
backend = 'ccl'

# Initialize torch.distributed
dist.init_process_group(
    backend=backend,
    init_method='env://',
    world_size=world_size,
    rank=rank,
    timeout=timedelta(seconds=120)
)

# Import sp_aurora hierarchical all-to-all
sys.path.insert(0, '/home/binkma/bm_dif/sp_aurora')
import sp_aurora
from sp_aurora.comm.hierarchical_alltoall import hierarchical_ulysses_alltoall_4D
from sp_aurora.comm.all_to_all import all_to_all_4D
from sp_aurora.globals import (
    setup_hierarchical_process_groups,
    get_tile_groups,
    get_cross_gpu_groups,
    is_hierarchical_initialized,
)

# Aurora topology
TILES_PER_GPU = 2
gpu_id = rank // TILES_PER_GPU
tile_id = rank % TILES_PER_GPU
num_gpus = world_size // TILES_PER_GPU

if rank == 0:
    print(f"\n{'='*80}")
    print(f"sp_aurora Hierarchical All-to-All Test")
    print(f"{'='*80}")
    print(f"World Size: {world_size} ranks = {num_gpus} GPUs × {TILES_PER_GPU} tiles")
    print(f"Backend: {backend}, Device: {device.type}")
    print(f"{'='*80}\n")


def xpu_synchronize():
    if device.type == 'xpu':
        torch.xpu.synchronize()


def create_test_input(batch, seq_total, heads_full, head_dim):
    """Create unique input for each rank."""
    seq_per_rank = seq_total // world_size
    torch.manual_seed(42 + rank)
    return torch.randn(
        batch, seq_per_rank, heads_full, head_dim,
        dtype=torch.float32,
        device=device
    )


def test_correctness(batch, seq_total, heads_full, head_dim):
    """Test hierarchical all-to-all against baseline."""
    seq_per_rank = seq_total // world_size
    heads_per_rank = heads_full // world_size

    # Create input
    input_tensor = create_test_input(batch, seq_total, heads_full, head_dim)

    # Baseline flat all-to-all
    baseline_output = all_to_all_4D(
        input_tensor.clone(),
        scatter_idx=2,
        gather_idx=1,
        group=None,
        use_sync=True
    )

    # Hierarchical all-to-all
    hierarchical_output = hierarchical_ulysses_alltoall_4D(
        input_tensor.clone(),
        scatter_idx=2,
        gather_idx=1,
        group=None,
        use_sync=True,
        tiles_per_gpu=TILES_PER_GPU,
        tile_groups=get_tile_groups(),
        cross_gpu_groups=get_cross_gpu_groups()
    )

    dist.barrier()

    # Verify shapes
    expected_shape = (batch, seq_total, heads_per_rank, head_dim)
    assert baseline_output.shape == expected_shape, \
        f"Baseline shape mismatch: {baseline_output.shape} != {expected_shape}"
    assert hierarchical_output.shape == expected_shape, \
        f"Hierarchical shape mismatch: {hierarchical_output.shape} != {expected_shape}"

    # Verify correctness
    if torch.allclose(baseline_output, hierarchical_output, rtol=1e-5, atol=1e-5):
        status = "✓ PASS"
        max_diff = 0.0
    else:
        max_diff = torch.max(torch.abs(baseline_output - hierarchical_output)).item()
        status = f"✗ FAIL (max_diff={max_diff:.2e})"

    return status, max_diff


def test_performance(batch, seq_total, heads_full, head_dim, num_iterations=10):
    """Benchmark hierarchical vs flat all-to-all."""
    seq_per_rank = seq_total // world_size

    # Create input
    input_tensor = create_test_input(batch, seq_total, heads_full, head_dim)

    # Warmup
    for _ in range(2):
        _ = all_to_all_4D(input_tensor.clone(), 2, 1, None, True)
        _ = hierarchical_ulysses_alltoall_4D(
            input_tensor.clone(), 2, 1, None, True,
            TILES_PER_GPU, get_tile_groups(), get_cross_gpu_groups()
        )
    dist.barrier()

    # Benchmark flat all-to-all
    flat_times = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        _ = all_to_all_4D(input_tensor.clone(), 2, 1, None, True)
        xpu_synchronize()
        flat_times.append(time.perf_counter() - start)
    flat_avg = sum(flat_times) / len(flat_times)

    dist.barrier()

    # Benchmark hierarchical all-to-all
    hier_times = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        _ = hierarchical_ulysses_alltoall_4D(
            input_tensor.clone(), 2, 1, None, True,
            TILES_PER_GPU, get_tile_groups(), get_cross_gpu_groups()
        )
        xpu_synchronize()
        hier_times.append(time.perf_counter() - start)
    hier_avg = sum(hier_times) / len(hier_times)

    # Calculate bandwidth
    bytes_per_rank = batch * seq_per_rank * heads_full * head_dim * 4  # float32
    flat_bw = bytes_per_rank / flat_avg / 1e9
    hier_bw = bytes_per_rank / hier_avg / 1e9

    # Calculate speedup
    speedup = flat_avg / hier_avg if hier_avg > 0 else 0

    return flat_avg, hier_avg, flat_bw, hier_bw, speedup, bytes_per_rank


# Setup hierarchical process groups
setup_hierarchical_process_groups(tiles_per_gpu=TILES_PER_GPU, backend=backend)

if rank == 0:
    print(f"Hierarchical process groups initialized: {is_hierarchical_initialized()}")
    print(f"Number of tile groups: {len(get_tile_groups()) if get_tile_groups() else 0}")
    print(f"Number of cross-GPU groups: {len(get_cross_gpu_groups()) if get_cross_gpu_groups() else 0}")
    print()

# Test cases
test_cases = [
    # (name, batch, seq_total, heads, head_dim)
    ("Small 512×512", 2, 512 * 12, 24, 64),
    ("Qwen 1024×1024", 2, 1024 * 12, 24, 64),
    ("Qwen 2048×2048", 2, 2048 * 12, 24, 64),
    ("Large 4K", 2, 4096 * 12, 24, 64),
]

if rank == 0:
    print(f"\n{'='*100}")
    print(f"Correctness Tests")
    print(f"{'='*100}")
    print(f"{'Test Case':<20} {'Status':>15} {'Max Diff':>15}")
    print(f"{'-'*100}")

for test_name, batch, seq_total, heads, head_dim in test_cases:
    status, max_diff = test_correctness(batch, seq_total, heads, head_dim)
    if rank == 0:
        print(f"{test_name:<20} {status:>15} {max_diff:>15.2e}")

if rank == 0:
    print(f"{'-'*100}")
    print(f"\n{'='*100}")
    print(f"Performance Benchmarks")
    print(f"{'='*100}")
    print(f"{'Test Case':<20} {'Size/rank':>12} {'Flat (ms)':>12} {'Hier (ms)':>12} "
          f"{'Flat BW':>12} {'Hier BW':>12} {'Speedup':>10}")
    print(f"{'-'*100}")

for test_name, batch, seq_total, heads, head_dim in test_cases:
    flat_time, hier_time, flat_bw, hier_bw, speedup, bytes_per_rank = \
        test_performance(batch, seq_total, heads, head_dim, num_iterations=10)

    if rank == 0:
        size_mb = bytes_per_rank / (1024 * 1024)
        print(f"{test_name:<20} {size_mb:>10.2f} MB {flat_time*1000:>12.2f} "
              f"{hier_time*1000:>12.2f} {flat_bw:>10.2f} GB/s {hier_bw:>10.2f} GB/s "
              f"{speedup:>10.2f}x")

if rank == 0:
    print(f"{'-'*100}")
    print(f"\n✓ All tests completed.\n")
    print(f"{'='*100}\n")

dist.barrier()
dist.destroy_process_group()
