#!/usr/bin/env python3
"""
Test Hierarchical All-to-All - Compare flat vs hierarchical strategies
======================================================================

Aurora-specific validation of tile ↔ tile vs GPU ↔ GPU asymmetry using
explicit staged communication.

Usage: mpirun -n 12 python benchmarks/test_hierarchical_alltoall.py
"""

import math
import os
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
    os.environ['MASTER_PORT'] = '29505'

master_addr = mpi_comm.bcast(os.environ.get('MASTER_ADDR'), root=0)
master_port = mpi_comm.bcast(os.environ.get('MASTER_PORT'), root=0)
os.environ['MASTER_ADDR'] = master_addr
os.environ['MASTER_PORT'] = master_port

mpi_comm.Barrier()

# Import Intel GPU support
try:
    import intel_extension_for_pytorch as ipex  # noqa: F401
    import oneccl_bindings_for_pytorch  # noqa: F401
    INTEL_GPU_AVAILABLE = torch.xpu.is_available()
except ImportError:
    INTEL_GPU_AVAILABLE = False

if not INTEL_GPU_AVAILABLE:
    raise RuntimeError(
        "Intel XPU not detected. Run the hierarchical benchmark on Aurora tiles "
        "to measure the expected bandwidth asymmetry."
    )

visible_xpus = torch.xpu.device_count()
if visible_xpus < world_size:
    raise RuntimeError(
        f"Requested {world_size} ranks but only {visible_xpus} XPUs are visible. "
        "Ensure mpirun launches within a full Aurora node."
    )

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

TILES_PER_GPU = 2
ELEMENT_BYTES = 4

gpu_id = rank // TILES_PER_GPU
tile_id = rank % TILES_PER_GPU
num_gpus = world_size // TILES_PER_GPU

if num_gpus * TILES_PER_GPU != world_size:
    raise RuntimeError(
        f"Expected an even number of ranks (tile pairs). Got world_size={world_size}."
    )

# Create process groups
# Tile groups: ranks within same GPU (for intra-GPU communication)
tile_groups = []
for i in range(num_gpus):
    tile_ranks = [i * 2, i * 2 + 1]
    tg = dist.new_group(ranks=tile_ranks)
    tile_groups.append(tg)

my_tile_group = tile_groups[gpu_id]

# GPU group: only tile 0 of each GPU (for inter-GPU communication)
gpu_ranks = [i * 2 for i in range(num_gpus)]
gpu_group = dist.new_group(ranks=gpu_ranks)

if rank == 0:
    print(f"\nHierarchical All-to-All Performance Test")
    print(f"=" * 88)
    print(f"World Size: {world_size}, Backend: {backend}, Device: {device}")
    print(f"Configuration: {num_gpus} GPUs × {TILES_PER_GPU} tiles per GPU")
    print(f"GPU leader ranks (tile 0 only): {gpu_ranks}")
    print(f"=" * 88)


def xpu_synchronize():
    if device.type == 'xpu':
        torch.xpu.synchronize()


def prepare_flat_tensor(size_mb: float):
    total_bytes = int(size_mb * 1024 * 1024)
    logical_elements = math.ceil(total_bytes / ELEMENT_BYTES)
    elements_per_rank = math.ceil(logical_elements / world_size)
    padded_elements = elements_per_rank * world_size
    tensor = torch.randn(padded_elements, dtype=torch.float32, device=device)
    if padded_elements > logical_elements:
        tensor[logical_elements:].zero_()
    physical_bytes = padded_elements * ELEMENT_BYTES
    return tensor, physical_bytes, total_bytes


def build_hierarchical_layout(size_mb: float):
    total_bytes = int(size_mb * 1024 * 1024)
    logical_elements = math.ceil(total_bytes / ELEMENT_BYTES)
    tile_elements = math.ceil(logical_elements / TILES_PER_GPU)
    combined_valid = tile_elements * TILES_PER_GPU
    stage2_slice = math.ceil(combined_valid / num_gpus)
    stage2_total = stage2_slice * num_gpus
    return {
        "bytes_total": total_bytes,
        "tile_elements": tile_elements,
        "combined_valid": combined_valid,
        "stage2_slice": stage2_slice,
        "stage2_total": stage2_total,
        "stage1_bytes": tile_elements * ELEMENT_BYTES,
        "stage2_bytes": stage2_total * ELEMENT_BYTES,
    }


def test_flat_alltoall(tensor_size_mb: float, num_iterations: int = 10):
    input_tensor, physical_bytes, logical_bytes = prepare_flat_tensor(tensor_size_mb)
    output_tensor = torch.empty_like(input_tensor)

    for _ in range(2):
        dist.all_to_all_single(output_tensor, input_tensor)
        xpu_synchronize()
    dist.barrier()

    start = time.perf_counter()
    for _ in range(num_iterations):
        dist.all_to_all_single(output_tensor, input_tensor)
        xpu_synchronize()
    elapsed = time.perf_counter() - start

    avg_time = elapsed / num_iterations
    physical_bw = physical_bytes / avg_time / 1e9
    effective_bw = logical_bytes / avg_time / 1e9

    return avg_time, physical_bw, effective_bw


def test_hierarchical_alltoall(tensor_size_mb: float, num_iterations: int = 10):
    layout = build_hierarchical_layout(tensor_size_mb)
    tile_elements = layout["tile_elements"]
    stage2_total = layout["stage2_total"]
    combined_valid = layout["combined_valid"]

    local_tensor = torch.randn(tile_elements, dtype=torch.float32, device=device)

    if tile_id == 0:
        peer_buffer = torch.empty(tile_elements, dtype=torch.float32, device=device)
        stage2_send = torch.empty(stage2_total, dtype=torch.float32, device=device)
        stage2_recv = torch.empty(stage2_total, dtype=torch.float32, device=device)
        tile1_return = torch.empty(tile_elements, dtype=torch.float32, device=device)
    else:
        stage3_recv = torch.empty(tile_elements, dtype=torch.float32, device=device)

    stage1_acc = 0.0
    stage2_acc = 0.0
    stage3_acc = 0.0

    for _ in range(num_iterations):
        dist.barrier()

        start = time.perf_counter()
        if tile_id == 1:
            dist.send(local_tensor, dst=rank - 1)
        else:
            dist.recv(peer_buffer, src=rank + 1)
        xpu_synchronize()
        stage1_acc += time.perf_counter() - start

        if tile_id == 0:
            stage2_send.zero_()
            stage2_send[:tile_elements] = local_tensor
            stage2_send[tile_elements: tile_elements * 2] = peer_buffer
            if stage2_total > combined_valid:
                stage2_send[combined_valid:].zero_()

            start = time.perf_counter()
            dist.all_to_all_single(stage2_recv, stage2_send, group=gpu_group)
            xpu_synchronize()
            stage2_acc += time.perf_counter() - start

            local_tensor.copy_(stage2_recv[:tile_elements])
            tile1_return.copy_(stage2_recv[tile_elements: tile_elements * 2])

        dist.barrier()

        start = time.perf_counter()
        if tile_id == 0:
            dist.send(tile1_return, dst=rank + 1)
        else:
            dist.recv(stage3_recv, src=rank - 1)
            local_tensor.copy_(stage3_recv)
        xpu_synchronize()
        stage3_acc += time.perf_counter() - start

    avg_s1_local = stage1_acc / num_iterations
    avg_s2_local = stage2_acc / num_iterations
    avg_s3_local = stage3_acc / num_iterations

    s1_tensor = torch.tensor(avg_s1_local, device=device)
    s2_tensor = torch.tensor(avg_s2_local, device=device)
    s3_tensor = torch.tensor(avg_s3_local, device=device)

    dist.all_reduce(s1_tensor, op=dist.ReduceOp.MAX)
    dist.all_reduce(s2_tensor, op=dist.ReduceOp.MAX)
    dist.all_reduce(s3_tensor, op=dist.ReduceOp.MAX)

    max_s1 = s1_tensor.item()
    max_s2 = s2_tensor.item()
    max_s3 = s3_tensor.item()

    total_time = max_s1 + max_s2 + max_s3

    stage1_bw = layout["stage1_bytes"] / max_s1 / 1e9 if max_s1 > 0 else 0.0
    stage2_bw = layout["stage2_bytes"] / max_s2 / 1e9 if max_s2 > 0 else 0.0
    stage3_bw = layout["stage1_bytes"] / max_s3 / 1e9 if max_s3 > 0 else 0.0

    return {
        "total_time": total_time,
        "stage1_time": max_s1,
        "stage2_time": max_s2,
        "stage3_time": max_s3,
        "stage1_bw": stage1_bw,
        "stage2_bw": stage2_bw,
        "stage3_bw": stage3_bw,
        "logical_bytes": layout["bytes_total"],
    }


# Run tests
test_cases = [
    ("Qwen 512x512", 3.1),
    ("Qwen 1024x1024", 12.6),
    ("Qwen 2048x2048", 50.3),
    ("Large (100MB)", 100.0),
]

results = []
for test_name, size_mb in test_cases:
    flat_time, flat_phys_bw, flat_eff_bw = test_flat_alltoall(size_mb, num_iterations=5)
    hier = test_hierarchical_alltoall(size_mb, num_iterations=5)
    speedup = flat_time / hier["total_time"] if hier["total_time"] > 0 else 0.0
    if rank == 0:
        results.append(
            {
                "scenario": test_name,
                "size_mb": size_mb,
                "flat_time": flat_time,
                "flat_phys_bw": flat_phys_bw,
                "flat_eff_bw": flat_eff_bw,
                "hier": hier,
                "speedup": speedup,
            }
        )

if rank == 0:
    print(
        f"\n{'Scenario':<20} {'Size(MB)':>8} {'Flat(ms)':>10} {'Hier(ms)':>10} "
        f"{'S1(ms)':>10} {'S2(ms)':>10} {'S3(ms)':>10} {'Speedup':>9}"
    )
    print(f"{'-'*87}")
    for entry in results:
        hier = entry["hier"]
        print(
            f"{entry['scenario']:<20} {entry['size_mb']:>8.1f} "
            f"{entry['flat_time']*1000:>10.2f} {hier['total_time']*1000:>10.2f} "
            f"{hier['stage1_time']*1000:>10.2f} {hier['stage2_time']*1000:>10.2f} "
            f"{hier['stage3_time']*1000:>10.2f} {entry['speedup']:>8.2f}x"
        )

    print(
        f"\n{'Scenario':<20} {'Flat phys GB/s':>16} {'Flat eff GB/s':>16} "
        f"{'S1 GB/s':>12} {'S2 GB/s':>12} {'S3 GB/s':>12}"
    )
    print(f"{'-'*90}")
    for entry in results:
        hier = entry["hier"]
        print(
            f"{entry['scenario']:<20} {entry['flat_phys_bw']:>16.2f} "
            f"{entry['flat_eff_bw']:>16.2f} {hier['stage1_bw']:>12.2f} "
            f"{hier['stage2_bw']:>12.2f} {hier['stage3_bw']:>12.2f}"
        )
    print(f"{'-'*90}")
    print("\n✓ Hierarchical/flat comparison completed on XPU hardware.\n")

dist.barrier()
dist.destroy_process_group()
