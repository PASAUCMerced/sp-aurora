#!/usr/bin/env python3
"""
Hierarchical Ulysses All-to-All Test V2 - Corrected
====================================================

Correct hierarchical decomposition:
- Phase 1: Full intra-GPU 2×2 all-to-all
- Phase 2: Inter-GPU 6×6 all-to-all (two groups in parallel)

Usage: mpirun -n 12 python benchmarks/test_ulysses_alltoall_hierarchical_fixed.py
"""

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
    os.environ['MASTER_PORT'] = '29513'

master_addr = mpi_comm.bcast(os.environ.get('MASTER_ADDR'), root=0)
master_port = mpi_comm.bcast(os.environ.get('MASTER_PORT'), root=0)
os.environ['MASTER_ADDR'] = master_addr
os.environ['MASTER_PORT'] = master_port
os.environ['CCL_ALLTOALL'] = os.getenv('CCL_ALLTOALL', 'topo')

mpi_comm.Barrier()

# Import Intel GPU support
try:
    import intel_extension_for_pytorch as ipex  # noqa: F401
    import oneccl_bindings_for_pytorch  # noqa: F401
    INTEL_GPU_AVAILABLE = torch.xpu.is_available()
except ImportError:
    INTEL_GPU_AVAILABLE = False

if not INTEL_GPU_AVAILABLE:
    raise RuntimeError("Intel XPU not detected.")

visible_xpus = torch.xpu.device_count()
if visible_xpus < world_size:
    raise RuntimeError(
        f"Requested {world_size} ranks but only {visible_xpus} XPUs visible."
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

# Aurora topology: 6 GPUs × 2 tiles
TILES_PER_GPU = 2
gpu_id = rank // TILES_PER_GPU
tile_id = rank % TILES_PER_GPU
num_gpus = world_size // TILES_PER_GPU

# Create tile groups (intra-GPU)
tile_groups = []
for i in range(num_gpus):
    tile_ranks = [i * 2, i * 2 + 1]
    tg = dist.new_group(ranks=tile_ranks)
    tile_groups.append(tg)

my_tile_group = tile_groups[gpu_id]

# Create cross-GPU groups (inter-GPU) - same tile position across GPUs
cross_gpu_groups = []
for tile_idx in range(TILES_PER_GPU):
    cross_ranks = [i * 2 + tile_idx for i in range(num_gpus)]
    cg = dist.new_group(ranks=cross_ranks)
    cross_gpu_groups.append(cg)

my_cross_gpu_group = cross_gpu_groups[tile_id]

if rank == 0:
    print(f"\n{'='*80}")
    print(f"Hierarchical Ulysses V2 - Corrected")
    print(f"{'='*80}")
    print(f"World Size: {world_size} ranks = {num_gpus} GPUs × {TILES_PER_GPU} tiles")
    print(f"Backend: {backend}, Device: {device.type}")
    print(f"\nCorrect 2-phase decomposition:")
    print(f"  Phase 1: Full intra-GPU 2×2 all-to-all")
    print(f"  Phase 2: Inter-GPU 6×6 all-to-all (two groups in parallel)")
    print(f"{'='*80}\n")


def xpu_synchronize():
    if device.type == 'xpu':
        torch.xpu.synchronize()


def create_ulysses_input(batch, seq_total, heads_full, head_dim):
    """Create unique input for each rank."""
    seq_per_rank = seq_total // world_size
    torch.manual_seed(42 + rank)
    return torch.randn(
        batch, seq_per_rank, heads_full, head_dim,
        dtype=torch.float32,
        device=device
    )


def ulysses_all_to_all(input_tensor):
    """
    Baseline flat all-to-all implementation for correctness verification.
    (batch, seq/P, heads_full, dim) → (batch, seq_full, heads/P, dim)
    """
    batch, seq_per_rank, heads_full, head_dim = input_tensor.shape

    assert heads_full % world_size == 0, \
        f"heads {heads_full} must be divisible by world_size {world_size}"

    seq_total = seq_per_rank * world_size
    heads_per_rank = heads_full // world_size

    # Reshape for all-to-all
    reshaped = input_tensor.reshape(batch, seq_per_rank, world_size, heads_per_rank, head_dim)
    transposed = reshaped.transpose(0, 2).contiguous()

    # All-to-all communication
    output = torch.empty_like(transposed)
    dist.all_to_all_single(output, transposed)
    xpu_synchronize()

    # Reshape to output format
    output = output.reshape(seq_total, batch, heads_per_rank, head_dim)
    output = output.transpose(0, 1).contiguous()

    return output


def hierarchical_ulysses_v2_corrected(input_tensor):
    """
    Correct Hierarchical all-to-all matching the non-commented version.

    Phase 1: Intra-GPU exchange (2×2 all-to-all within each GPU)
    - Each tile exchanges data with its peer tile on the same GPU
    - After Phase 1, each tile has collected data for its parity destinations

    Phase 2: Inter-GPU all-to-all (among same-parity tiles across GPUs)
    - Even tiles (0,2,4,6,8,10) exchange among themselves
    - Odd tiles (1,3,5,7,9,11) exchange among themselves
    """
    batch, seq_per_rank, heads_full, head_dim = input_tensor.shape
    seq_total = seq_per_rank * world_size
    heads_per_rank = heads_full // world_size

    assert heads_full % world_size == 0, \
        f"heads {heads_full} must be divisible by world_size {world_size}"

    # Reshape input so dimension 0 enumerates destination ranks
    # [B, S/P, H, D] → [B, S/P, P, H/P, D] → [P, S/P, B, H/P, D]
    reshaped = input_tensor.reshape(batch, seq_per_rank, world_size, heads_per_rank, head_dim)
    transposed = reshaped.transpose(0, 2).contiguous()

    # View as [num_gpus, TILES_PER_GPU, S/P, B, H/P, D]
    # This organizes data by destination GPU and tile
    per_gpu = transposed.reshape(
        num_gpus,
        TILES_PER_GPU,
        seq_per_rank,
        batch,
        heads_per_rank,
        head_dim,
    )

    dist.barrier()

    # ============================================================================
    # Phase 1: Intra-GPU 2×2 exchange
    # ============================================================================
    phase1_start = time.perf_counter()
    
    peer_rank = rank ^ 1  # XOR to get peer tile on same GPU (0↔1, 2↔3, ...)
    peer_tile = 1 - tile_id  # 0→1, 1→0

    # Extract data for my tile and peer tile
    keep = per_gpu[:, tile_id].contiguous()      # [num_gpus, S/P, B, H/P, D]
    send = per_gpu[:, peer_tile].contiguous()    # [num_gpus, S/P, B, H/P, D]
    recv = torch.empty_like(send)

    # Exchange with peer (avoid deadlock with ordered send/recv)
    if tile_id == 0:
        dist.send(send, dst=peer_rank)
        dist.recv(recv, src=peer_rank)
    else:
        dist.recv(recv, src=peer_rank)
        dist.send(send, dst=peer_rank)

    xpu_synchronize()

    # Stack to create [num_gpus, 2, S/P, B, H/P, D]
    # Dimension 1 represents the two tiles (0 and 1)
    if tile_id == 0:
        phase1_output = torch.stack((keep, recv), dim=1)
    else:
        phase1_output = torch.stack((recv, keep), dim=1)

    phase1_time = time.perf_counter() - phase1_start

    # ============================================================================
    # Phase 2: Inter-GPU all-to-all among same-parity tiles
    # ============================================================================
    phase2_start = time.perf_counter()
    
    # phase1_output shape: [num_gpus, 2, S/P, B, H/P, D]
    # Dimension 0 will be distributed in all-to-all
    send_phase2 = phase1_output.contiguous()
    recv_phase2 = torch.empty_like(send_phase2)

    # All-to-all within cross-GPU group (same parity tiles)
    dist.all_to_all_single(recv_phase2, send_phase2, group=my_cross_gpu_group)

    xpu_synchronize()
    phase2_time = time.perf_counter() - phase2_start

    # ============================================================================
    # Phase 3: Reconstruct output
    # ============================================================================
    # Assemble per-source-rank data (dimension 0 enumerates source ranks)
    output_rank_space = torch.empty(
        world_size,
        seq_per_rank,
        batch,
        heads_per_rank,
        head_dim,
        dtype=input_tensor.dtype,
        device=device,
    )

    # Fill in data from all source ranks
    for src_gpu in range(num_gpus):
        base_rank = src_gpu * TILES_PER_GPU
        # recv_phase2[src_gpu, 0] = data from src_gpu's tile 0
        # recv_phase2[src_gpu, 1] = data from src_gpu's tile 1
        output_rank_space[base_rank] = recv_phase2[src_gpu, 0]
        output_rank_space[base_rank + 1] = recv_phase2[src_gpu, 1]

    # Reshape to final layout: [P, S/P, B, H/P, D] → [S, B, H/P, D] → [B, S, H/P, D]
    output = output_rank_space.reshape(seq_total, batch, heads_per_rank, head_dim)
    output = output.transpose(0, 1).contiguous()

    return output, (phase1_time, phase2_time)


def test_hierarchical_v2(batch, seq_total, heads_full, head_dim, num_iterations=10):
    """Test hierarchical V2 with correctness verification."""
    seq_per_rank = seq_total // world_size
    heads_per_rank = heads_full // world_size

    # Create input tensor
    input_tensor = create_ulysses_input(batch, seq_total, heads_full, head_dim)

    # Warmup
    for _ in range(2):
        _, _ = hierarchical_ulysses_v2_corrected(input_tensor)
    dist.barrier()

    # Timed runs
    phase1_acc = 0.0
    phase2_acc = 0.0

    for _ in range(num_iterations):
        output, (p1, p2) = hierarchical_ulysses_v2_corrected(input_tensor)
        phase1_acc += p1
        phase2_acc += p2

    avg_phase1 = phase1_acc / num_iterations
    avg_phase2 = phase2_acc / num_iterations
    total_time = avg_phase1 + avg_phase2

    # Verify output shape
    expected_shape = (batch, seq_total, heads_per_rank, head_dim)
    assert output.shape == expected_shape, \
        f"Rank {rank}: Output shape {output.shape} != expected {expected_shape}"

    # Verify correctness against baseline all-to-all
    correctness_status = ""
    if num_iterations == 5:  # Only verify on the test run, not warmup
        baseline_output = ulysses_all_to_all(input_tensor)
        dist.barrier()

        # Check if outputs match
        if torch.allclose(output, baseline_output, rtol=1e-5, atol=1e-5):
            correctness_status = "✓ PASS"
        else:
            max_diff = torch.max(torch.abs(output - baseline_output)).item()
            correctness_status = f"✗ FAIL (max_diff={max_diff:.2e})"

    # Calculate bandwidth
    bytes_per_rank = batch * seq_per_rank * heads_full * head_dim * 4  # float32
    bandwidth_gbps = bytes_per_rank / total_time / 1e9

    return total_time, (avg_phase1, avg_phase2), bandwidth_gbps, bytes_per_rank, correctness_status


# ============================================================================
# Performance Test Suite
# ============================================================================

test_cases = [
    # (name, batch, seq_total, heads, head_dim)
    ("Qwen 512×512",   2, 512 * 12,  24, 64),   # ~6 MB per rank
    ("Qwen 1024×1024", 2, 1024 * 12, 24, 64),   # ~12 MB per rank
    ("Qwen 2048×2048", 2, 2048 * 12, 24, 64),   # ~24 MB per rank
    # Fine-grained samples around 4K to find regression point
    ("2.5K",           2, 2560 * 12, 24, 64),   # ~30 MB per rank
    ("3K",             2, 3072 * 12, 24, 64),   # ~36 MB per rank
    ("3.5K",           2, 3584 * 12, 24, 64),   # ~42 MB per rank
    ("Large 4K",       2, 4096 * 12, 24, 64),   # ~48 MB per rank
    ("4.5K",           2, 4608 * 12, 24, 64),   # ~54 MB per rank
    ("5K",             2, 5120 * 12, 24, 64),   # ~60 MB per rank
    ("5.5K",           2, 5632 * 12, 24, 64),   # ~66 MB per rank
    ("6K",             2, 6144 * 12, 24, 64),   # ~72 MB per rank
    ("7K",             2, 7168 * 12, 24, 64),   # ~84 MB per rank
    ("XLarge 8K",      2, 8192 * 12, 24, 64),   # ~96 MB per rank
    ("XXLarge 16K",    2, 16384 * 12, 24, 64),  # ~192 MB per rank
]

if rank == 0:
    print(f"\n{'='*100}")
    print(f"Hierarchical Ulysses V2 - Correctness & Performance Test")
    print(f"{'='*100}")
    print(f"Configuration: {world_size} ranks, {num_gpus} GPUs, {TILES_PER_GPU} tiles/GPU")
    print(f"Cross-GPU group size: {dist.get_world_size(my_cross_gpu_group)}")
    print(f"{'='*100}\n")
    
    print(f"{'Test Case':<20} {'Size/rank':>12} {'Total (ms)':>12} {'P1 (ms)':>10} "
          f"{'P2 (ms)':>10} {'BW (GB/s)':>12} {'Status':>15}")
    print(f"{'-'*100}")

for test_name, batch, seq_total, heads, head_dim in test_cases:
    total_time, (p1, p2), bandwidth, bytes_per_rank, status = test_hierarchical_v2(
        batch, seq_total, heads, head_dim, num_iterations=10
    )

    if rank == 0:
        size_mb = bytes_per_rank / (1024 * 1024)
        print(f"{test_name:<20} {size_mb:>10.2f} MB {total_time*1000:>12.2f} "
              f"{p1*1000:>10.2f} {p2*1000:>10.2f} {bandwidth:>12.2f} {status:>15}")

if rank == 0:
    print(f"{'-'*100}")
    print(f"\n✓ Hierarchical V2 Corrected test completed.\n")
    print(f"{'='*100}\n")

dist.barrier()
dist.destroy_process_group()