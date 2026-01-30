"""Global process group management for sequence parallelism.

This module provides yunchang-compatible process group management for 
Intel GPU distributed training using oneCCL backend.
"""

import os
import torch
import torch.distributed as dist
from typing import Optional, Dict, Any


class ProcessGroupSingleton:
    """Singleton class to manage Ulysses and Ring process groups.

    Compatible with yunchang's PROCESS_GROUP interface.
    Extended with hierarchical process group support for Aurora topology.
    """

    def __init__(self):
        self.ULYSSES_PG: Optional[dist.ProcessGroup] = None
        self.RING_PG: Optional[dist.ProcessGroup] = None
        self.initialized: bool = False
        self._ulysses_degree: int = 1
        self._ring_degree: int = 1
        self._rank: int = 0
        self._world_size: int = 1

        # Hierarchical process groups for Aurora topology
        self.TILE_GROUPS: Optional[list] = None  # Intra-GPU groups (tile pairs)
        self.CROSS_GPU_GROUPS: Optional[list] = None  # Inter-GPU groups (same tile position)
        self.hierarchical_initialized: bool = False
        self._tiles_per_gpu: int = 2  # Aurora default: 2 tiles per GPU
        
    def __repr__(self):
        return (f"ProcessGroupSingleton(initialized={self.initialized}, "
                f"ulysses_degree={self._ulysses_degree}, "
                f"ring_degree={self._ring_degree})")
    
    @property
    def ulysses_degree(self) -> int:
        """Get Ulysses parallelism degree."""
        return self._ulysses_degree
    
    @property
    def ring_degree(self) -> int:
        """Get Ring parallelism degree."""
        return self._ring_degree


# Global process group instance (yunchang-compatible)
PROCESS_GROUP = ProcessGroupSingleton()


def set_seq_parallel_pg(
    sp_ulysses_degree: int,
    sp_ring_degree: int, 
    rank: int,
    world_size: int,
    backend: str = "ccl"
) -> None:
    """Initialize sequence parallel process groups.
    
    This function is compatible with yunchang's set_seq_parallel_pg API.
    Creates separate process groups for Ulysses and Ring parallelism patterns.
    
    Args:
        sp_ulysses_degree: Degree of Ulysses (sequence) parallelism
        sp_ring_degree: Degree of Ring parallelism  
        rank: Current process rank
        world_size: Total number of processes
        backend: Communication backend (default: "ccl" for Intel GPUs)
        
    Raises:
        ValueError: If degrees don't match world size or already initialized
    """
    global PROCESS_GROUP
    
    if PROCESS_GROUP.initialized:
        raise ValueError("Process groups already initialized")
        
    if sp_ulysses_degree * sp_ring_degree != world_size:
        raise ValueError(
            f"Ulysses degree ({sp_ulysses_degree}) * Ring degree ({sp_ring_degree}) "
            f"must equal world size ({world_size})"
        )
    
    # Store configuration
    PROCESS_GROUP._ulysses_degree = sp_ulysses_degree
    PROCESS_GROUP._ring_degree = sp_ring_degree
    PROCESS_GROUP._rank = rank
    PROCESS_GROUP._world_size = world_size
    
    # Intel GPU optimizations
    if backend == "ccl":
        # Set Intel-specific environment variables for optimal performance
        os.environ.setdefault('CCL_PROCESS_LAUNCHER', 'pmix')
        os.environ.setdefault('CCL_ATL_TRANSPORT', 'mpi')
        os.environ.setdefault('CCL_ZE_IPC_EXCHANGE', 'drmfd')
        os.environ.setdefault('CCL_WORKER_COUNT', str(min(4, sp_ring_degree)))
        
    # Initialize distributed if not already done
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    
    # Create Ulysses process groups (column-wise grouping)
    if sp_ulysses_degree > 1:
        ulysses_groups = []
        for ring_idx in range(sp_ring_degree):
            ulysses_ranks = [
                ring_idx + i * sp_ring_degree
                for i in range(sp_ulysses_degree)
            ]
            ulysses_groups.append(dist.new_group(ulysses_ranks, backend=backend))

        # Find current process's Ulysses group
        ring_idx = rank % sp_ring_degree
        PROCESS_GROUP.ULYSSES_PG = ulysses_groups[ring_idx]
    else:
        # Single process Ulysses group - skip creation to avoid CCL deadlock
        # Single-member groups are semantically no-ops
        PROCESS_GROUP.ULYSSES_PG = None
    
    # Create Ring process groups (row-wise grouping)
    if sp_ring_degree > 1:
        ring_groups = []
        for ulysses_idx in range(sp_ulysses_degree):
            ring_ranks = [
                ulysses_idx * sp_ring_degree + i
                for i in range(sp_ring_degree)
            ]
            ring_groups.append(dist.new_group(ring_ranks, backend=backend))

        # Find current process's Ring group
        ulysses_idx = rank // sp_ring_degree
        PROCESS_GROUP.RING_PG = ring_groups[ulysses_idx]
    else:
        # Single process Ring group - skip creation to avoid CCL deadlock
        # Single-member groups are semantically no-ops
        PROCESS_GROUP.RING_PG = None
    
    PROCESS_GROUP.initialized = True

    # Synchronize all processes
    dist.barrier()


def get_ulysses_pg() -> Optional[dist.ProcessGroup]:
    """Get the Ulysses process group."""
    return PROCESS_GROUP.ULYSSES_PG


def get_ring_pg() -> Optional[dist.ProcessGroup]:
    """Get the Ring process group."""
    return PROCESS_GROUP.RING_PG


def is_initialized() -> bool:
    """Check if process groups are initialized."""
    return PROCESS_GROUP.initialized


def destroy_seq_parallel_pg() -> None:
    """Destroy sequence parallel process groups and reset state."""
    global PROCESS_GROUP

    if PROCESS_GROUP.initialized:
        # Note: PyTorch doesn't provide explicit process group destruction
        # Groups will be cleaned up when the process exits
        PROCESS_GROUP.ULYSSES_PG = None
        PROCESS_GROUP.RING_PG = None
        PROCESS_GROUP.initialized = False
        PROCESS_GROUP._ulysses_degree = 1
        PROCESS_GROUP._ring_degree = 1
        PROCESS_GROUP._rank = 0
        PROCESS_GROUP._world_size = 1

    # Also destroy hierarchical groups if they exist
    if PROCESS_GROUP.hierarchical_initialized:
        PROCESS_GROUP.TILE_GROUPS = None
        PROCESS_GROUP.CROSS_GPU_GROUPS = None
        PROCESS_GROUP.hierarchical_initialized = False
        PROCESS_GROUP._tiles_per_gpu = 2


def setup_hierarchical_process_groups(
    tiles_per_gpu: int = 2,
    process_group: Optional[dist.ProcessGroup] = None,
    backend: str = "ccl"
) -> None:
    """Setup hierarchical process groups for Aurora GPU topology.

    Creates two types of process groups optimized for Aurora's multi-tile architecture:
    1. TILE_GROUPS: Intra-GPU groups connecting tiles on the same physical GPU
    2. CROSS_GPU_GROUPS: Inter-GPU groups connecting same-positioned tiles across GPUs

    This enables hierarchical communication patterns that exploit fast intra-GPU links
    and parallelize inter-GPU communication.

    Args:
        tiles_per_gpu: Number of tiles per GPU (default: 2 for Aurora)
        process_group: Parent process group to use (default: ULYSSES_PG)
        backend: Communication backend (default: "ccl")

    Example:
        For 12 ranks (6 GPUs × 2 tiles):
        - TILE_GROUPS: [(0,1), (2,3), (4,5), (6,7), (8,9), (10,11)]
        - CROSS_GPU_GROUPS: [(0,2,4,6,8,10), (1,3,5,7,9,11)]
    """
    global PROCESS_GROUP

    if PROCESS_GROUP.hierarchical_initialized:
        # Already initialized, skip
        return

    if not dist.is_initialized():
        raise RuntimeError("Distributed backend must be initialized first")

    # Use provided process group or ULYSSES_PG or default world
    if process_group is None:
        if PROCESS_GROUP.ULYSSES_PG is not None:
            process_group = PROCESS_GROUP.ULYSSES_PG
            world_size = dist.get_world_size(process_group)
            rank = dist.get_rank(process_group)
        else:
            world_size = dist.get_world_size()
            rank = dist.get_rank()
    else:
        world_size = dist.get_world_size(process_group)
        rank = dist.get_rank(process_group)

    # Validate topology
    if world_size % tiles_per_gpu != 0:
        # Not an Aurora topology, skip hierarchical setup
        return

    num_gpus = world_size // tiles_per_gpu
    PROCESS_GROUP._tiles_per_gpu = tiles_per_gpu

    # Create tile groups (intra-GPU pairs)
    tile_groups = []
    for gpu_idx in range(num_gpus):
        tile_ranks = [gpu_idx * tiles_per_gpu + t for t in range(tiles_per_gpu)]
        tg = dist.new_group(ranks=tile_ranks, backend=backend)
        tile_groups.append(tg)

    PROCESS_GROUP.TILE_GROUPS = tile_groups

    # Create cross-GPU groups (same tile position across GPUs)
    cross_gpu_groups = []
    for tile_idx in range(tiles_per_gpu):
        cross_ranks = [gpu_idx * tiles_per_gpu + tile_idx for gpu_idx in range(num_gpus)]
        cg = dist.new_group(ranks=cross_ranks, backend=backend)
        cross_gpu_groups.append(cg)

    PROCESS_GROUP.CROSS_GPU_GROUPS = cross_gpu_groups
    PROCESS_GROUP.hierarchical_initialized = True

    # Warmup all process groups to avoid oneCCL "first call P2P not supported" error
    # This allows async isend/irecv to work immediately on first use
    if rank == 0:
        print("[Hierarchical Setup] Warming up process groups for async P2P...")

    # Calculate which groups this rank belongs to
    gpu_id = rank // tiles_per_gpu
    tile_id = rank % tiles_per_gpu

    # Create dummy tensor for warmup (minimal memory footprint)
    dummy = torch.zeros(1, dtype=torch.float32)
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        dummy = dummy.to('xpu')

    # Warmup parent process group (used for intra-GPU P2P communication)
    if process_group is not None:
        dist.all_reduce(dummy, group=process_group, op=dist.ReduceOp.SUM)

    # Warmup ONLY the tile group this rank belongs to (intra-GPU)
    # Each rank belongs to exactly one tile group
    dist.all_reduce(dummy, group=tile_groups[gpu_id], op=dist.ReduceOp.SUM)

    # Warmup ONLY the cross-GPU group this rank belongs to
    # Each rank belongs to exactly one cross-GPU group
    dist.all_reduce(dummy, group=cross_gpu_groups[tile_id], op=dist.ReduceOp.SUM)

    # CRITICAL: Warmup all_to_all_single on cross-GPU groups
    # This triggers CCL all-to-all communicator initialization (~10s on first call)
    # Without this, first actual all-to-all in Phase 2 would be extremely slow
    if rank == 0:
        print("[Hierarchical Setup] Warming up all-to-all on cross-GPU groups (this may take ~10s on first run)...")

    # Create dummy for all-to-all with correct size (num_gpus, not world_size!)
    # cross_gpu_groups have num_gpus members each, not world_size
    cg_size = num_gpus
    a2a_dummy = torch.zeros(cg_size, dtype=torch.float32)
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        a2a_dummy = a2a_dummy.to('xpu')

    # Only warmup the cross-GPU group this rank belongs to
    send_buf = a2a_dummy.clone()
    recv_buf = torch.zeros_like(send_buf)
    try:
        dist.all_to_all_single(recv_buf, send_buf, group=cross_gpu_groups[tile_id])
    except Exception as e:
        if rank == 0:
            print(f"[Hierarchical Setup] Warning: all_to_all warmup failed: {e}")

    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        torch.xpu.synchronize()

    # NOTE: Background thread P2P warmup removed (2026-01-07)
    # ========================================================================
    # Root cause analysis (see cclogs/20260106_solution_c_batch8_performance_issue.md):
    #
    # 1. P2P in background threads causes deadlock due to timing mismatch across ranks
    # 2. Solution C design: tensor prep in background, P2P in main thread
    # 3. Background threads only do tensor operations (reshape, contiguous) - no CCL calls
    # 4. Therefore, background thread CCL warmup is NOT needed and was causing hangs
    #
    # Previous code attempted:
    #   _get_p2p_executor().submit(_bg_p2p).result()  # This deadlocked!
    # ========================================================================

    if rank == 0:
        print("[Hierarchical Setup] Process group warmup complete - all-to-all ready")

    # Synchronize
    dist.barrier()


def get_tile_groups() -> Optional[list]:
    """Get the intra-GPU tile process groups."""
    return PROCESS_GROUP.TILE_GROUPS


def get_cross_gpu_groups() -> Optional[list]:
    """Get the inter-GPU cross process groups."""
    return PROCESS_GROUP.CROSS_GPU_GROUPS


def is_hierarchical_initialized() -> bool:
    """Check if hierarchical process groups are initialized."""
    return PROCESS_GROUP.hierarchical_initialized


def get_tiles_per_gpu() -> int:
    """Get the number of tiles per GPU."""
    return PROCESS_GROUP._tiles_per_gpu


# Feature detection flags (yunchang-compatible)
HAS_LONG_CTX_ATTN = True
HAS_FLASH_ATTN = True
HAS_SPARSE_SAGE_ATTENTION = False  # Not supported on Intel GPUs