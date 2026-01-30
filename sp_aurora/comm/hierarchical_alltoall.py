# Copyright (c) Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Hierarchical All-to-All implementation for Aurora GPU topology

import os
import torch
import torch.distributed as dist
from typing import Optional, List, NamedTuple, Tuple
import time
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, Future

# =============================================================================
# Fused SYCL Kernel Support - DISABLED
# =============================================================================
# Benchmark results (2026-01-11) showed PyTorch fallback is faster:
#   - 1.1 MB: Fused 1.37x faster (only case where fused wins)
#   - 9+ MB: PyTorch 3-10x faster
#
# Root cause: PyTorch's transpose().contiguous() is hardware-optimized on Intel XPU.
# The fused kernel's scattered write pattern cannot compete.
#
# To re-enable for testing: set XDIT_USE_FUSED_KERNEL=true
# =============================================================================
FUSED_KERNEL_AVAILABLE = False  # Disabled - PyTorch fallback is faster
_fused_phase1_module = None

def is_fused_kernel_enabled() -> bool:
    """Check if fused kernel should be used. DISABLED by default."""
    return False  # Always use PyTorch fallback - it's faster


def _fallback_phase1_prepare(
    input_tensor: torch.Tensor,
    world_size: int,
    tiles_per_gpu: int,
    tile_id: int,
    peer_tile_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    PyTorch implementation of Phase1 tensor preparation.
    This is the default and recommended path - faster than fused SYCL kernel.
    """
    bs, shard_seqlen, heads_full, head_dim = input_tensor.shape
    heads_per_rank = heads_full // world_size
    num_gpus = world_size // tiles_per_gpu

    # Ensure contiguous
    tensor = input_tensor
    if hasattr(torch, 'xpu') and tensor.is_xpu and not tensor.is_contiguous():
        tensor = tensor.contiguous()

    # Reshape and transpose
    reshaped = tensor.reshape(bs, shard_seqlen, world_size, heads_per_rank, head_dim)
    transposed = reshaped.transpose(0, 2).contiguous()
    per_gpu = transposed.reshape(
        num_gpus, tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim
    )

    # Extract keep and send
    keep = per_gpu[:, tile_id].contiguous()
    send = per_gpu[:, peer_tile_id].contiguous()
    recv = torch.empty_like(send)

    return keep, send, recv


def _fused_phase1_prepare(
    input_tensor: torch.Tensor,
    world_size: int,
    tiles_per_gpu: int,
    tile_id: int,
    peer_tile_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused Phase1 tensor preparation - DISABLED, always uses fallback.
    Kept for API compatibility with existing code.
    """
    # Always use fallback - fused kernel is disabled
    return _fallback_phase1_prepare(
        input_tensor, world_size, tiles_per_gpu, tile_id, peer_tile_id
    )


# Thread pool for async P2P operations (Solution C)
# Reuse from async_alltoall.py if available, otherwise create local
try:
    from sp_aurora.comm.async_alltoall import _get_p2p_executor
except ImportError:
    _P2P_EXECUTOR: Optional[ThreadPoolExecutor] = None

    def _get_p2p_executor() -> ThreadPoolExecutor:
        """Get or create the global thread pool for async P2P operations."""
        global _P2P_EXECUTOR
        if _P2P_EXECUTOR is None:
            _P2P_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="AsyncP2P")
        return _P2P_EXECUTOR

try:
    import intel_extension_for_pytorch as ipex
    IPEX_AVAILABLE = True
except ImportError:
    IPEX_AVAILABLE = False

# Import profiling support
try:
    from sp_aurora.profiling import get_global_profiler
    from sp_aurora.profiling.all_to_all_profiler import PROFILING_DISABLED
    PROFILING_AVAILABLE = not PROFILING_DISABLED
except ImportError:
    PROFILING_AVAILABLE = False
    PROFILING_DISABLED = True
    def get_global_profiler():
        return None


# =============================================================================
# V-First Async Phase1 Optimization
# =============================================================================
# Enable/disable via environment variable:
#   XDIT_ENABLE_VFIRST_OVERLAP=true  (default: false)
#
# This optimization allows V tensor's Phase1 P2P to overlap with Q/K processing
# since V doesn't need normalization or RoPE.
# =============================================================================

def is_vfirst_overlap_enabled() -> bool:
    """Check if V-First overlap optimization is enabled."""
    return os.environ.get('XDIT_ENABLE_VFIRST_OVERLAP', 'false').lower() in ['true', '1', 'yes']


@dataclass
class Phase1Handle:
    """Handle for async Phase 1 P2P operation.

    Contains all state needed to complete Phase 1 and continue to Phase 2/3.
    Used by V-First optimization to overlap V's Phase1 with Q/K computation.

    When use_background_thread=True (Solution C), the tensor preparation and P2P
    operations run in a background thread, enabling true computation-communication
    overlap.
    """
    # P2P request handles (None when using background thread mode)
    send_req: Optional[dist.Work]
    recv_req: Optional[dist.Work]
    # Results from Phase1 (filled by background thread if applicable)
    keep: Optional[torch.Tensor]
    send: Optional[torch.Tensor]  # Send buffer (for background P2P fallback)
    recv: Optional[torch.Tensor]
    tile_id: int
    # Reshaped input for Phase 2/3
    per_gpu: Optional[torch.Tensor]
    # Context for Phase 2/3
    input_tensor: torch.Tensor
    world_size: int
    rank: int
    gpu_id: int
    num_gpus: int
    tiles_per_gpu: int
    group: Optional[dist.ProcessGroup]
    tile_groups: Optional[list]  # MULTI-NODE FIX: node-local groups for P2P
    cross_gpu_groups: Optional[list]
    use_sync: bool
    shard_seqlen: int
    heads_per_rank: int
    head_dim: int
    bs: int
    # Profiling timestamps
    phase1_start: Optional[float] = None
    p2p_issue_time: Optional[float] = None
    # Solution C: Background thread support
    p2p_future: Optional[Future] = None
    use_background_thread: bool = False
    # Barrier-based background P2P (Solution C v2)
    p2p_done: bool = False  # True if P2P completed in background thread
    error: Optional[Exception] = None  # Error from background thread


def hierarchical_phase1_async(
    input_tensor: torch.Tensor,
    scatter_idx: int = 2,
    gather_idx: int = 1,
    group: Optional[dist.ProcessGroup] = None,
    use_sync: bool = True,
    tiles_per_gpu: int = 2,
    tile_groups: Optional[list] = None,  # MULTI-NODE FIX: node-local groups for P2P
    cross_gpu_groups: Optional[list] = None,
    use_background_thread: bool = True,  # Tensor prep in bg thread, P2P in main thread (avoids deadlock)
) -> Phase1Handle:
    """
    Start Phase 1 P2P asynchronously, return handle for later completion.

    This is the first part of the V-First optimization. Call this for V tensor
    early, then do Q/K processing, then call hierarchical_complete_alltoall().

    When use_background_thread=True (Solution C), the entire tensor preparation
    and P2P operations are submitted to a background thread, enabling true
    computation-communication overlap. This solves the oneCCL pseudo-async problem.

    Args:
        input_tensor: Input tensor (bs, seq_len/P, num_heads, head_dim)
        scatter_idx: Dimension to scatter (default 2 for heads)
        gather_idx: Dimension to gather (default 1 for sequence)
        group: Process group for communication
        use_sync: Whether to synchronize after operations
        tiles_per_gpu: Number of tiles per GPU (default 2 for Aurora)
        cross_gpu_groups: Pre-created inter-GPU process groups
        use_background_thread: If True, run tensor prep + P2P in background thread (Solution C)

    Returns:
        Phase1Handle: Handle to complete the operation later
    """
    # Allow disabling Solution C via environment variable for testing
    if os.environ.get('XDIT_DISABLE_SOLUTION_C', '').lower() in ('1', 'true'):
        use_background_thread = False

    assert input_tensor.dim() == 4, f"input must be 4D tensor, got {input_tensor.dim()}"
    assert scatter_idx == 2 and gather_idx == 1, "Async Phase1 only supports forward path"

    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group) if group else dist.get_rank()

    if world_size % tiles_per_gpu != 0:
        raise RuntimeError(
            f"Async Phase1 requires world_size({world_size}) divisible by tiles_per_gpu({tiles_per_gpu})"
        )

    if cross_gpu_groups is None:
        raise RuntimeError("Async Phase1 requires pre-initialized cross_gpu_groups")

    # Aurora topology detection
    num_gpus = world_size // tiles_per_gpu
    gpu_id = rank // tiles_per_gpu
    tile_id = rank % tiles_per_gpu

    bs, shard_seqlen, heads_full, head_dim = input_tensor.shape
    heads_per_rank = heads_full // world_size

    assert heads_full % world_size == 0, \
        f"num_heads {heads_full} must be divisible by world_size {world_size}"

    # ===========================================================================
    # Solution C: Background thread mode
    # ===========================================================================
    # When use_background_thread=True, submit entire tensor prep + P2P to background
    # thread. This solves oneCCL pseudo-async problem by moving blocking operations
    # off the main thread.
    if rank == 0:
        print(f"[DEBUG V-First] hierarchical_phase1_async entered, rank={rank}, use_bg_thread={use_background_thread}", flush=True)

    if use_background_thread:
        # Create handle with placeholder values (will be filled by background thread)
        handle = Phase1Handle(
            send_req=None,
            recv_req=None,
            keep=None,
            send=None,  # Will be filled by background thread
            recv=None,
            tile_id=tile_id,
            per_gpu=None,
            input_tensor=input_tensor,
            world_size=world_size,
            rank=rank,
            gpu_id=gpu_id,
            num_gpus=num_gpus,
            tiles_per_gpu=tiles_per_gpu,
            group=group,
            tile_groups=tile_groups,  # MULTI-NODE FIX
            cross_gpu_groups=cross_gpu_groups,
            use_sync=use_sync,
            shard_seqlen=shard_seqlen,
            heads_per_rank=heads_per_rank,
            head_dim=head_dim,
            bs=bs,
            phase1_start=None,
            p2p_issue_time=None,
            p2p_future=None,
            use_background_thread=True,
        )

        # Check if barrier-based P2P is enabled (default: True for full overlap)
        use_barrier_p2p = os.environ.get('XDIT_BARRIER_P2P', 'true').lower() in ('1', 'true')

        # MULTI-NODE FIX: Use tile_groups for P2P instead of main group
        # oneCCL's isend/irecv doesn't support multi-node when group spans nodes
        my_tile_group = tile_groups[gpu_id] if tile_groups else group
        # NOTE: dist.isend/irecv expects GLOBAL rank even when using a group
        peer_rank = rank ^ 1  # XOR to get peer tile (0↔1, 2↔3, etc.)

        def _prepare_and_p2p():
            """Execute tensor prep + barrier + P2P in background thread.

            Barrier ensures all ranks are ready before P2P, avoiding deadlock.
            This enables V's entire Phase1 to overlap with Q/K computation.

            Uses fused SYCL kernel when available for 75-80% speedup in tensor prep.
            """
            try:
                if rank == 0:
                    print(f"[DEBUG V-First BG] _prepare_and_p2p started, rank={rank}", flush=True)

                # 1. Tensor preparation (use fused kernel if available)
                peer_tile = 1 - tile_id

                if is_fused_kernel_enabled():
                    # Fused kernel: single SYCL launch instead of 5 operations
                    keep, send, recv = _fused_phase1_prepare(
                        input_tensor, world_size, tiles_per_gpu, tile_id, peer_tile
                    )
                    per_gpu = None  # Not needed when using fused kernel
                else:
                    # Fallback: original PyTorch operations
                    tensor = input_tensor
                    if hasattr(torch, 'xpu') and tensor.is_xpu and not tensor.is_contiguous():
                        tensor = tensor.contiguous()

                    reshaped = tensor.reshape(bs, shard_seqlen, world_size, heads_per_rank, head_dim)
                    transposed = reshaped.transpose(0, 2).contiguous()
                    per_gpu = transposed.reshape(
                        num_gpus, tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim
                    )

                    keep = per_gpu[:, tile_id].contiguous()
                    send = per_gpu[:, peer_tile].contiguous()
                    recv = torch.empty_like(send)

                handle.keep = keep
                handle.send = send
                handle.recv = recv
                handle.per_gpu = per_gpu

                if rank == 0:
                    print(f"[DEBUG V-First BG] tensor prep done, send.shape={send.shape}", flush=True)

                # 2. P2P in background thread (no barrier - P2P order prevents deadlock)
                # MULTI-NODE FIX: Use my_tile_group (node-local) instead of group
                if use_barrier_p2p:
                    if rank == 0:
                        print(f"[DEBUG V-First BG] about to issue P2P, peer_rank={peer_rank}, tile_id={tile_id}", flush=True)

                    # P2P order: tile_0 sends first, tile_1 receives first
                    # This ordering prevents deadlock without needing barrier
                    if tile_id == 0:
                        req_s = dist.isend(send, dst=peer_rank, group=my_tile_group)
                        req_r = dist.irecv(recv, src=peer_rank, group=my_tile_group)
                    else:
                        req_r = dist.irecv(recv, src=peer_rank, group=my_tile_group)
                        req_s = dist.isend(send, dst=peer_rank, group=my_tile_group)

                    if rank == 0:
                        print(f"[DEBUG V-First BG] P2P issued, waiting...", flush=True)

                    req_s.wait()
                    req_r.wait()
                    handle.p2p_done = True

                    if rank == 0:
                        print(f"[DEBUG V-First BG] P2P completed!", flush=True)

            except Exception as e:
                if rank == 0:
                    print(f"[DEBUG V-First BG] EXCEPTION: {e}", flush=True)
                handle.error = e

        executor = _get_p2p_executor()
        handle.p2p_future = executor.submit(_prepare_and_p2p)
        return handle

    # ===========================================================================
    # Original synchronous mode (use_background_thread=False)
    # ===========================================================================
    # Profiling setup
    profiler = get_global_profiler() if PROFILING_AVAILABLE else None
    fine_grained_profiling = profiler and profiler._active

    peer_rank = rank ^ 1
    peer_tile = 1 - tile_id

    # ========== Use fused kernel if available ==========
    if is_fused_kernel_enabled():
        t0 = time.perf_counter() if fine_grained_profiling else None

        keep, send, recv = _fused_phase1_prepare(
            input_tensor, world_size, tiles_per_gpu, tile_id, peer_tile
        )
        per_gpu = None  # Not needed when using fused kernel

        t4 = time.perf_counter() if fine_grained_profiling else None
        phase1_start = t4

        # Record fused kernel timing
        if fine_grained_profiling and rank == 0:
            fused_time = (t4 - t0) * 1000
            profiler.record_all_to_all(
                input_shape=input_tensor.shape,
                output_shape=keep.shape,
                time_ms=fused_time,
                layer_name="phase1_fused_kernel_prepare",
                bytes_per_element=input_tensor.element_size(),
                process_group=group
            )
    else:
        # ========== Fine-grained timing for v_concat_async_start breakdown ==========
        t0 = time.perf_counter() if fine_grained_profiling else None

        # Intel GPU: ensure contiguous memory
        if hasattr(torch, 'xpu') and input_tensor.is_xpu:
            if not input_tensor.is_contiguous():
                input_tensor = input_tensor.contiguous()

        t1 = time.perf_counter() if fine_grained_profiling else None

        # Reshape input to organize data by destination rank
        reshaped = input_tensor.reshape(bs, shard_seqlen, world_size, heads_per_rank, head_dim)
        transposed = reshaped.transpose(0, 2).contiguous()

        t2 = time.perf_counter() if fine_grained_profiling else None

        # Organize by destination GPU and tile
        per_gpu = transposed.reshape(
            num_gpus, tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim,
        )

        t3 = time.perf_counter() if fine_grained_profiling else None

        phase1_start = time.perf_counter() if fine_grained_profiling else None

        # 优化: 只在需要时调用 contiguous，避免不必要的内存复制
        keep_view = per_gpu[:, tile_id]
        send_view = per_gpu[:, peer_tile]
        keep = keep_view.contiguous() if not keep_view.is_contiguous() else keep_view
        send = send_view.contiguous() if not send_view.is_contiguous() else send_view
        recv = torch.empty_like(send)

        t4 = time.perf_counter() if fine_grained_profiling else None

        # Record fine-grained timings (only in non-fused path)
        if fine_grained_profiling and rank == 0:
            input_contig_time = (t1 - t0) * 1000
            reshape_transpose_time = (t2 - t1) * 1000
            per_gpu_reshape_time = (t3 - t2) * 1000
            extract_tiles_time = (t4 - t3) * 1000

            profiler.record_all_to_all(
                input_shape=input_tensor.shape,
                output_shape=input_tensor.shape,
                time_ms=input_contig_time,
                layer_name="phase1_detail_input_contig",
                bytes_per_element=input_tensor.element_size(),
                process_group=group
            )
            profiler.record_all_to_all(
                input_shape=input_tensor.shape,
                output_shape=transposed.shape,
                time_ms=reshape_transpose_time,
                layer_name="phase1_detail_reshape_transpose",
                bytes_per_element=input_tensor.element_size(),
                process_group=group
            )
            profiler.record_all_to_all(
                input_shape=transposed.shape,
                output_shape=per_gpu.shape,
                time_ms=per_gpu_reshape_time,
                layer_name="phase1_detail_per_gpu_reshape",
                bytes_per_element=input_tensor.element_size(),
                process_group=group
            )
            profiler.record_all_to_all(
                input_shape=per_gpu.shape,
                output_shape=send.shape,
                time_ms=extract_tiles_time,
                layer_name="phase1_detail_extract_tiles",
                bytes_per_element=input_tensor.element_size(),
                process_group=group
            )

    # Add GPU sync before timing to get accurate P2P measurement
    # Ensures previous tensor ops (contiguous, empty_like) are complete
    if fine_grained_profiling:
        if hasattr(torch, 'xpu') and input_tensor.is_xpu:
            torch.xpu.synchronize()
        elif input_tensor.is_cuda:
            torch.cuda.synchronize()

    p2p_issue_start = time.perf_counter() if fine_grained_profiling else None

    # MULTI-NODE FIX: Use tile_groups for P2P instead of main group
    my_tile_group = tile_groups[gpu_id] if tile_groups else group
    # NOTE: dist.isend/irecv expects GLOBAL rank even when using a group
    # peer_rank is already computed as rank ^ 1 above

    # Issue async P2P (don't wait yet!)
    if tile_id == 0:
        send_req = dist.isend(send, dst=peer_rank, group=my_tile_group)
        recv_req = dist.irecv(recv, src=peer_rank, group=my_tile_group)
    else:
        recv_req = dist.irecv(recv, src=peer_rank, group=my_tile_group)
        send_req = dist.isend(send, dst=peer_rank, group=my_tile_group)

    p2p_issue_time = (time.perf_counter() - p2p_issue_start) * 1000 if fine_grained_profiling else None

    # Record P2P issue time (applies to both fused and non-fused paths)
    if fine_grained_profiling and rank == 0:
        profiler.record_all_to_all(
            input_shape=send.shape,
            output_shape=recv.shape,
            time_ms=p2p_issue_time,
            layer_name="phase1_detail_p2p_issue",
            bytes_per_element=input_tensor.element_size(),
            process_group=group
        )

    return Phase1Handle(
        send_req=send_req,
        recv_req=recv_req,
        keep=keep,
        send=send,  # Include send buffer for consistency
        recv=recv,
        tile_id=tile_id,
        per_gpu=per_gpu,
        input_tensor=input_tensor,
        world_size=world_size,
        rank=rank,
        gpu_id=gpu_id,
        num_gpus=num_gpus,
        tiles_per_gpu=tiles_per_gpu,
        group=group,
        tile_groups=tile_groups,  # MULTI-NODE FIX
        cross_gpu_groups=cross_gpu_groups,
        use_sync=use_sync,
        shard_seqlen=shard_seqlen,
        heads_per_rank=heads_per_rank,
        head_dim=head_dim,
        bs=bs,
        phase1_start=phase1_start,
        p2p_issue_time=p2p_issue_time,
        p2p_future=None,
        use_background_thread=False,
    )


def hierarchical_complete_alltoall(handle: Phase1Handle) -> torch.Tensor:
    """
    Complete the hierarchical all-to-all started by hierarchical_phase1_async.

    This waits for Phase 1 P2P to complete, then executes Phase 2 and Phase 3.

    Args:
        handle: Phase1Handle from hierarchical_phase1_async()

    Returns:
        Redistributed tensor (bs, seq_len, num_heads/P, head_dim)
    """
    if handle.rank == 0:
        print(f"[DEBUG V-First] hierarchical_complete_alltoall entered", flush=True)

    profiler = get_global_profiler() if PROFILING_AVAILABLE else None
    fine_grained_profiling = profiler and profiler._active

    # Wait for Phase 1 P2P to complete
    if fine_grained_profiling:
        p2p_wait_start = time.perf_counter()

    # Solution C v2: If P2P done in background (barrier mode), just wait for future
    if handle.use_background_thread and handle.p2p_future is not None:
        if handle.rank == 0:
            print(f"[DEBUG V-First] waiting for p2p_future.result()...", flush=True)
        handle.p2p_future.result()  # Block until background thread completes
        if handle.rank == 0:
            print(f"[DEBUG V-First] p2p_future.result() returned, p2p_done={handle.p2p_done}", flush=True)
        handle.p2p_future = None
        if handle.error:
            raise RuntimeError(f"Phase1 background error: {handle.error}")
        # Only do P2P in main thread if not already done in background
        # MULTI-NODE FIX: Use tile_groups (node-local) for P2P
        if not handle.p2p_done and handle.send is not None:
            my_tile_group = handle.tile_groups[handle.gpu_id] if handle.tile_groups else handle.group
            # NOTE: dist.isend/irecv expects GLOBAL rank even when using a group
            peer_rank = handle.rank ^ 1  # XOR to get global peer rank
            if handle.tile_id == 0:
                send_req = dist.isend(handle.send, dst=peer_rank, group=my_tile_group)
                recv_req = dist.irecv(handle.recv, src=peer_rank, group=my_tile_group)
            else:
                recv_req = dist.irecv(handle.recv, src=peer_rank, group=my_tile_group)
                send_req = dist.isend(handle.send, dst=peer_rank, group=my_tile_group)
            send_req.wait()
            recv_req.wait()
    elif handle.send_req is not None and handle.recv_req is not None:
        handle.send_req.wait()
        handle.recv_req.wait()

    if fine_grained_profiling:
        p2p_wait_time = (time.perf_counter() - p2p_wait_start) * 1000
        sync_start = time.perf_counter()

    # Synchronize for Intel GPU
    if hasattr(torch, 'xpu') and handle.input_tensor.device.type == 'xpu':
        torch.xpu.synchronize()

    if fine_grained_profiling:
        sync_time = (time.perf_counter() - sync_start) * 1000
        stack_start = time.perf_counter()

    # Stack to create [num_gpus, 2, seq/P, bs, heads/P, dim]
    if handle.tile_id == 0:
        phase1_output = torch.stack((handle.keep, handle.recv), dim=1)
    else:
        phase1_output = torch.stack((handle.recv, handle.keep), dim=1)

    if fine_grained_profiling:
        stack_time = (time.perf_counter() - stack_start) * 1000
        phase1_time = (time.perf_counter() - handle.phase1_start) * 1000 if handle.phase1_start else 0

        # Record Phase 1 profiling
        profiler.record_all_to_all(
            input_shape=handle.recv.shape,
            output_shape=handle.recv.shape,
            time_ms=phase1_time,
            layer_name="hierarchical_phase1_async_total",
            bytes_per_element=handle.recv.element_size(),
            process_group=handle.group
        )
        if handle.p2p_issue_time:
            profiler.record_all_to_all(
                input_shape=handle.recv.shape,
                output_shape=handle.recv.shape,
                time_ms=handle.p2p_issue_time,
                layer_name="hierarchical_phase1_async_p2p_issue",
                bytes_per_element=handle.recv.element_size(),
                process_group=handle.group
            )

    # Phase 2: Inter-GPU all-to-all
    if fine_grained_profiling:
        phase2_start = time.perf_counter()

    my_cross_gpu_group = handle.cross_gpu_groups[handle.tile_id]
    send_phase2 = phase1_output.contiguous()
    recv_phase2 = torch.empty_like(send_phase2)

    dist.all_to_all_single(recv_phase2, send_phase2, group=my_cross_gpu_group)

    if hasattr(torch, 'xpu') and handle.input_tensor.device.type == 'xpu':
        torch.xpu.synchronize()
    elif handle.use_sync and handle.input_tensor.device.type == 'cuda':
        torch.cuda.synchronize()

    if fine_grained_profiling:
        phase2_time = (time.perf_counter() - phase2_start) * 1000
        profiler.record_all_to_all(
            input_shape=send_phase2.shape,
            output_shape=recv_phase2.shape,
            time_ms=phase2_time,
            layer_name="hierarchical_phase2_async_inter_gpu",
            bytes_per_element=send_phase2.element_size(),
            process_group=my_cross_gpu_group
        )

    # Phase 3: Reconstruct output (OPTIMIZED - direct reshape)
    if fine_grained_profiling:
        phase3_start = time.perf_counter()

    seq_total = handle.shard_seqlen * handle.world_size

    # OPTIMIZED: Direct reshape instead of loop
    # recv_phase2 shape: [num_gpus, 2, shard_seqlen, bs, heads_per_rank, head_dim]
    # Row-major memory order: [gpu0_tile0, gpu0_tile1, gpu1_tile0, ...] = [rank0, rank1, rank2, ...]
    if not recv_phase2.is_contiguous():
        recv_phase2 = recv_phase2.contiguous()
    output = recv_phase2.reshape(seq_total, handle.bs, handle.heads_per_rank, handle.head_dim)
    output = output.transpose(0, 1).contiguous()

    if fine_grained_profiling:
        phase3_time = (time.perf_counter() - phase3_start) * 1000
        profiler.record_all_to_all(
            input_shape=recv_phase2.shape,
            output_shape=output.shape,
            time_ms=phase3_time,
            layer_name="hierarchical_phase3_async_reconstruct",
            bytes_per_element=output.element_size(),
            process_group=handle.group
        )

    return output


def hierarchical_batched_qkv_alltoall(
    query: torch.Tensor,
    key: torch.Tensor,
    value_handle: Phase1Handle,
    scatter_idx: int = 2,
    gather_idx: int = 1,
    group: Optional[dist.ProcessGroup] = None,
    use_sync: bool = True,
    tiles_per_gpu: int = 2,
    tile_groups: Optional[list] = None,  # MULTI-NODE FIX: node-local groups for P2P
    cross_gpu_groups: Optional[list] = None,
) -> tuple:
    """
    Batched hierarchical all-to-all for Q, K, V with V-First optimization.

    V's Phase1 was already started asynchronously. This function:
    1. Starts Q and K Phase1 async (now overlapping with V Phase1 completion)
    2. Waits for all Phase1s to complete
    3. Batches Phase2 for Q, K, V together (single all-to-all with larger tensor)
    4. Reconstructs Q, K, V outputs

    This achieves true overlap by hiding V's Phase1 behind Q/K processing,
    and batching Phase2 to reduce communication overhead.

    Args:
        query: Query tensor (bs, seq_len/P, num_heads, head_dim)
        key: Key tensor (bs, seq_len/P, num_heads, head_dim)
        value_handle: Phase1Handle from hierarchical_phase1_async() for V
        scatter_idx: Dimension to scatter (default 2)
        gather_idx: Dimension to gather (default 1)
        group: Process group
        use_sync: Whether to sync
        tiles_per_gpu: Tiles per GPU (2 for Aurora)
        cross_gpu_groups: Pre-created cross-GPU groups

    Returns:
        (query_layer, key_layer, value_layer) - redistributed tensors
    """
    profiler = get_global_profiler() if PROFILING_AVAILABLE else None
    fine_grained_profiling = profiler and profiler._active

    # Use V's handle to get topology info
    world_size = value_handle.world_size
    rank = value_handle.rank
    tile_id = value_handle.tile_id
    num_gpus = value_handle.num_gpus

    if fine_grained_profiling:
        batch_start = time.perf_counter()

    # =========================================================================
    # Step 1: Start Q and K Phase1 async (V Phase1 is already in flight)
    # =========================================================================
    if fine_grained_profiling:
        qk_phase1_start = time.perf_counter()

    # Prepare Q for Phase1
    bs, shard_seqlen, heads_full, head_dim = query.shape
    heads_per_rank = heads_full // world_size

    def prepare_phase1(tensor):
        """Prepare tensor for Phase1 P2P."""
        if hasattr(torch, 'xpu') and tensor.is_xpu and not tensor.is_contiguous():
            tensor = tensor.contiguous()
        reshaped = tensor.reshape(bs, shard_seqlen, world_size, heads_per_rank, head_dim)
        transposed = reshaped.transpose(0, 2).contiguous()
        per_gpu = transposed.reshape(num_gpus, tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim)
        return per_gpu

    q_per_gpu = prepare_phase1(query)
    k_per_gpu = prepare_phase1(key)

    gpu_id = value_handle.gpu_id
    peer_tile = 1 - tile_id
    peer_rank = rank ^ 1  # XOR to get global peer rank

    # MULTI-NODE FIX: Use tile_groups for P2P instead of main group
    my_tile_group = tile_groups[gpu_id] if tile_groups else group
    # NOTE: dist.isend/irecv expects GLOBAL rank even when using a group

    # =========================================================================
    # 优化: 合并 Q+K 发送，减少 P2P 调用次数 (4次 -> 2次)
    # =========================================================================
    t_qk_prepare_start = time.perf_counter() if fine_grained_profiling else None

    # Prepare Q tiles
    q_keep = q_per_gpu[:, tile_id].contiguous()
    q_send = q_per_gpu[:, peer_tile].contiguous()

    # Prepare K tiles
    k_keep = k_per_gpu[:, tile_id].contiguous()
    k_send = k_per_gpu[:, peer_tile].contiguous()

    # 合并 Q+K 为单个张量发送 (沿第一个维度 cat)
    # q_send shape: [num_gpus, seq/P, bs, heads/P, dim]
    # qk_send shape: [2*num_gpus, seq/P, bs, heads/P, dim]
    qk_send = torch.cat([q_send, k_send], dim=0).contiguous()
    qk_recv = torch.empty_like(qk_send)

    t_qk_prepare_end = time.perf_counter() if fine_grained_profiling else None

    # 单次 isend/irecv 替代原来的 4 次调用
    # MULTI-NODE FIX: Use my_tile_group (node-local) for P2P
    if tile_id == 0:
        qk_send_req = dist.isend(qk_send, dst=peer_rank, group=my_tile_group)
        qk_recv_req = dist.irecv(qk_recv, src=peer_rank, group=my_tile_group)
    else:
        qk_recv_req = dist.irecv(qk_recv, src=peer_rank, group=my_tile_group)
        qk_send_req = dist.isend(qk_send, dst=peer_rank, group=my_tile_group)

    t_qk_issue_end = time.perf_counter() if fine_grained_profiling else None

    if fine_grained_profiling:
        qk_prepare_time = (t_qk_prepare_end - t_qk_prepare_start) * 1000
        qk_p2p_issue_time = (t_qk_issue_end - t_qk_prepare_end) * 1000
        qk_phase1_issue_time = (t_qk_issue_end - qk_phase1_start) * 1000

        if rank == 0:
            profiler.record_all_to_all(
                input_shape=query.shape,
                output_shape=qk_send.shape,
                time_ms=qk_prepare_time,
                layer_name="qk_merged_phase1_prepare",
                bytes_per_element=query.element_size(),
                process_group=group
            )
            profiler.record_all_to_all(
                input_shape=qk_send.shape,
                output_shape=qk_recv.shape,
                time_ms=qk_p2p_issue_time,
                layer_name="qk_merged_phase1_p2p_issue",
                bytes_per_element=query.element_size(),
                process_group=group
            )
            profiler.record_all_to_all(
                input_shape=query.shape,
                output_shape=query.shape,
                time_ms=qk_phase1_issue_time,
                layer_name="qk_phase1_issue_no_overlap",
                bytes_per_element=query.element_size(),
                process_group=group
            )

    # =========================================================================
    # Step 2: Wait for ALL Phase1s to complete (V, Q+K merged)
    # =========================================================================
    if rank == 0:
        print(f"[DEBUG V-First BATCHED] Step2: waiting for Phase1s to complete", flush=True)

    if fine_grained_profiling:
        wait_start = time.perf_counter()

    # Wait for V Phase1
    # Solution C v2: If P2P done in background (barrier mode), just wait for future
    # Otherwise, do P2P in main thread (fallback mode)
    if value_handle.use_background_thread and value_handle.p2p_future is not None:
        if rank == 0:
            print(f"[DEBUG V-First BATCHED] waiting for V p2p_future.result()...", flush=True)
        value_handle.p2p_future.result()  # Block until background thread completes
        if rank == 0:
            print(f"[DEBUG V-First BATCHED] V p2p_future returned, p2p_done={value_handle.p2p_done}", flush=True)
        value_handle.p2p_future = None
        if value_handle.error:
            raise RuntimeError(f"V Phase1 background error: {value_handle.error}")
        # Only do P2P in main thread if not already done in background
        # MULTI-NODE FIX: Use my_tile_group (node-local) for P2P
        # NOTE: dist.isend/irecv expects GLOBAL rank even when using a group
        if not value_handle.p2p_done and value_handle.send is not None:
            if tile_id == 0:
                v_send_req = dist.isend(value_handle.send, dst=peer_rank, group=my_tile_group)
                v_recv_req = dist.irecv(value_handle.recv, src=peer_rank, group=my_tile_group)
            else:
                v_recv_req = dist.irecv(value_handle.recv, src=peer_rank, group=my_tile_group)
                v_send_req = dist.isend(value_handle.send, dst=peer_rank, group=my_tile_group)
            v_send_req.wait()
            v_recv_req.wait()
    elif value_handle.send_req is not None and value_handle.recv_req is not None:
        value_handle.send_req.wait()
        value_handle.recv_req.wait()

    # Wait for merged Q+K Phase1 (只需等待 2 个请求，而不是 4 个)
    if rank == 0:
        print(f"[DEBUG V-First BATCHED] waiting for Q+K P2P...", flush=True)
    qk_send_req.wait()
    qk_recv_req.wait()
    if rank == 0:
        print(f"[DEBUG V-First BATCHED] Q+K P2P completed!", flush=True)

    # Synchronize for Intel GPU
    if hasattr(torch, 'xpu') and query.device.type == 'xpu':
        torch.xpu.synchronize()

    if fine_grained_profiling:
        wait_time = (time.perf_counter() - wait_start) * 1000
        profiler.record_all_to_all(
            input_shape=qk_recv.shape,
            output_shape=qk_recv.shape,
            time_ms=wait_time,
            layer_name="vfirst_batched_phase1_wait_all",
            bytes_per_element=qk_recv.element_size(),
            process_group=group
        )

    # =========================================================================
    # Step 3: Stack Phase1 outputs
    # =========================================================================
    if fine_grained_profiling:
        stack_start = time.perf_counter()

    # Split received Q+K back into separate tensors
    # qk_recv shape: [2*num_gpus, seq/P, bs, heads/P, dim]
    q_recv, k_recv = torch.chunk(qk_recv, 2, dim=0)

    # V Phase1 output
    if tile_id == 0:
        v_phase1_out = torch.stack((value_handle.keep, value_handle.recv), dim=1)
    else:
        v_phase1_out = torch.stack((value_handle.recv, value_handle.keep), dim=1)

    # Q Phase1 output
    if tile_id == 0:
        q_phase1_out = torch.stack((q_keep, q_recv), dim=1)
    else:
        q_phase1_out = torch.stack((q_recv, q_keep), dim=1)

    # K Phase1 output
    if tile_id == 0:
        k_phase1_out = torch.stack((k_keep, k_recv), dim=1)
    else:
        k_phase1_out = torch.stack((k_recv, k_keep), dim=1)

    if fine_grained_profiling:
        stack_time = (time.perf_counter() - stack_start) * 1000

    # =========================================================================
    # Step 4: Phase2 - Inter-GPU all-to-all for Q, K, V separately
    # =========================================================================
    # Note: Batching Q+K+V into single all-to-all doesn't work correctly because
    # all_to_all_single splits by num_gpus, not by 3*num_gpus chunks.
    # We execute them separately but they can still benefit from Phase1 overlap.
    if fine_grained_profiling:
        phase2_start = time.perf_counter()

    my_cross_gpu_group = cross_gpu_groups[tile_id]

    # Make contiguous for all-to-all
    q_send = q_phase1_out.contiguous()
    k_send = k_phase1_out.contiguous()
    v_send = v_phase1_out.contiguous()

    q_recv_phase2 = torch.empty_like(q_send)
    k_recv_phase2 = torch.empty_like(k_send)
    v_recv_phase2 = torch.empty_like(v_send)

    # Execute Phase2 all-to-all for Q, K, V
    dist.all_to_all_single(q_recv_phase2, q_send, group=my_cross_gpu_group)
    dist.all_to_all_single(k_recv_phase2, k_send, group=my_cross_gpu_group)
    dist.all_to_all_single(v_recv_phase2, v_send, group=my_cross_gpu_group)

    if hasattr(torch, 'xpu') and query.device.type == 'xpu':
        torch.xpu.synchronize()
    elif use_sync and query.device.type == 'cuda':
        torch.cuda.synchronize()

    if fine_grained_profiling:
        phase2_time = (time.perf_counter() - phase2_start) * 1000
        profiler.record_all_to_all(
            input_shape=q_send.shape,
            output_shape=q_recv_phase2.shape,
            time_ms=phase2_time,
            layer_name="vfirst_phase2_qkv_separate",
            bytes_per_element=q_send.element_size(),
            process_group=my_cross_gpu_group
        )

    # =========================================================================
    # Step 5: Phase3 - Reconstruct Q, K, V outputs (OPTIMIZED - direct reshape)
    # =========================================================================
    if fine_grained_profiling:
        phase3_start = time.perf_counter()

    seq_total = shard_seqlen * world_size

    def reconstruct_output_optimized(recv_phase2):
        """OPTIMIZED: Direct reshape instead of loop.
        recv_phase2 shape: [num_gpus, 2, shard_seqlen, bs, heads_per_rank, head_dim]
        Row-major memory order: [gpu0_tile0, gpu0_tile1, gpu1_tile0, ...] = [rank0, rank1, rank2, ...]
        """
        # torch.chunk may return non-contiguous views, make contiguous if needed
        if not recv_phase2.is_contiguous():
            recv_phase2 = recv_phase2.contiguous()
        output = recv_phase2.reshape(seq_total, bs, heads_per_rank, head_dim)
        return output.transpose(0, 1).contiguous()

    query_layer = reconstruct_output_optimized(q_recv_phase2)
    key_layer = reconstruct_output_optimized(k_recv_phase2)
    value_layer = reconstruct_output_optimized(v_recv_phase2)

    if fine_grained_profiling:
        phase3_time = (time.perf_counter() - phase3_start) * 1000
        total_time = (time.perf_counter() - batch_start) * 1000

        profiler.record_all_to_all(
            input_shape=query.shape,
            output_shape=query_layer.shape,
            time_ms=phase3_time,
            layer_name="vfirst_batched_phase3_reconstruct",
            bytes_per_element=query.element_size(),
            process_group=group
        )
        profiler.record_all_to_all(
            input_shape=query.shape,
            output_shape=query_layer.shape,
            time_ms=total_time,
            layer_name="vfirst_batched_total",
            bytes_per_element=query.element_size(),
            process_group=group
        )

    return query_layer, key_layer, value_layer


def hierarchical_ulysses_alltoall_4D(
    input_tensor: torch.Tensor,
    scatter_idx: int = 2,
    gather_idx: int = 1,
    group: Optional[dist.ProcessGroup] = None,
    use_sync: bool = True,
    tiles_per_gpu: int = 2,
    tile_groups: Optional[list] = None,
    cross_gpu_groups: Optional[list] = None,
) -> torch.Tensor:
    """
    Hierarchical all-to-all for 4D tensors optimized for Aurora GPU topology.

    Implements 2-phase communication:
    - Phase 1: Intra-GPU P2P exchange between tiles on same GPU
    - Phase 2: Inter-GPU all-to-all among same-parity tiles across GPUs

    This reduces communication overhead by exploiting fast intra-GPU links
    and parallelizing inter-GPU communication across tile groups.

    Args:
        input_tensor: Input tensor (bs, seq_len/P, num_heads, head_dim)
        scatter_idx: Dimension to scatter (default 2 for heads)
        gather_idx: Dimension to gather (default 1 for sequence)
        group: Process group for communication
        use_sync: Whether to synchronize after operations
        tiles_per_gpu: Number of tiles per GPU (default 2 for Aurora)
        tile_groups: Pre-created intra-GPU process groups (optional)
        cross_gpu_groups: Pre-created inter-GPU process groups (optional)

    Returns:
        Redistributed tensor (bs, seq_len, num_heads/P, head_dim)
    """
    # DEBUG: Print entry to hierarchical function
    if dist.is_initialized():
        rank = dist.get_rank(group) if group else dist.get_rank()
        if rank == 0:
            print(f"\n[SP_AURORA HIERARCHICAL] Function called!", flush=True)
            print(f"[SP_AURORA HIERARCHICAL] input_tensor.shape={input_tensor.shape}", flush=True)
            print(f"[SP_AURORA HIERARCHICAL] scatter_idx={scatter_idx}, gather_idx={gather_idx}", flush=True)
            print(f"[SP_AURORA HIERARCHICAL] tiles_per_gpu={tiles_per_gpu}", flush=True)

    assert input_tensor.dim() == 4, f"input must be 4D tensor, got {input_tensor.dim()}"

    # Handle single process case
    if not dist.is_initialized() or (group is None and dist.get_world_size() == 1):
        return input_tensor

    world_size = dist.get_world_size(group)
    if world_size == 1:
        return input_tensor

    rank = dist.get_rank(group) if group else dist.get_rank()

    # Only apply hierarchical decomposition for Aurora topology
    if world_size % tiles_per_gpu != 0:
        # Fallback to flat all-to-all for non-Aurora topologies
        if rank == 0:
            print(f"[SP_AURORA HIERARCHICAL] FALLBACK: world_size({world_size}) % tiles_per_gpu({tiles_per_gpu}) != 0", flush=True)
        from .all_to_all import all_to_all_4D
        return all_to_all_4D(input_tensor, scatter_idx, gather_idx, group, use_sync)

    # Aurora topology detection
    num_gpus = world_size // tiles_per_gpu
    gpu_id = rank // tiles_per_gpu
    tile_id = rank % tiles_per_gpu

    # Validate pre-created groups for hierarchical communication
    if cross_gpu_groups is None:
        raise RuntimeError(
            "Hierarchical all-to-all requires pre-initialized process groups. "
            f"Call setup_hierarchical_process_groups() before using hierarchical mode. "
            f"Got: cross_gpu_groups=None"
        )

    # Validate for forward path (scatter heads, gather sequence)
    if scatter_idx == 2 and gather_idx == 1:
        if rank == 0:
            print(f"[SP_AURORA HIERARCHICAL] Using hierarchical FORWARD path (scatter=2, gather=1)", flush=True)
            print(f"[SP_AURORA HIERARCHICAL] num_gpus={num_gpus}, gpu_id={gpu_id}, tile_id={tile_id}", flush=True)
        return _hierarchical_forward(
            input_tensor, world_size, rank, gpu_id, tile_id,
            num_gpus, tiles_per_gpu, group, tile_groups,
            cross_gpu_groups, use_sync
        )
    elif scatter_idx == 1 and gather_idx == 2:
        # Backward path - for now fallback to flat all-to-all
        # TODO: Implement hierarchical backward if needed
        if rank == 0:
            print(f"[SP_AURORA HIERARCHICAL] FALLBACK: Backward path (scatter=1, gather=2) uses flat all-to-all", flush=True)
        from .all_to_all import all_to_all_4D
        return all_to_all_4D(input_tensor, scatter_idx, gather_idx, group, use_sync)
    else:
        raise RuntimeError("scatter_idx must be 1 or 2 and gather_idx must be 1 or 2")


def _hierarchical_forward(
    input_tensor: torch.Tensor,
    world_size: int,
    rank: int,
    gpu_id: int,
    tile_id: int,
    num_gpus: int,
    tiles_per_gpu: int,
    group: Optional[dist.ProcessGroup],
    tile_groups: Optional[list],
    cross_gpu_groups: Optional[list],
    use_sync: bool,
) -> torch.Tensor:
    """
    Forward hierarchical all-to-all implementation.
    Input: (bs, seq_len/P, num_heads, head_dim)
    Output: (bs, seq_len, num_heads/P, head_dim)
    """
    bs, shard_seqlen, heads_full, head_dim = input_tensor.shape
    seq_total = shard_seqlen * world_size
    heads_per_rank = heads_full // world_size

    assert heads_full % world_size == 0, \
        f"num_heads {heads_full} must be divisible by world_size {world_size}"

    # ============================================================================
    # Phase 1: Intra-GPU P2P exchange (async for overlap potential)
    # ============================================================================
    profiler = get_global_profiler() if PROFILING_AVAILABLE else None
    verbose = os.environ.get('XDIT_HIERARCHICAL_VERBOSE', 'false').lower() in ['true', '1', 'yes']
    fine_grained_profiling = profiler and profiler._active

    # Use perf_counter for high-precision timing (nanosecond resolution)
    if fine_grained_profiling:
        phase1_start = time.perf_counter()

    peer_rank = rank ^ 1  # XOR to get peer tile on same GPU (0↔1, 2↔3, ...)
    peer_tile = 1 - tile_id  # 0→1, 1→0

    # Use fused kernel if available for 75-80% speedup
    if is_fused_kernel_enabled():
        if fine_grained_profiling:
            fused_start = time.perf_counter()

        keep, send, recv = _fused_phase1_prepare(
            input_tensor, world_size, tiles_per_gpu, tile_id, peer_tile
        )

        if fine_grained_profiling:
            fused_time = (time.perf_counter() - fused_start) * 1000
            profiler.record_all_to_all(
                input_shape=input_tensor.shape,
                output_shape=keep.shape,
                time_ms=fused_time,
                layer_name="hierarchical_phase1_fused_prepare",
                bytes_per_element=input_tensor.element_size(),
                process_group=group
            )
    else:
        # Original PyTorch path
        # Intel GPU: ensure contiguous memory
        if hasattr(torch, 'xpu') and input_tensor.is_xpu:
            if not input_tensor.is_contiguous():
                input_tensor = input_tensor.contiguous()

        # Reshape input to organize data by destination rank
        # [bs, seq/P, heads, dim] → [bs, seq/P, P, heads/P, dim] → [P, seq/P, bs, heads/P, dim]
        reshaped = input_tensor.reshape(bs, shard_seqlen, world_size, heads_per_rank, head_dim)
        transposed = reshaped.transpose(0, 2).contiguous()

        # Organize by destination GPU and tile
        # [P, seq/P, bs, heads/P, dim] → [num_gpus, tiles_per_gpu, seq/P, bs, heads/P, dim]
        per_gpu = transposed.reshape(
            num_gpus,
            tiles_per_gpu,
            shard_seqlen,
            bs,
            heads_per_rank,
            head_dim,
        )

        if fine_grained_profiling:
            extract_start = time.perf_counter()

        keep = per_gpu[:, tile_id].contiguous()      # [num_gpus, seq/P, bs, heads/P, dim]
        send = per_gpu[:, peer_tile].contiguous()    # [num_gpus, seq/P, bs, heads/P, dim]
        recv = torch.empty_like(send)

        if fine_grained_profiling:
            extract_time = (time.perf_counter() - extract_start) * 1000
            profiler.record_all_to_all(
                input_shape=send.shape,
                output_shape=recv.shape,
                time_ms=extract_time,
                layer_name="hierarchical_phase1_extract_data",
                bytes_per_element=send.element_size(),
                process_group=group
            )

    if verbose and rank == 0:
        print(f"[HIERARCHICAL PHASE1] Starting intra-GPU P2P (peer_rank={peer_rank})", flush=True)

    # Async P2P exchange with peer (avoid deadlock with ordered send/recv)
    # MULTI-NODE FIX: Use tile_groups for P2P instead of main group
    # oneCCL's isend/irecv doesn't support multi-node when group spans nodes
    # tile_groups are 2-member node-local groups, so P2P works
    my_tile_group = tile_groups[gpu_id] if tile_groups else group
    # NOTE: dist.isend/irecv expects GLOBAL rank even when using a group
    # peer_rank is already computed as rank ^ 1 (global rank of peer)

    if fine_grained_profiling:
        p2p_issue_start = time.perf_counter()

    if tile_id == 0:
        send_req = dist.isend(send, dst=peer_rank, group=my_tile_group)
        recv_req = dist.irecv(recv, src=peer_rank, group=my_tile_group)
    else:
        recv_req = dist.irecv(recv, src=peer_rank, group=my_tile_group)
        send_req = dist.isend(send, dst=peer_rank, group=my_tile_group)

    if fine_grained_profiling:
        p2p_issue_time = (time.perf_counter() - p2p_issue_start) * 1000
        p2p_wait_start = time.perf_counter()

    # Wait for completion
    send_req.wait()
    recv_req.wait()

    if fine_grained_profiling:
        p2p_wait_time = (time.perf_counter() - p2p_wait_start) * 1000
        sync_start = time.perf_counter()

    # Synchronize for Intel GPU
    if hasattr(torch, 'xpu') and input_tensor.device.type == 'xpu':
        torch.xpu.synchronize()

    if fine_grained_profiling:
        sync_time = (time.perf_counter() - sync_start) * 1000
        stack_start = time.perf_counter()

    # Stack to create [num_gpus, 2, seq/P, bs, heads/P, dim]
    if tile_id == 0:
        phase1_output = torch.stack((keep, recv), dim=1)
    else:
        phase1_output = torch.stack((recv, keep), dim=1)

    if fine_grained_profiling:
        stack_time = (time.perf_counter() - stack_start) * 1000
        phase1_time = (time.perf_counter() - phase1_start) * 1000

        # Record total phase1 time
        profiler.record_all_to_all(
            input_shape=send.shape,
            output_shape=recv.shape,
            time_ms=phase1_time,
            layer_name="hierarchical_phase1_intra_gpu_p2p",
            bytes_per_element=send.element_size(),
            process_group=group
        )
        # Note: extract_time profiling is now in the fused/non-fused branches above
        profiler.record_all_to_all(
            input_shape=send.shape,
            output_shape=recv.shape,
            time_ms=p2p_issue_time,
            layer_name="hierarchical_phase1_p2p_issue",
            bytes_per_element=send.element_size(),
            process_group=group
        )
        profiler.record_all_to_all(
            input_shape=send.shape,
            output_shape=recv.shape,
            time_ms=p2p_wait_time,
            layer_name="hierarchical_phase1_p2p_wait",
            bytes_per_element=send.element_size(),
            process_group=group
        )
        profiler.record_all_to_all(
            input_shape=send.shape,
            output_shape=recv.shape,
            time_ms=sync_time,
            layer_name="hierarchical_phase1_xpu_sync",
            bytes_per_element=send.element_size(),
            process_group=group
        )
        profiler.record_all_to_all(
            input_shape=send.shape,
            output_shape=recv.shape,
            time_ms=stack_time,
            layer_name="hierarchical_phase1_stack",
            bytes_per_element=send.element_size(),
            process_group=group
        )

    # ============================================================================
    # Phase 2: Inter-GPU all-to-all among same-parity tiles
    # ============================================================================
    if fine_grained_profiling:
        phase2_start = time.perf_counter()

    if verbose and rank == 0:
        print(f"[HIERARCHICAL PHASE2] Starting inter-GPU all-to-all", flush=True)

    # Use pre-created cross-GPU groups (REQUIRED)
    my_cross_gpu_group = cross_gpu_groups[tile_id]

    # Prepare tensors
    if fine_grained_profiling:
        phase2_prep_start = time.perf_counter()

    send_phase2 = phase1_output.contiguous()
    recv_phase2 = torch.empty_like(send_phase2)

    if fine_grained_profiling:
        phase2_prep_time = (time.perf_counter() - phase2_prep_start) * 1000
        phase2_comm_start = time.perf_counter()

    # All-to-all within cross-GPU group
    dist.all_to_all_single(recv_phase2, send_phase2, group=my_cross_gpu_group)

    if fine_grained_profiling:
        phase2_comm_time = (time.perf_counter() - phase2_comm_start) * 1000
        phase2_sync_start = time.perf_counter()

    # Synchronize for Intel GPU
    if hasattr(torch, 'xpu') and input_tensor.device.type == 'xpu':
        torch.xpu.synchronize()
    elif use_sync and input_tensor.device.type == 'cuda':
        torch.cuda.synchronize()

    if fine_grained_profiling:
        phase2_sync_time = (time.perf_counter() - phase2_sync_start) * 1000
        phase2_time = (time.perf_counter() - phase2_start) * 1000

        # Record total phase2 time
        profiler.record_all_to_all(
            input_shape=send_phase2.shape,
            output_shape=recv_phase2.shape,
            time_ms=phase2_time,
            layer_name="hierarchical_phase2_inter_gpu_alltoall",
            bytes_per_element=send_phase2.element_size(),
            process_group=my_cross_gpu_group
        )
        # Record fine-grained breakdown
        profiler.record_all_to_all(
            input_shape=send_phase2.shape,
            output_shape=recv_phase2.shape,
            time_ms=phase2_prep_time,
            layer_name="hierarchical_phase2_prep",
            bytes_per_element=send_phase2.element_size(),
            process_group=my_cross_gpu_group
        )
        profiler.record_all_to_all(
            input_shape=send_phase2.shape,
            output_shape=recv_phase2.shape,
            time_ms=phase2_comm_time,
            layer_name="hierarchical_phase2_alltoall_comm",
            bytes_per_element=send_phase2.element_size(),
            process_group=my_cross_gpu_group
        )
        profiler.record_all_to_all(
            input_shape=send_phase2.shape,
            output_shape=recv_phase2.shape,
            time_ms=phase2_sync_time,
            layer_name="hierarchical_phase2_xpu_sync",
            bytes_per_element=send_phase2.element_size(),
            process_group=my_cross_gpu_group
        )

    # ============================================================================
    # Phase 3: Reconstruct output (OPTIMIZED - direct reshape)
    # ============================================================================
    if fine_grained_profiling:
        phase3_start = time.perf_counter()

    # OPTIMIZED: Direct reshape instead of loop
    # recv_phase2 shape: [num_gpus, 2, shard_seqlen, bs, heads_per_rank, head_dim]
    # Row-major memory order: [gpu0_tile0, gpu0_tile1, gpu1_tile0, ...] = [rank0, rank1, rank2, ...]
    # This is exactly the order we need, so loop is redundant
    if not recv_phase2.is_contiguous():
        recv_phase2 = recv_phase2.contiguous()
    output = recv_phase2.reshape(seq_total, bs, heads_per_rank, head_dim)
    output = output.transpose(0, 1).contiguous()

    if fine_grained_profiling:
        phase3_time = (time.perf_counter() - phase3_start) * 1000
        profiler.record_all_to_all(
            input_shape=recv_phase2.shape,
            output_shape=output.shape,
            time_ms=phase3_time,
            layer_name="hierarchical_phase3_reconstruct",
            bytes_per_element=output.element_size(),
            process_group=group
        )

    return output


# Hierarchical autograd function wrapper (optional for future training support)
class HierarchicalSeqAllToAll4D(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        group: dist.ProcessGroup,
        input: torch.Tensor,
        scatter_idx: int,
        gather_idx: int,
        use_sync: bool = True,
        tiles_per_gpu: int = 2,
        tile_groups: Optional[list] = None,
        cross_gpu_groups: Optional[list] = None,
    ) -> torch.Tensor:
        ctx.group = group
        ctx.scatter_idx = scatter_idx
        ctx.gather_idx = gather_idx
        ctx.use_sync = use_sync
        ctx.tiles_per_gpu = tiles_per_gpu

        # For inference, disable gradient computation
        with torch.no_grad():
            return hierarchical_ulysses_alltoall_4D(
                input, scatter_idx, gather_idx, group, use_sync,
                tiles_per_gpu, tile_groups, cross_gpu_groups
            )

    @staticmethod
    def backward(ctx, *grad_output):
        # For inference only, we can skip backward pass
        raise RuntimeError("Backward pass not implemented for inference-only mode")
