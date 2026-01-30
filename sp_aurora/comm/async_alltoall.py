# Copyright (c) Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Async All-to-All wrapper for computation-communication overlap

import torch
import torch.distributed as dist
from typing import Optional, Callable, Tuple, Any
from concurrent.futures import ThreadPoolExecutor, Future
import time
import atexit


# Module-level thread pool for async P2P (reused to avoid thread creation overhead)
_P2P_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _get_p2p_executor() -> ThreadPoolExecutor:
    """Get or create the global thread pool for async P2P operations."""
    global _P2P_EXECUTOR
    if _P2P_EXECUTOR is None:
        _P2P_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="AsyncP2P")
    return _P2P_EXECUTOR


def _shutdown_p2p_executor():
    """Shutdown the global thread pool to avoid semaphore leaks."""
    global _P2P_EXECUTOR
    if _P2P_EXECUTOR is not None:
        _P2P_EXECUTOR.shutdown(wait=False)
        _P2P_EXECUTOR = None


# Register cleanup at exit to avoid semaphore leaks
atexit.register(_shutdown_p2p_executor)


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


class AsyncHierarchicalAllToAll:
    """
    Async wrapper for hierarchical all-to-all that enables computation overlap.

    This class manages a two-phase hierarchical all-to-all communication pattern
    while allowing user computation to overlap with Phase 1 (intra-GPU P2P).

    Usage:
        # Create async all-to-all handler
        async_a2a = AsyncHierarchicalAllToAll(input_tensor, ...)

        # Start Phase 1 (returns immediately)
        async_a2a.start_phase1()

        # Compute while Phase 1 is in flight (overlap!)
        qkv_output = compute_qkv_projection(local_data)  # User computation
        norm_output = apply_layer_norm(qkv_output)        # More computation

        # Wait for Phase 1, execute Phase 2, get result
        output = async_a2a.wait_and_complete()
    """

    def __init__(
        self,
        input_tensor: torch.Tensor,
        scatter_idx: int = 2,
        gather_idx: int = 1,
        group: Optional[dist.ProcessGroup] = None,
        use_sync: bool = True,
        tiles_per_gpu: int = 2,
        tile_groups: Optional[list] = None,
        cross_gpu_groups: Optional[list] = None,
    ):
        """
        Initialize async hierarchical all-to-all.

        Args:
            input_tensor: Input tensor (bs, seq_len/P, num_heads, head_dim)
            scatter_idx: Dimension to scatter (default 2 for heads)
            gather_idx: Dimension to gather (default 1 for sequence)
            group: Process group for communication
            use_sync: Whether to synchronize after operations
            tiles_per_gpu: Number of tiles per GPU (default 2)
            tile_groups: Pre-created intra-GPU process groups
            cross_gpu_groups: Pre-created inter-GPU process groups
        """
        assert input_tensor.dim() == 4, f"input must be 4D tensor"

        self.input_tensor = input_tensor
        self.scatter_idx = scatter_idx
        self.gather_idx = gather_idx
        self.group = group
        self.use_sync = use_sync
        self.tiles_per_gpu = tiles_per_gpu
        self.tile_groups = tile_groups
        self.cross_gpu_groups = cross_gpu_groups

        # State management
        self.phase1_started = False
        self.phase1_completed = False
        self.phase2_completed = False

        # Communication buffers
        self.recv_buffer = None
        self.phase1_output = None

        # Topology info
        if not dist.is_initialized() or (group is None and dist.get_world_size() == 1):
            self.world_size = 1
            self.rank = 0
        else:
            self.world_size = dist.get_world_size(group)
            self.rank = dist.get_rank(group) if group else dist.get_rank()

        # Validate topology
        if self.world_size % tiles_per_gpu != 0:
            self.is_aurora_topology = False
        else:
            self.is_aurora_topology = True
            self.num_gpus = self.world_size // tiles_per_gpu
            self.gpu_id = self.rank // tiles_per_gpu
            self.tile_id = self.rank % tiles_per_gpu

        # Profiling
        self.profiler = get_global_profiler() if PROFILING_AVAILABLE else None

        # Async P2P state
        self.p2p_future: Optional[Future] = None

    def _prepare_and_p2p(self) -> None:
        """
        Execute tensor preparation and P2P operations in background thread.

        This moves ALL blocking operations to the background thread:
        - Tensor reshape/transpose/contiguous
        - Buffer allocation
        - P2P isend/irecv and wait
        """
        bs, shard_seqlen, heads_full, head_dim = self.input_tensor.shape
        heads_per_rank = heads_full // self.world_size

        # Reshape and organize by destination (this is the blocking part!)
        reshaped = self.input_tensor.reshape(
            bs, shard_seqlen, self.world_size, heads_per_rank, head_dim
        )
        transposed = reshaped.transpose(0, 2).contiguous()

        # Organize by destination GPU and tile
        per_gpu = transposed.reshape(
            self.num_gpus, self.tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim
        )

        # Extract data for my tile and peer tile
        peer_rank = self.rank ^ 1  # XOR to get peer tile
        peer_tile = 1 - self.tile_id

        self.keep_buffer = per_gpu[:, self.tile_id].contiguous()
        send = per_gpu[:, peer_tile].contiguous()
        self.recv_buffer = torch.empty_like(send)

        # Execute P2P (blocking)
        if self.tile_id == 0:
            req_s = dist.isend(send, dst=peer_rank, group=self.group)
            req_r = dist.irecv(self.recv_buffer, src=peer_rank, group=self.group)
        else:
            req_r = dist.irecv(self.recv_buffer, src=peer_rank, group=self.group)
            req_s = dist.isend(send, dst=peer_rank, group=self.group)
        req_s.wait()
        req_r.wait()

    def start_phase1(self) -> None:
        """
        Start Phase 1 (intra-GPU P2P) asynchronously.

        This submits all preparation + P2P to a background thread and returns
        immediately, allowing computation to overlap with communication.
        """
        if self.phase1_started:
            raise RuntimeError("Phase 1 already started")

        # Handle non-Aurora topology - skip async operations
        if not self.is_aurora_topology or self.world_size == 1:
            self.phase1_started = True
            self.phase1_completed = True
            return

        # Only forward path supported for now
        if not (self.scatter_idx == 2 and self.gather_idx == 1):
            raise NotImplementedError("Only forward path (scatter=2, gather=1) supported")

        if self.profiler and self.profiler._active:
            self.phase1_start_time = time.time()

        # Submit entire preparation + P2P to background thread (returns immediately!)
        executor = _get_p2p_executor()
        self.p2p_future = executor.submit(self._prepare_and_p2p)

        self.phase1_started = True

    def wait_phase1(self) -> None:
        """
        Wait for Phase 1 to complete.

        Call this after computation overlap is done, before starting Phase 2.
        """
        if not self.phase1_started:
            raise RuntimeError("Phase 1 not started yet")

        if self.phase1_completed:
            return  # Already completed

        # Non-Aurora topology - nothing to wait for
        if not self.is_aurora_topology or self.world_size == 1:
            self.phase1_completed = True
            return

        # Wait for background thread to complete P2P operations
        if self.p2p_future is not None:
            self.p2p_future.result()  # blocks until P2P completes
            self.p2p_future = None

        # Synchronize for Intel GPU
        if hasattr(torch, 'xpu') and self.input_tensor.device.type == 'xpu':
            torch.xpu.synchronize()

        # Stack results
        if self.tile_id == 0:
            self.phase1_output = torch.stack((self.keep_buffer, self.recv_buffer), dim=1)
        else:
            self.phase1_output = torch.stack((self.recv_buffer, self.keep_buffer), dim=1)

        if self.profiler and self.profiler._active:
            phase1_time = (time.time() - self.phase1_start_time) * 1000
            self.profiler.record_all_to_all(
                input_shape=self.keep_buffer.shape,
                output_shape=self.recv_buffer.shape,
                time_ms=phase1_time,
                layer_name="async_hierarchical_phase1_p2p",
                bytes_per_element=self.keep_buffer.element_size(),
                process_group=self.group
            )

        self.phase1_completed = True

    def execute_phase2(self, debug_timing: bool = False) -> torch.Tensor:
        """
        Execute Phase 2 (inter-GPU all-to-all) and return final result.

        This must be called after wait_phase1() completes.

        Args:
            debug_timing: If True, print detailed timing for each step (for debugging)
        """
        if not self.phase1_completed:
            raise RuntimeError("Phase 1 must complete before Phase 2")

        if self.phase2_completed:
            raise RuntimeError("Phase 2 already completed")

        # Non-Aurora topology - return input as-is
        if not self.is_aurora_topology or self.world_size == 1:
            self.phase2_completed = True
            return self.input_tensor

        # Debug timing helper
        _t0 = time.time()
        def _log_timing(step_name, t_start):
            if debug_timing and self.rank == 0:
                elapsed = (time.time() - t_start) * 1000
                print(f"[Phase2 DEBUG] {step_name}: {elapsed:.3f} ms")
            return time.time()

        if self.profiler and self.profiler._active:
            phase2_start = time.time()

        bs, shard_seqlen, heads_full, head_dim = self.input_tensor.shape
        seq_total = shard_seqlen * self.world_size
        heads_per_rank = heads_full // self.world_size

        _t1 = _log_timing("setup", _t0)

        # Create or use cross-GPU group
        if self.cross_gpu_groups is None:
            if debug_timing and self.rank == 0:
                print(f"[Phase2 DEBUG] WARNING: Creating new cross_gpu_group (slow!)")
            cross_ranks = [i * self.tiles_per_gpu + self.tile_id for i in range(self.num_gpus)]
            my_cross_gpu_group = dist.new_group(ranks=cross_ranks)
        else:
            my_cross_gpu_group = self.cross_gpu_groups[self.tile_id]

        _t2 = _log_timing("get_group", _t1)

        # All-to-all
        send_phase2 = self.phase1_output.contiguous()
        _t3 = _log_timing("contiguous", _t2)

        recv_phase2 = torch.empty_like(send_phase2)
        _t4 = _log_timing("empty_like", _t3)

        dist.all_to_all_single(recv_phase2, send_phase2, group=my_cross_gpu_group)
        _t5 = _log_timing("all_to_all_single", _t4)

        # Synchronize
        if hasattr(torch, 'xpu') and self.input_tensor.device.type == 'xpu':
            torch.xpu.synchronize()
        elif self.use_sync and self.input_tensor.device.type == 'cuda':
            torch.cuda.synchronize()
        _t6 = _log_timing("synchronize", _t5)

        if self.profiler and self.profiler._active:
            phase2_time = (time.time() - phase2_start) * 1000
            self.profiler.record_all_to_all(
                input_shape=send_phase2.shape,
                output_shape=recv_phase2.shape,
                time_ms=phase2_time,
                layer_name="async_hierarchical_phase2_alltoall",
                bytes_per_element=send_phase2.element_size(),
                process_group=my_cross_gpu_group
            )

        # Reconstruct output
        output_rank_space = torch.empty(
            self.world_size, shard_seqlen, bs, heads_per_rank, head_dim,
            dtype=self.input_tensor.dtype, device=self.input_tensor.device
        )
        _t7 = _log_timing("alloc_output", _t6)

        for src_gpu in range(self.num_gpus):
            base_rank = src_gpu * self.tiles_per_gpu
            output_rank_space[base_rank] = recv_phase2[src_gpu, 0]
            output_rank_space[base_rank + 1] = recv_phase2[src_gpu, 1]
        _t8 = _log_timing("reconstruct_loop", _t7)

        # Final reshape
        output = output_rank_space.reshape(seq_total, bs, heads_per_rank, head_dim)
        output = output.transpose(0, 1).contiguous()
        _t9 = _log_timing("final_reshape", _t8)

        if debug_timing and self.rank == 0:
            total = (time.time() - _t0) * 1000
            print(f"[Phase2 DEBUG] TOTAL: {total:.3f} ms")

        self.phase2_completed = True
        return output

    def wait_and_complete(self) -> torch.Tensor:
        """
        Wait for Phase 1 and execute Phase 2.

        Convenience method that combines wait_phase1() and execute_phase2().
        """
        self.wait_phase1()
        return self.execute_phase2()

    def with_computation_overlap(
        self,
        computation_fn: Callable[[Any], Any],
        *args,
        **kwargs
    ) -> Tuple[torch.Tensor, Any]:
        """
        Execute computation function while Phase 1 is in flight.

        Args:
            computation_fn: Function to call during Phase 1
            *args, **kwargs: Arguments to pass to computation_fn

        Returns:
            Tuple of (all_to_all_output, computation_result)

        Example:
            def compute_qkv(hidden_states):
                q = to_q(hidden_states)
                k = to_k(hidden_states)
                v = to_v(hidden_states)
                return q, k, v

            output, (q, k, v) = async_a2a.with_computation_overlap(
                compute_qkv, hidden_states
            )
        """
        if not self.phase1_started:
            raise RuntimeError("Phase 1 not started. Call start_phase1() first.")

        # Execute computation while Phase 1 is in flight
        computation_result = computation_fn(*args, **kwargs)

        # Wait and complete
        output = self.wait_and_complete()

        return output, computation_result
