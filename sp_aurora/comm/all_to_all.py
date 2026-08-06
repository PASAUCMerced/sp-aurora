# Copyright (c) Microsoft Corporation and Jiarui Fang
# SPDX-License-Identifier: Apache-2.0
# Adapted for Intel GPU support

import torch
from typing import Any, Tuple, Optional
from torch import Tensor
import torch.distributed as dist
import time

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

# Debug counter for flat all-to-all calls
_FLAT_ALLTOALL_CALL_COUNT = 0
_FLAT_ALLTOALL_TRACEBACK_PRINTED = False


def all_to_all_4D(
    input: torch.Tensor, scatter_idx: int = 2, gather_idx: int = 1, group=None, use_sync: bool = False
) -> torch.Tensor:
    """
    All-to-all communication for 4D tensors with Intel GPU support.

    Args:
        input: Input tensor with shape (bs, seq_len, num_heads, head_dim)
        scatter_idx: Dimension to scatter (split) across processes
        gather_idx: Dimension to gather (concatenate) across processes
        group: Process group for communication
        use_sync: Whether to synchronize after all-to-all

    Returns:
        Redistributed tensor
    """
    import os

    # Check if hierarchical mode should be used
    use_hierarchical = os.environ.get('XDIT_USE_HIERARCHICAL_ALLTOALL', 'false').lower() in ['true', '1', 'yes']

    if use_hierarchical and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size(group) if group else dist.get_world_size()

        # Check if topology is suitable for hierarchical (world_size divisible by tiles_per_gpu)
        tiles_per_gpu = 2
        if world_size % tiles_per_gpu == 0 and scatter_idx == 2 and gather_idx == 1:
            # Forward path - use hierarchical
            try:
                from .hierarchical_alltoall import hierarchical_ulysses_alltoall_4D
                from sp_aurora.globals import (
                    get_tile_groups,
                    get_cross_gpu_groups,
                    setup_hierarchical_process_groups,
                    is_hierarchical_initialized
                )

                # Setup hierarchical process groups if not already done
                if not is_hierarchical_initialized():
                    setup_hierarchical_process_groups(
                        tiles_per_gpu=tiles_per_gpu,
                        process_group=group,
                    )

                tile_groups = get_tile_groups()
                cross_gpu_groups = get_cross_gpu_groups()

                return hierarchical_ulysses_alltoall_4D(
                    input, scatter_idx=scatter_idx, gather_idx=gather_idx,
                    group=group, use_sync=use_sync, tiles_per_gpu=tiles_per_gpu,
                    tile_groups=tile_groups, cross_gpu_groups=cross_gpu_groups
                )
            except Exception as e:
                # Log exception and fall through to flat implementation
                import traceback
                if rank == 0:
                    print(f"[HIERARCHICAL EXCEPTION] Falling back to flat due to: {e}", flush=True)
                    traceback.print_exc()
                pass

    # FLAT MODE (default or fallback)
    global _FLAT_ALLTOALL_CALL_COUNT, _FLAT_ALLTOALL_TRACEBACK_PRINTED
    _FLAT_ALLTOALL_CALL_COUNT += 1

    assert input.dim() == 4, f"input must be 4D tensor, got {input.dim()} and shape {input.shape}"

    # Handle single process case
    if not dist.is_initialized():
        return input

    # Handle None group (single-member group that was skipped to avoid CCL deadlock)
    if group is None:
        # Single-member groups are no-ops - return input unchanged
        return input

    seq_world_size = dist.get_world_size(group)
    if seq_world_size == 1:
        return input

    # Note: Warmup attempts with barrier cause deadlocks on CCL backend
    # The real solution is to not use all_to_all_single which uses P2P operations

    # Intel GPU: Skip all-to-all entirely due to driver issues
    # if hasattr(torch, 'xpu') and input.is_xpu:
        # if dist.get_rank() == 0:
            # print(f"[Intel GPU] WARNING: Bypassing all_to_all_4D due to driver limitations. Sequence parallelism disabled.")
        # return input

    # Ensure tensor is on appropriate device (Intel GPU support)
    if IPEX_AVAILABLE and hasattr(torch, 'xpu') and torch.xpu.is_available():
        if input.device.type != 'xpu':
            input = input.to('xpu')
    
    if scatter_idx == 2 and gather_idx == 1:
        # Forward: (bs, seq_len/P, num_heads, head_dim) -> (bs, seq_len, num_heads/P, head_dim)
        bs, shard_seqlen, hc, hs = input.shape
        seqlen = shard_seqlen * seq_world_size
        shard_hc = hc // seq_world_size

        # Setup fine-grained profiling (consistent with hierarchical mode)
        profiler = get_global_profiler() if PROFILING_AVAILABLE else None
        fine_grained = profiler and profiler._active

        # Intel GPU safety checks
        if hasattr(torch, 'xpu') and input.is_xpu:
            # Validate dimensions
            assert hc % seq_world_size == 0, f"num_heads {hc} must be divisible by world_size {seq_world_size}"
            # Check for potential overflow
            total_elements = bs * seqlen * shard_hc * hs
            if total_elements > 2**31 - 1:
                raise RuntimeError(f"Tensor too large for Intel GPU: {total_elements} elements")

        # ========== Fine-grained profiling: Input preparation ==========
        t0 = time.perf_counter() if fine_grained else None

        # Force contiguous before complex operations
        if not input.is_contiguous():
            input = input.contiguous()

        t1 = time.perf_counter() if fine_grained else None

        # Reshape to prepare for all-to-all
        # (bs, seq_len/P, hc, hs) -> (bs, seq_len/P, P, hc/P, hs) -> (P, seq_len/P, bs, hc/P, hs)
        try:
            # Step 1: Reshape with validation
            input_reshaped = input.reshape(bs, shard_seqlen, seq_world_size, shard_hc, hs)

            t2 = time.perf_counter() if fine_grained else None

            # Step 2: Transpose with explicit contiguous
            input_t = input_reshaped.transpose(0, 2).contiguous()

            t3 = time.perf_counter() if fine_grained else None

        except RuntimeError as e:
            raise RuntimeError(
                f"Failed to reshape in all_to_all_4D forward. "
                f"Input shape: {input.shape}, Target reshape: ({bs}, {shard_seqlen}, {seq_world_size}, {shard_hc}, {hs}). "
                f"Error: {str(e)}"
            )

        output = torch.empty_like(input_t)

        t4 = time.perf_counter() if fine_grained else None

        # Perform all-to-all
        if seq_world_size > 1:
            # For CCL backend on Intel GPU, use dist.all_to_all with tensor lists instead of all_to_all_single
            # all_to_all_single uses P2P operations that aren't initialized, but all_to_all uses collectives
            if hasattr(torch, 'xpu') and input.device.type == 'xpu':
                # Use dist.all_to_all with tensor lists (collective operations instead of P2P)
                input_list = list(torch.chunk(input_t, seq_world_size, dim=0))
                output_list = [torch.empty_like(input_list[0]) for _ in range(seq_world_size)]
                dist.all_to_all(output_list, input_list, group=group)
                output = torch.cat(output_list, dim=0)
            else:
                dist.all_to_all_single(output, input_t, group=group)

            t5 = time.perf_counter() if fine_grained else None

            # Intel GPU: Always sync after all-to-all to ensure completion
            if hasattr(torch, 'xpu') and input.device.type == 'xpu':
                torch.xpu.synchronize()
            elif use_sync and input.device.type == 'cuda':
                torch.cuda.synchronize()

            t6 = time.perf_counter() if fine_grained else None

        else:
            output = input_t
            t5 = time.perf_counter() if fine_grained else None
            t6 = t5  # No sync needed for single rank

        # Reshape back to desired output shape
        try:
            # Step 1: First reshape
            output_reshaped = output.reshape(seqlen, bs, shard_hc, hs)

            t7 = time.perf_counter() if fine_grained else None

            # Step 2: Transpose and make contiguous
            output_transposed = output_reshaped.transpose(0, 1).contiguous()

            # Step 3: Final reshape
            output_final = output_transposed.reshape(bs, seqlen, shard_hc, hs)

            t8 = time.perf_counter() if fine_grained else None

            # ========== Record fine-grained profiling data ==========
            if fine_grained:
                a2a_input_shape = input_t.shape
                a2a_output_shape = output.shape
                bytes_per_elem = input_t.element_size()

                # Record each phase separately (consistent with hierarchical mode)
                profiler.record_all_to_all(
                    input_shape=input.shape,
                    output_shape=input.shape,
                    time_ms=(t1 - t0) * 1000,
                    layer_name="flat_fwd_input_contiguous",
                    bytes_per_element=bytes_per_elem,
                    process_group=group
                )
                profiler.record_all_to_all(
                    input_shape=input.shape,
                    output_shape=input_reshaped.shape,
                    time_ms=(t2 - t1) * 1000,
                    layer_name="flat_fwd_input_reshape",
                    bytes_per_element=bytes_per_elem,
                    process_group=group
                )
                profiler.record_all_to_all(
                    input_shape=input_reshaped.shape,
                    output_shape=input_t.shape,
                    time_ms=(t3 - t2) * 1000,
                    layer_name="flat_fwd_input_transpose",
                    bytes_per_element=bytes_per_elem,
                    process_group=group
                )
                profiler.record_all_to_all(
                    input_shape=input_t.shape,
                    output_shape=output.shape,
                    time_ms=(t4 - t3) * 1000,
                    layer_name="flat_fwd_alloc_output",
                    bytes_per_element=bytes_per_elem,
                    process_group=group
                )
                profiler.record_all_to_all(
                    input_shape=a2a_input_shape,
                    output_shape=a2a_output_shape,
                    time_ms=(t5 - t4) * 1000,
                    layer_name="flat_fwd_all_to_all_comm",  # Real communication
                    bytes_per_element=bytes_per_elem,
                    process_group=group
                )
                profiler.record_all_to_all(
                    input_shape=a2a_output_shape,
                    output_shape=a2a_output_shape,
                    time_ms=(t6 - t5) * 1000,
                    layer_name="flat_fwd_xpu_sync",
                    bytes_per_element=bytes_per_elem,
                    process_group=group
                )
                profiler.record_all_to_all(
                    input_shape=output.shape,
                    output_shape=output_reshaped.shape,
                    time_ms=(t7 - t6) * 1000,
                    layer_name="flat_fwd_output_reshape",
                    bytes_per_element=bytes_per_elem,
                    process_group=group
                )
                profiler.record_all_to_all(
                    input_shape=output_reshaped.shape,
                    output_shape=output_final.shape,
                    time_ms=(t8 - t7) * 1000,
                    layer_name="flat_fwd_output_transpose",
                    bytes_per_element=bytes_per_elem,
                    process_group=group
                )
                # Also record total time for convenience
                profiler.record_all_to_all(
                    input_shape=input.shape,
                    output_shape=output_final.shape,
                    time_ms=(t8 - t0) * 1000,
                    layer_name="flat_fwd_total",
                    bytes_per_element=bytes_per_elem,
                    process_group=group
                )

            return output_final

        except RuntimeError as e:
            raise RuntimeError(
                f"Failed to reshape output in all_to_all_4D forward. "
                f"Output shape: {output.shape}, Target: ({seqlen}, {bs}, {shard_hc}, {hs}). "
                f"Error: {str(e)}"
            )
        
    elif scatter_idx == 1 and gather_idx == 2:
        # Backward: (bs, seq_len, num_heads/P, head_dim) -> (bs, seq_len/P, num_heads, head_dim)
        bs, seqlen, shard_hc, hs = input.shape
        hc = shard_hc * seq_world_size
        shard_seqlen = seqlen // seq_world_size
        
        # Reshape for all-to-all
        # (bs, seqlen, hc/P, hs) -> (bs, P, seq_len/P, hc/P, hs) -> (hc/P, P, seq_len/P, bs, hs) -> (P, hc/P, seq_len/P, bs, hs)
        input_t = (
            input.reshape(bs, seq_world_size, shard_seqlen, shard_hc, hs)
            .transpose(0, 3)
            .transpose(0, 1)
            .contiguous()
            .reshape(seq_world_size, shard_hc, shard_seqlen, bs, hs)
        )
        
        output = torch.empty_like(input_t)
        # Perform all-to-all
        if seq_world_size > 1:
            # Profile the all-to-all operation
            profiler = get_global_profiler() if PROFILING_AVAILABLE else None
            if profiler and profiler._active:
                # Record input/output shapes for profiling
                a2a_input_shape = input_t.shape
                a2a_output_shape = output.shape

                # Time the all-to-all operation
                start_time = time.time()

            # For CCL backend on Intel GPU, use dist.all_to_all with tensor lists
            # all_to_all_single uses P2P operations that may not work correctly
            if hasattr(torch, 'xpu') and input.device.type == 'xpu':
                # Use dist.all_to_all with tensor lists (collective operations instead of P2P)
                input_list = list(torch.chunk(input_t, seq_world_size, dim=0))
                output_list = [torch.empty_like(input_list[0]) for _ in range(seq_world_size)]
                dist.all_to_all(output_list, input_list, group=group)
                output = torch.cat(output_list, dim=0)
            else:
                dist.all_to_all_single(output, input_t, group=group)

            # Intel GPU: Always sync after all-to-all to ensure completion
            if hasattr(torch, 'xpu') and input.device.type == 'xpu':
                torch.xpu.synchronize()
            elif use_sync and input.device.type == 'cuda':
                torch.cuda.synchronize()

            # Record profiling data
            if profiler and profiler._active:
                end_time = time.time()
                time_ms = (end_time - start_time) * 1000
                profiler.record_all_to_all(
                    input_shape=a2a_input_shape,
                    output_shape=a2a_output_shape,
                    time_ms=time_ms,
                    layer_name=f"all_to_all_4D_backward_scatter{scatter_idx}_gather{gather_idx}",
                    bytes_per_element=input_t.element_size(),
                    process_group=group
                )
        else:
            output = input_t
        
        # Reshape back
        output = output.reshape(hc, shard_seqlen, bs, hs)
        # (hc, seq_len/N, bs, hs) -> (bs, seq_len/N, hc, hs)
        output = output.transpose(0, 2).contiguous().reshape(bs, shard_seqlen, hc, hs)
        
        return output
    else:
        raise RuntimeError("scatter_idx must be 1 or 2 and gather_idx must be 1 or 2")


class SeqAllToAll4D(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        input: Tensor,
        scatter_idx: int,
        gather_idx: int,
        use_sync: bool = False,
    ) -> Tensor:
        ctx.group = group
        ctx.scatter_idx = scatter_idx
        ctx.gather_idx = gather_idx
        ctx.use_sync = use_sync
        
        # For inference, disable gradient computation
        with torch.no_grad():
            return all_to_all_4D(input, scatter_idx, gather_idx, group=group, use_sync=use_sync)

    @staticmethod
    def backward(ctx: Any, *grad_output: Tensor) -> Tuple[None, Tensor, None, None, None]:
        # For inference only, we can skip backward pass
        raise RuntimeError("Backward pass not implemented for inference-only mode")


def seq_all_to_all_4d_inference(
    group: dist.ProcessGroup,
    input: Tensor,
    scatter_idx: int,
    gather_idx: int,
    use_sync: bool = True,  # Default to True for Intel GPU safety
) -> Tensor:
    """
    Inference-only version of SeqAllToAll4D that avoids autograd overhead.
    This is safer for Intel GPU as it ensures no gradient tracking.
    """
    with torch.no_grad():
        # Intel GPU: Detach and clone to ensure clean memory layout
        if hasattr(torch, 'xpu') and input.is_xpu:
            use_sync = True
            # Detach from any computation graph and ensure contiguous memory
            input = input.detach().contiguous()
        return all_to_all_4D(input, scatter_idx, gather_idx, group=group, use_sync=use_sync)


def all_to_all_5D(
    input: torch.Tensor, scatter_idx: int = 3, gather_idx: int = 1, group=None, use_sync: bool = False
) -> torch.Tensor:
    """
    All-to-all for QKV packed tensors (5D)
    forward (bs, seqlen/N, 3, hc, hs) -> (bs, seqlen, 3, hc/N, hs)
    
    Args:
        input: Input tensor with shape (bs, seq_len/N, 3, num_heads, head_dim)
        scatter_idx: Dimension to scatter (default 3 for heads)
        gather_idx: Dimension to gather (default 1 for sequence)
        group: Process group for communication
        use_sync: Whether to synchronize after all-to-all
        
    Returns:
        Redistributed tensor
    """
    assert input.dim() == 5, f"input must be 5D tensor, got {input.dim()} and shape {input.shape}"
    
    # Handle single process case
    if not dist.is_initialized() or (group is None and dist.get_world_size() == 1):
        return input
        
    seq_world_size = dist.get_world_size(group)
    if seq_world_size == 1:
        return input
    
    # Intel GPU: Skip all-to-all entirely due to driver issues
    # if hasattr(torch, 'xpu') and input.is_xpu:
        # if dist.get_rank() == 0:
            # print(f"[Intel GPU] WARNING: Bypassing all_to_all_5D due to driver limitations. Sequence parallelism disabled.")
        # return input
    
    # Ensure tensor is on appropriate device (Intel GPU support)
    if IPEX_AVAILABLE and hasattr(torch, 'xpu') and torch.xpu.is_available():
        if input.device.type != 'xpu':
            input = input.to('xpu')
    
    if scatter_idx == 3 and gather_idx == 1:
        # Forward: (bs, seqlen/P, 3, hc, hs) -> (bs, seqlen, 3, hc/P, hs)
        bs, shard_seqlen, t_cnt, hc, hs = input.shape
        assert t_cnt == 3
        seqlen = shard_seqlen * seq_world_size
        shard_hc = hc // seq_world_size
        
        # Reshape for all-to-all
        # (bs, seqlen/P, 3, hc, hs) -> (bs, seq_len/P, 3, P, hc/P, hs) -> (P, seq_len/P, 3, bs, hc/P, hs)
        input_t = (
            input.reshape(bs, shard_seqlen, 3, seq_world_size, shard_hc, hs)
            .transpose(0, 3)
            .contiguous()
        )
        
        output = torch.empty_like(input_t)
        # Perform all-to-all
        if seq_world_size > 1:
            # Profile the all-to-all operation
            profiler = get_global_profiler() if PROFILING_AVAILABLE else None
            if profiler and profiler._active:
                # Record input/output shapes for profiling
                a2a_input_shape = input_t.shape
                a2a_output_shape = output.shape

                # Time the all-to-all operation
                start_time = time.time()

            # For CCL backend on Intel GPU, use dist.all_to_all with tensor lists
            if hasattr(torch, 'xpu') and input.device.type == 'xpu':
                # Split input into list of tensors (one per rank)
                input_list = list(torch.chunk(input_t, seq_world_size, dim=0))
                output_list = [torch.empty_like(input_list[0]) for _ in range(seq_world_size)]
                dist.all_to_all(output_list, input_list, group=group)
                output = torch.cat(output_list, dim=0)
            else:
                dist.all_to_all_single(output, input_t, group=group)

            # Intel GPU: Always sync after all-to-all to ensure completion
            if hasattr(torch, 'xpu') and input.device.type == 'xpu':
                torch.xpu.synchronize()
            elif use_sync and input.device.type == 'cuda':
                torch.cuda.synchronize()

            # Record profiling data
            if profiler and profiler._active:
                end_time = time.time()
                time_ms = (end_time - start_time) * 1000
                profiler.record_all_to_all(
                    input_shape=a2a_input_shape,
                    output_shape=a2a_output_shape,
                    time_ms=time_ms,
                    layer_name=f"all_to_all_5D_forward_scatter{scatter_idx}_gather{gather_idx}",
                    bytes_per_element=input_t.element_size(),
                    process_group=group
                )
        else:
            output = input_t

        # Reshape back
        output = output.reshape(seqlen, 3, bs, shard_hc, hs)
        # (seq_len, 3, bs, hc/P, hs) -> (bs, seq_len, 3, hc/P, hs)
        output = output.transpose(0, 2).transpose(1, 2).contiguous()
        
        return output.reshape(bs, seqlen, 3, shard_hc, hs).contiguous()
        
    elif scatter_idx == 1 and gather_idx == 3:
        # Backward: (bs, seqlen, 3, hc/P, hs) -> (bs, seqlen/P, 3, hc, hs)
        bs, seqlen, _, shard_hc, hs = input.shape
        hc = shard_hc * seq_world_size
        shard_seqlen = seqlen // seq_world_size
        
        # Reshape for all-to-all
        # (bs, seqlen, 3, hc/P, hs) -> (bs, P, seq_len/P, 3, hc/P, hs) -> (hc/P, P, seq_len/P, 3, bs, hs) -> (P, hc/P, seq_len/P, 3, bs, hs)
        input_t = (
            input.reshape(bs, seq_world_size, shard_seqlen, 3, shard_hc, hs)
            .transpose(0, 4)
            .transpose(0, 1)
            .contiguous()
            .reshape(seq_world_size, shard_hc, shard_seqlen, 3, bs, hs)
        )
        
        output = torch.empty_like(input_t)
        # Perform all-to-all
        if seq_world_size > 1:
            # Profile the all-to-all operation
            profiler = get_global_profiler() if PROFILING_AVAILABLE else None
            if profiler and profiler._active:
                # Record input/output shapes for profiling
                a2a_input_shape = input_t.shape
                a2a_output_shape = output.shape

                # Time the all-to-all operation
                start_time = time.time()

            # For CCL backend on Intel GPU, use dist.all_to_all with tensor lists
            if hasattr(torch, 'xpu') and input.device.type == 'xpu':
                # Split input into list of tensors (one per rank)
                input_list = list(torch.chunk(input_t, seq_world_size, dim=0))
                output_list = [torch.empty_like(input_list[0]) for _ in range(seq_world_size)]
                dist.all_to_all(output_list, input_list, group=group)
                output = torch.cat(output_list, dim=0)
            else:
                dist.all_to_all_single(output, input_t, group=group)

            # Intel GPU: Always sync after all-to-all to ensure completion
            if hasattr(torch, 'xpu') and input.device.type == 'xpu':
                torch.xpu.synchronize()
            elif use_sync and input.device.type == 'cuda':
                torch.cuda.synchronize()

            # Record profiling data
            if profiler and profiler._active:
                end_time = time.time()
                time_ms = (end_time - start_time) * 1000
                profiler.record_all_to_all(
                    input_shape=a2a_input_shape,
                    output_shape=a2a_output_shape,
                    time_ms=time_ms,
                    layer_name=f"all_to_all_5D_backward_scatter{scatter_idx}_gather{gather_idx}",
                    bytes_per_element=input_t.element_size(),
                    process_group=group
                )
        else:
            output = input_t

        # Reshape back
        output = output.reshape(hc, shard_seqlen, 3, bs, hs)
        # (hc, seq_len/N, 3, bs, hs) -> (bs, seq_len/N, 3, hc, hs)
        output = output.transpose(0, 3).contiguous()

        return output.reshape(bs, shard_seqlen, 3, hc, hs).contiguous()
    else:
        raise RuntimeError("scatter_idx must be 1 or 3 and gather_idx must be 1 or 3")


class SeqAllToAll5D(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        input: Tensor,
        scatter_idx: int = 3,
        gather_idx: int = 1,
        use_sync: bool = False,
    ) -> Tensor:
        ctx.group = group
        ctx.scatter_idx = scatter_idx
        ctx.gather_idx = gather_idx
        ctx.use_sync = use_sync
        
        return all_to_all_5D(input, scatter_idx, gather_idx, group=group, use_sync=use_sync)

    @staticmethod
    def backward(ctx: Any, *grad_output: Tensor) -> Tuple[None, Tensor, None, None, None]:
        return (
            None,
            SeqAllToAll5D.apply(
                ctx.group, *grad_output, ctx.gather_idx, ctx.scatter_idx, ctx.use_sync
            ),
            None,
            None,
            None,
        )