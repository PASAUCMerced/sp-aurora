# Copyright (c) Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Hierarchical All-to-All implementation for Aurora GPU topology

import os
import torch
import torch.distributed as dist
from typing import Optional, List, NamedTuple, Tuple, TYPE_CHECKING
import time
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, Future

# V-MAJOR caching lives in phase2_cache.py, EMBEDDING-MAJOR in embedding_cache.py
if TYPE_CHECKING:
    pass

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


def sparse_phase1_p2p(
    tensor_active: torch.Tensor,
    gpu_active_indices: torch.Tensor,
    tile_id: int,
    shard_seqlen: int,
    rank: int,
    tile_group: Optional[dist.ProcessGroup],
    world_size: int,
    tiles_per_gpu: int,
) -> torch.Tensor:
    """
    Phase 1 P2P for sparse tensors with variable sizes.

    DEPRECATED: Use sparse_phase1_collective instead for deadlock-free operation.

    This function performs the Phase 1 P2P exchange where each tile sends only
    its own active tokens (no padding). The output has the same format as
    standard Phase 1, so Phase 2 can be used unchanged.

    Algorithm:
    1. Reshape sparse tensor for head scatter
    2. P2P exchange: tile0 sends its data, receives tile1's data (and vice versa)
    3. Assemble output in standard Phase 1 format

    Args:
        tensor_active: Sparse projected tensor [bs, num_active_tile, heads, dim]
        gpu_active_indices: GPU-level active indices [num_active_gpu]
        tile_id: This tile's ID (0 or 1)
        shard_seqlen: Original sequence length per tile (for index mapping)
        rank: Global rank
        tile_group: Process group for intra-GPU P2P
        world_size: Total world size
        tiles_per_gpu: Number of tiles per GPU (2 for Aurora)

    Returns:
        phase1_output: [num_gpus, 2, num_active_gpu, bs, heads_per_rank, head_dim]
            Same format as standard Phase 1, but with num_active_gpu instead of shard_seqlen
    """
    # Redirect to collective implementation for deadlock-free operation
    return sparse_phase1_collective(
        tensor_active, gpu_active_indices, tile_id, shard_seqlen,
        rank, tile_group, world_size, tiles_per_gpu
    )


def sparse_phase1_collective(
    tensor_active: torch.Tensor,
    gpu_active_indices: torch.Tensor,
    tile_id: int,
    shard_seqlen: int,
    rank: int,
    tile_group: Optional[dist.ProcessGroup],
    world_size: int,
    tiles_per_gpu: int,
) -> torch.Tensor:
    """
    Phase 1 communication for sparse tensors using collective operations.

    This is a deadlock-free implementation using all_gather instead of P2P.
    Both tiles must call this function together for the collective to complete.

    Algorithm:
    1. Reshape sparse tensor for head scatter: per_gpu[g, t] = my tokens with heads for tile t
    2. Pad each tile's data to num_active_gpu positions (at my_positions)
       - Store data with ALL head splits (both tiles' heads) at my positions
    3. All-gather within tile_group to exchange padded tensors
    4. Merge tile0 and tile1 data (they fill different positions)
    5. Extract only the heads for this tile
    6. Reorganize into Phase 1 output format: slot 0 = tile 0's tokens, slot 1 = tile 1's tokens

    Args:
        tensor_active: Sparse projected tensor [bs, num_active_tile, heads, dim]
        gpu_active_indices: GPU-level active indices [num_active_gpu]
        tile_id: This tile's ID (0 or 1)
        shard_seqlen: Original sequence length per tile (for index mapping)
        rank: Global rank
        tile_group: Process group for intra-GPU all-gather (must not be None)
        world_size: Total world size
        tiles_per_gpu: Number of tiles per GPU (2 for Aurora)

    Returns:
        phase1_output: [num_gpus, 2, num_active_gpu, bs, heads_per_rank, head_dim]
            Same format as standard Phase 1:
            - Slot 0: tile 0's tokens (with heads for this tile)
            - Slot 1: tile 1's tokens (with heads for this tile)
    """
    bs, num_active_tile, heads_full, head_dim = tensor_active.shape
    heads_per_rank = heads_full // world_size
    num_gpus = world_size // tiles_per_gpu
    num_active_gpu = gpu_active_indices.shape[0]

    # Compute which indices in gpu_active_indices belong to this tile
    tile_start = tile_id * shard_seqlen
    tile_end = (tile_id + 1) * shard_seqlen
    my_mask = (gpu_active_indices >= tile_start) & (gpu_active_indices < tile_end)
    my_positions = torch.where(my_mask)[0]  # Positions in gpu_active_indices for my tokens

    # DEBUG: Print for ALL ranks to detect shard_seqlen mismatch
    # print(f"[sparse_phase1 DEBUG] rank={rank} tile_id={tile_id}: shard_seqlen={shard_seqlen}, "
    #       f"tile_range=[{tile_start}, {tile_end}), num_active_tile={num_active_tile}, "
    #       f"len(my_positions)={len(my_positions)}, gpu_active_indices[:5]={gpu_active_indices[:5].tolist()}, "
    #       f"gpu_active_indices[-5:]={gpu_active_indices[-5:].tolist()}", flush=True)

    # DEBUG: Check if my_positions matches num_active_tile
    # if rank == 0:
    #     print(f"[sparse_phase1 positions DEBUG] rank={rank}, tile_id={tile_id}: "
    #           f"num_active_tile={num_active_tile}, len(my_positions)={len(my_positions)}, "
    #           f"num_active_gpu={num_active_gpu}, tile_range=[{tile_start}, {tile_end})")

    # Reshape for head scatter: [bs, num_active_tile, heads, dim]
    #   -> [num_gpus, tiles_per_gpu, num_active_tile, bs, heads_per_rank, dim]
    # per_gpu[g, t] = my tokens with heads destined for tile t of GPU g
    reshaped = tensor_active.reshape(bs, num_active_tile, world_size, heads_per_rank, head_dim)
    transposed = reshaped.transpose(0, 2).contiguous()  # [world_size, num_active_tile, bs, heads/P, dim]
    per_gpu = transposed.reshape(num_gpus, tiles_per_gpu, num_active_tile, bs, heads_per_rank, head_dim)

    # Create padded buffer for all-gather
    # Format: [tiles_per_gpu, num_gpus, num_active_gpu, bs, heads_per_rank, head_dim]
    # Index [t, g, pos] = token at position pos (in gpu_active_indices), with heads for tile t of GPU g
    my_padded = torch.zeros(
        tiles_per_gpu, num_gpus, num_active_gpu, bs, heads_per_rank, head_dim,
        dtype=tensor_active.dtype, device=tensor_active.device
    )

    # Place my data at my_positions for ALL head splits
    # per_gpu[:, t] = my tokens with heads for tile t (shape: [num_gpus, num_active_tile, bs, heads/P, dim])
    for t in range(tiles_per_gpu):
        my_data_t = per_gpu[:, t].contiguous()  # [num_gpus, num_active_tile, bs, heads/P, dim]
        my_padded[t, :, my_positions, :, :, :] = my_data_t

    # All-gather within tile_group
    tile_group_size = dist.get_world_size(tile_group) if tile_group is not None else 1

    if tile_group is not None and tile_group_size == 2:
        # All-gather padded tensors from both tiles
        # IMPORTANT: Use zeros_like instead of empty_like to avoid uninitialized memory (NaN/garbage)
        all_padded = [torch.zeros_like(my_padded) for _ in range(tile_group_size)]
        dist.all_gather(all_padded, my_padded, group=tile_group)

        if hasattr(torch, 'xpu') and tensor_active.device.type == 'xpu':
            torch.xpu.synchronize()

        # DEBUG: Check all_gather results for each tile
        # my_non_zero = (my_padded.abs() > 0).sum().item()
        # p0_non_zero = (all_padded[0].abs() > 0).sum().item()
        # p1_non_zero = (all_padded[1].abs() > 0).sum().item()
        # if rank == 0:
        #     print(f"[sparse_phase1 all-gather DEBUG] rank={rank}, tile_id={tile_id}: "
        #           f"my_positions={len(my_positions)}, my_non_zero={my_non_zero}, "
        #           f"p0_non_zero={p0_non_zero}, p1_non_zero={p1_non_zero}")

        # Merge: each tile's data is at its own positions, zeros elsewhere
        # Sum to combine (since non-overlapping positions)
        # full_data[t, g, pos] = token at position pos, with heads for tile t of GPU g
        full_data = all_padded[0] + all_padded[1]

        # DEBUG: Check all-gather results
        if torch.isnan(full_data).any().item():
            print(f"[sparse_phase1 all-gather NaN] rank={rank}, tile_id={tile_id}: "
                  f"all_padded[0]_nan={torch.isnan(all_padded[0]).any().item()}, "
                  f"all_padded[1]_nan={torch.isnan(all_padded[1]).any().item()}, "
                  f"my_padded_nan={torch.isnan(my_padded).any().item()}")
    else:
        # No tile group - single tile mode (shouldn't happen in normal operation)
        full_data = my_padded

    # Extract only the heads for this tile
    # my_heads_data[g, pos] = token at position pos, with heads for this tile (tile_id)
    my_heads_data = full_data[tile_id]  # [num_gpus, num_active_gpu, bs, heads_per_rank, head_dim]

    # Create output in Phase 1 format: [num_gpus, 2, num_active_gpu, bs, heads_per_rank, head_dim]
    # Slot 0: tile 0's tokens (with heads for this tile)
    # Slot 1: tile 1's tokens (with heads for this tile)
    output = torch.zeros(
        num_gpus, tiles_per_gpu, num_active_gpu, bs, heads_per_rank, head_dim,
        dtype=tensor_active.dtype, device=tensor_active.device
    )

    # Determine which positions in gpu_active_indices are tile 0 vs tile 1 tokens
    tile0_mask = gpu_active_indices < shard_seqlen
    tile1_mask = ~tile0_mask
    tile0_positions = torch.where(tile0_mask)[0]
    tile1_positions = torch.where(tile1_mask)[0]

    # Place tile 0's tokens in slot 0, tile 1's tokens in slot 1
    if tile0_positions.numel() > 0:
        output[:, 0, tile0_positions, :, :, :] = my_heads_data[:, tile0_positions, :, :, :]
    if tile1_positions.numel() > 0:
        output[:, 1, tile1_positions, :, :, :] = my_heads_data[:, tile1_positions, :, :, :]

    # DEBUG: Check slot 0 vs slot 1 output (only from rank 0)
    # if rank == 0:
    #     o0_nonzero = (output[:, 0].abs() > 1e-8).sum().item()
    #     o1_nonzero = (output[:, 1].abs() > 1e-8).sum().item()
    #     o0_mean = output[:, 0].abs().mean().item()
    #     o1_mean = output[:, 1].abs().mean().item()
    #     src0_nonzero = (my_heads_data[:, tile0_positions].abs() > 1e-8).sum().item() if tile0_positions.numel() > 0 else 0
    #     src1_nonzero = (my_heads_data[:, tile1_positions].abs() > 1e-8).sum().item() if tile1_positions.numel() > 0 else 0
    #     print(f"[PHASE1 OUTPUT] tile_id={tile_id}: "
    #           f"tile0_pos={tile0_positions.shape[0]}, tile1_pos={tile1_positions.shape[0]}, "
    #           f"slot0_nonzero={o0_nonzero}, slot1_nonzero={o1_nonzero}, "
    #           f"slot0_mean={o0_mean:.6f}, slot1_mean={o1_mean:.6f}, "
    #           f"src0_nonzero={src0_nonzero}, src1_nonzero={src1_nonzero}", flush=True)

    # DEBUG: Check output for NaN
    out_nan = torch.isnan(output).any().item()
    if out_nan:
        tile0_nan = torch.isnan(output[:, 0]).any().item()
        tile1_nan = torch.isnan(output[:, 1]).any().item()
        input_nan = torch.isnan(tensor_active).any().item()
        heads_nan = torch.isnan(my_heads_data).any().item()
        print(f"[sparse_phase1_collective NaN] rank={rank}, tile_id={tile_id}: "
              f"output_tile0_nan={tile0_nan}, output_tile1_nan={tile1_nan}, "
              f"input_nan={input_nan}, my_heads_nan={heads_nan}, "
              f"tile0_positions={tile0_positions.shape[0]}, tile1_positions={tile1_positions.shape[0]}")

    return output


# Module-level counter for sparse_phase2_and_merge debug
_sparse_merge_call_count = 0

def sparse_phase2_and_merge(
    phase1_output: torch.Tensor,
    cached_full: torch.Tensor,
    gpu_active_indices: torch.Tensor,
    cross_gpu_group: dist.ProcessGroup,
    shard_seqlen: int,
    world_size: int,
    tiles_per_gpu: int,
    tile_group: Optional[dist.ProcessGroup] = None,
    tile_id: int = 0,
) -> torch.Tensor:
    """
    Phase 2 all-to-all on sparse tensor and merge with cached full tensor.

    This reuses the standard Phase 2 all-to-all (identical to _hierarchical_forward),
    then merges the sparse result with the cached full-size tensor.

    NOTE: Different GPUs may have different num_active_gpu values because they
    process different tokens with different L1 diffs. This function handles this
    by synchronizing to max_num_active across all GPUs and padding tensors.

    Args:
        phase1_output: Output from sparse_phase1_collective
            Shape: [num_gpus, 2, num_active_gpu, bs, heads_per_rank, head_dim]
        cached_full: Cached full tensor from previous timestep
            Shape: [num_gpus, tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim] (6D)
               OR: [bs, seq_total, heads_per_rank, head_dim] (4D, legacy)
        gpu_active_indices: This GPU's active indices [num_active_gpu]
        cross_gpu_group: Process group for inter-GPU all-to-all
        shard_seqlen: Sequence length per tile
        world_size: Total world size
        tiles_per_gpu: Tiles per GPU
        tile_group: Process group for intra-GPU tile all-gather (for cross-tile slot exchange)
        tile_id: This tile's ID (0 or 1)

    Returns:
        output: Full output tensor [bs, seq_total, heads_per_rank, head_dim]
    """
    global _sparse_merge_call_count
    _sparse_merge_call_count += 1
    _debug_enabled = False  # Disabled for deadlock debugging

    rank = dist.get_rank() if dist.is_initialized() else 0
    tile_id = rank % tiles_per_gpu

    num_gpus = world_size // tiles_per_gpu
    num_active_gpu = gpu_active_indices.shape[0]
    _, _, _, bs, heads_per_rank, head_dim = phase1_output.shape
    seq_total = shard_seqlen * world_size
    device = phase1_output.device
    dtype = phase1_output.dtype

    # === Synchronize num_active_gpu across all GPUs ===
    # Each GPU may have a different number of active indices.
    # For all_to_all to work, we need all GPUs to send/receive same-sized tensors.
    # Solution: pad to max_num_active across all GPUs.
    group_size = dist.get_world_size(cross_gpu_group)
    num_active_tensor = torch.tensor([num_active_gpu], dtype=torch.long, device=device)
    max_num_active_tensor = num_active_tensor.clone()
    dist.all_reduce(max_num_active_tensor, op=dist.ReduceOp.MAX, group=cross_gpu_group)
    max_num_active = max_num_active_tensor.item()

    # if hasattr(torch, 'xpu') and device.type == 'xpu':
    #     torch.xpu.synchronize()

    # === Pad phase1_output to max_num_active if needed ===
    if num_active_gpu < max_num_active:
        pad_size = max_num_active - num_active_gpu
        # phase1_output: [num_gpus, 2, num_active_gpu, bs, heads_per_rank, head_dim]
        # Pad along dim 2
        padding = torch.zeros(
            num_gpus, tiles_per_gpu, pad_size, bs, heads_per_rank, head_dim,
            dtype=dtype, device=device
        )
        phase1_output_padded = torch.cat([phase1_output, padding], dim=2)
    else:
        phase1_output_padded = phase1_output

    # === Pad gpu_active_indices to max_num_active ===
    # Use -1 as invalid marker (will be skipped during merge)
    if num_active_gpu < max_num_active:
        pad_size = max_num_active - num_active_gpu
        padding = torch.full((pad_size,), -1, dtype=gpu_active_indices.dtype, device=device)
        gpu_active_indices_padded = torch.cat([gpu_active_indices, padding], dim=0)
    else:
        gpu_active_indices_padded = gpu_active_indices

    # === Phase 2: Standard all-to-all on padded tensors ===
    send_phase2 = phase1_output_padded.contiguous()

    # DEBUG: Check slot 0 (tile 0) vs slot 1 (tile 1) data BEFORE Phase 2
    # if rank == 0 and _sparse_merge_call_count <= 6:
    #     s0_nonzero = (send_phase2[:, 0].abs() > 1e-8).sum().item()
    #     s1_nonzero = (send_phase2[:, 1].abs() > 1e-8).sum().item()
    #     s0_mean = send_phase2[:, 0].abs().mean().item()
    #     s1_mean = send_phase2[:, 1].abs().mean().item()
    #     print(f"[PHASE2 SEND DEBUG] call={_sparse_merge_call_count}, tile_id={tile_id}: "
    #           f"slot0_nonzero={s0_nonzero}, slot1_nonzero={s1_nonzero}, "
    #           f"slot0_mean={s0_mean:.6f}, slot1_mean={s1_mean:.6f}", flush=True)

    # Use zeros_like to avoid uninitialized memory issues on XPU
    recv_phase2 = torch.zeros_like(send_phase2)
    dist.all_to_all_single(recv_phase2, send_phase2, group=cross_gpu_group)

    # if hasattr(torch, 'xpu') and device.type == 'xpu':
    #     torch.xpu.synchronize()

    # DEBUG: Check slot 0 (tile 0) vs slot 1 (tile 1) data after Phase 2
    # if rank == 0 and _sparse_merge_call_count <= 6:
    #     slot0_nonzero = (recv_phase2[:, 0].abs() > 1e-8).sum().item()
    #     slot1_nonzero = (recv_phase2[:, 1].abs() > 1e-8).sum().item()
    #     slot0_mean = recv_phase2[:, 0].abs().mean().item()
    #     slot1_mean = recv_phase2[:, 1].abs().mean().item()
    #     print(f"[PHASE2 RECV DEBUG] call={_sparse_merge_call_count}: "
    #           f"slot0_nonzero={slot0_nonzero}, slot1_nonzero={slot1_nonzero}, "
    #           f"slot0_mean={slot0_mean:.6f}, slot1_mean={slot1_mean:.6f}", flush=True)

    # === All-gather padded gpu_active_indices from all GPUs ===
    # Use zeros_like to avoid uninitialized memory issues
    all_gpu_indices_list = [torch.zeros_like(gpu_active_indices_padded) for _ in range(group_size)]
    dist.all_gather(all_gpu_indices_list, gpu_active_indices_padded, group=cross_gpu_group)

    # if hasattr(torch, 'xpu') and gpu_active_indices.device.type == 'xpu':
    #     torch.xpu.synchronize()

    # === Merge: Place sparse results into cached full tensor ===
    # Handle both 6D and 4D (legacy) cache formats
    if cached_full.dim() == 6:
        # 6D format: [num_gpus, tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim]
        # Already in internal format
        cached_internal = cached_full
    else:
        # 4D format (legacy): [bs, seq_total, heads_per_rank, head_dim]
        # Convert to internal format
        cached_reshaped = cached_full.reshape(bs, num_gpus, tiles_per_gpu, shard_seqlen, heads_per_rank, head_dim)
        cached_internal = cached_reshaped.permute(1, 2, 3, 0, 4, 5).contiguous()

    # Clone for merge
    merged = cached_internal.clone()
    rank = dist.get_rank() if dist.is_initialized() else 0

    # DEBUG: Check cached tensor tile 0 vs tile 1 before merge
    # if rank == 0 and _debug_enabled:
    #     for i in range(num_gpus):
    #         c0_data = cached_internal[i, 0]  # [shard_seqlen, bs, heads, dim]
    #         c1_data = cached_internal[i, 1]
    #         c0_mean = c0_data.abs().mean().item()
    #         c1_mean = c1_data.abs().mean().item()
    #         c0_zeros = (c0_data.abs() < 1e-8).sum().item()
    #         c1_zeros = (c1_data.abs() < 1e-8).sum().item()
    #         c0_total = c0_data.numel()
    #         c1_total = c1_data.numel()
    #         print(f"[CACHED STATS] GPU{i}: tile0 mean={c0_mean:.6f} zeros={c0_zeros}/{c0_total} ({100*c0_zeros/c0_total:.1f}%), "
    #               f"tile1 mean={c1_mean:.6f} zeros={c1_zeros}/{c1_total} ({100*c1_zeros/c1_total:.1f}%)")

    # recv_phase2: [num_gpus, 2, max_num_active, bs, heads_per_rank, head_dim]
    # gpu_active_indices are in range [0, 2*shard_seqlen), with -1 for padding
    # Map: index -> (tile_slot, position_in_tile)
    #
    # DEBUG: Print detailed merge info for first GPU (only from rank 0)
    # if rank == 0 and _debug_enabled and len(all_gpu_indices_list) > 0:
    #     gpu0_indices = all_gpu_indices_list[0]
    #     valid_mask = gpu0_indices >= 0
    #     valid_indices = gpu0_indices[valid_mask]
    #     tile0_count = (valid_indices < shard_seqlen).sum().item()
    #     tile1_count = (valid_indices >= shard_seqlen).sum().item()
    #     print(f"[sparse_merge DEBUG] GPU0 indices: total={valid_indices.shape[0]}, "
    #           f"tile0={tile0_count}, tile1={tile1_count}, "
    #           f"first_5_indices={valid_indices[:5].tolist() if valid_indices.shape[0] >= 5 else valid_indices.tolist()}")
    #     # Check recv_phase2 slots 0 and 1 separately
    #     for slot in [0, 1]:
    #         slot_data = recv_phase2[0, slot]  # [max_num_active, bs, heads, dim]
    #         slot_zeros = (slot_data.abs() < 1e-8).sum().item()
    #         slot_total = slot_data.numel()
    #         slot_mean = slot_data.abs().mean().item()
    #         print(f"[sparse_merge DEBUG] recv_phase2[0, slot{slot}]: "
    #               f"zeros={slot_zeros}/{slot_total} ({100*slot_zeros/slot_total:.1f}%), mean={slot_mean:.6f}")

    # Vectorized merge for each GPU
    for i, gpu_indices in enumerate(all_gpu_indices_list):
        # Filter out padded indices (marked with -1)
        valid_mask = gpu_indices >= 0
        if not valid_mask.any():
            continue  # Skip if all indices are padding

        valid_indices = gpu_indices[valid_mask]
        valid_positions_in_recv = torch.where(valid_mask)[0]

        tile_slots = valid_indices // shard_seqlen  # 0 or 1
        positions = valid_indices % shard_seqlen

        # Separate indices for tile 0 and tile 1
        tile0_mask = (tile_slots == 0)
        tile1_mask = (tile_slots == 1)

        # Tile 0 indices
        if tile0_mask.any():
            t0_recv_positions = valid_positions_in_recv[tile0_mask]  # Where in recv_phase2
            t0_positions = positions[tile0_mask]  # Where to place in merged

            # DEBUG: Compare cached vs recv values for tile 0
            if rank == 0 and _debug_enabled and i == 0:
                cached_vals = merged[i, 0, t0_positions]  # [num_update, bs, heads, dim]
                recv_vals = recv_phase2[i, 0, t0_recv_positions]
                cached_mean = cached_vals.abs().mean().item()
                recv_mean = recv_vals.abs().mean().item()
                diff = (cached_vals - recv_vals).abs().mean().item()
                recv_zeros = (recv_vals.abs() < 1e-8).sum().item()
                recv_total = recv_vals.numel()
                print(f"[MERGE TILE0 GPU{i}] positions={t0_positions.shape[0]}, "
                      f"cached_mean={cached_mean:.6f}, recv_mean={recv_mean:.6f}, diff={diff:.6f}, "
                      f"recv_zeros={recv_zeros}/{recv_total} ({100*recv_zeros/recv_total:.1f}%)")

            merged[i, 0].index_copy_(0, t0_positions, recv_phase2[i, 0, t0_recv_positions])

        # Tile 1 indices
        if tile1_mask.any():
            t1_recv_positions = valid_positions_in_recv[tile1_mask]
            t1_positions = positions[tile1_mask]

            # DEBUG: Compare cached vs recv values for tile 1
            if rank == 0 and _debug_enabled and i == 0:
                cached_vals = merged[i, 1, t1_positions]  # [num_update, bs, heads, dim]
                recv_vals = recv_phase2[i, 1, t1_recv_positions]
                cached_mean = cached_vals.abs().mean().item()
                recv_mean = recv_vals.abs().mean().item()
                diff = (cached_vals - recv_vals).abs().mean().item()
                recv_zeros = (recv_vals.abs() < 1e-8).sum().item()
                recv_total = recv_vals.numel()
                print(f"[MERGE TILE1 GPU{i}] positions={t1_positions.shape[0]}, "
                      f"cached_mean={cached_mean:.6f}, recv_mean={recv_mean:.6f}, diff={diff:.6f}, "
                      f"recv_zeros={recv_zeros}/{recv_total} ({100*recv_zeros/recv_total:.1f}%)")

            merged[i, 1].index_copy_(0, t1_positions, recv_phase2[i, 1, t1_recv_positions])

    # NOTE: Cross-tile slot exchange REMOVED - it was CORRUPTING the output!
    #
    # The exchange was incorrectly mixing heads from different tiles:
    # - After merge, tile 0's merged has ALL sequence with tile 0's heads (CORRECT)
    # - After merge, tile 1's merged has ALL sequence with tile 1's heads (CORRECT)
    # - The exchange then took slot 0 from tile 0 and slot 1 from tile 1,
    #   giving BOTH tiles mixed heads (slot 0 with tile 0's heads, slot 1 with tile 1's heads)
    # - When flattened to output, this gave each tile mixed heads instead of only its own
    # - The corrupted output was then cached, propagating the error to future steps
    #
    # The correct behavior: Each tile keeps its own merged tensor, which has
    # ALL sequence positions with only THIS tile's heads. No exchange needed.


    # DEBUG: Check merged tensor for NaN before permute
    # XPU sync to ensure computation is complete before NaN check
    # if hasattr(torch, 'xpu') and device.type == 'xpu':
    #     torch.xpu.synchronize()

    rank = dist.get_rank() if dist.is_initialized() else 0
    # merged_nan = torch.isnan(merged).any().item()
    # if merged_nan:
    #     # Find which GPU index has NaN
    #     for i in range(num_gpus):
    #         if torch.isnan(merged[i]).any().item():
    #             print(f"[sparse_phase2_merge DEBUG] rank={rank}: merged[gpu={i}] has NaN, "
    #                   f"tile0_nan={torch.isnan(merged[i,0]).any().item()}, "
    #                   f"tile1_nan={torch.isnan(merged[i,1]).any().item()}")

    # DEBUG: Compare tile 0 vs tile 1 statistics in merged tensor
    # if rank == 0 and _debug_enabled:
    #     for i in range(num_gpus):
    #         t0_data = merged[i, 0]  # [shard_seqlen, bs, heads, dim]
    #         t1_data = merged[i, 1]
    #         t0_mean = t0_data.abs().mean().item()
    #         t1_mean = t1_data.abs().mean().item()
    #         t0_zeros = (t0_data.abs() < 1e-8).sum().item()
    #         t1_zeros = (t1_data.abs() < 1e-8).sum().item()
    #         t0_total = t0_data.numel()
    #         t1_total = t1_data.numel()
    #         print(f"[TILE STATS] GPU{i}: tile0 mean={t0_mean:.6f} zeros={t0_zeros}/{t0_total} ({100*t0_zeros/t0_total:.1f}%), "
    #               f"tile1 mean={t1_mean:.6f} zeros={t1_zeros}/{t1_total} ({100*t1_zeros/t1_total:.1f}%)")

    # Convert back to output format: [bs, seq_total, heads_per_rank, head_dim]
    output = merged.permute(3, 0, 1, 2, 4, 5).reshape(bs, seq_total, heads_per_rank, head_dim).contiguous()

    # DIAGNOSTIC: Compare first half vs second half of each tile
    # Stripes suggest first half of each tile may be corrupted
    if rank == 0 and _sparse_merge_call_count <= 3:
        half_seq = shard_seqlen // 2  # 768 tokens per half
        for g in range(min(num_gpus, 2)):  # Check first 2 GPUs
            for t in range(tiles_per_gpu):
                tile_merged = merged[g, t]  # [shard_seqlen, bs, heads, dim]
                tile_cached = cached_internal[g, t]

                first_merged = tile_merged[:half_seq].abs().mean().item()
                second_merged = tile_merged[half_seq:].abs().mean().item()
                first_cached = tile_cached[:half_seq].abs().mean().item()
                second_cached = tile_cached[half_seq:].abs().mean().item()
                first_diff = (tile_merged[:half_seq] - tile_cached[:half_seq]).abs().mean().item()
                second_diff = (tile_merged[half_seq:] - tile_cached[half_seq:]).abs().mean().item()

                print(f"[STRIPE HALF] GPU{g} tile{t}: "
                      f"1st_half merged={first_merged:.4f} cached={first_cached:.4f} diff={first_diff:.4f} | "
                      f"2nd_half merged={second_merged:.4f} cached={second_cached:.4f} diff={second_diff:.4f}")

    # XPU sync again after reshape
    # if hasattr(torch, 'xpu') and device.type == 'xpu':
    #     torch.xpu.synchronize()

    # # DEBUG: Check for NaN in output on ALL ranks
    # out_nan = torch.isnan(output).any().item()
    # if out_nan:
    #     nan_count = torch.isnan(output).sum().item()
    #     print(f"[sparse_phase2_and_merge NaN] rank={rank}: nan_count={nan_count}/{output.numel()}, "
    #           f"cached_nan={torch.isnan(cached_full).any().item()}, recv_nan={torch.isnan(recv_phase2).any().item()}")

    # DEBUG: Print output stats from ALL ranks to compare tile 0 vs tile 1
    # Use all_gather to collect stats from all ranks
    if _debug_enabled:
        tile_id = rank % tiles_per_gpu
        out_mean = output.abs().mean().item()
        out_max = output.abs().max().item()
        stats = torch.tensor([float(rank), float(tile_id), out_mean, out_max], device=device)
        all_stats = [torch.zeros_like(stats) for _ in range(world_size)]
        dist.all_gather(all_stats, stats)
        # if hasattr(torch, 'xpu') and device.type == 'xpu':
        #     torch.xpu.synchronize()
        # if rank == 0:
        #     print(f"[OUTPUT STATS ALL RANKS] call={_sparse_merge_call_count}:")
        #     for s in all_stats:
        #         r, t, mean, mx = int(s[0].item()), int(s[1].item()), s[2].item(), s[3].item()
        #         print(f"  rank={r} tile={t}: mean={mean:.6f}, max={mx:.4f}")

    return output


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
        # Must use global rank (not local rank within Ulysses group) for P2P
        peer_rank = dist.get_rank() ^ 1  # XOR global rank to get tile pair on same GPU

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

    peer_rank = dist.get_rank() ^ 1  # Use global rank for P2P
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
        pass
        # if hasattr(torch, 'xpu') and input_tensor.is_xpu:
        #     torch.xpu.synchronize()
        # elif input_tensor.is_cuda:
        #     torch.cuda.synchronize()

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
            # handle.rank is LOCAL rank in Ulysses group; must use global rank for P2P
            peer_rank = dist.get_rank() ^ 1  # XOR global rank to get tile pair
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
    # if hasattr(torch, 'xpu') and handle.input_tensor.device.type == 'xpu':
    #     torch.xpu.synchronize()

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

    # if hasattr(torch, 'xpu') and handle.input_tensor.device.type == 'xpu':
    #     torch.xpu.synchronize()
    # elif handle.use_sync and handle.input_tensor.device.type == 'cuda':
    #     torch.cuda.synchronize()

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
    peer_rank = dist.get_rank() ^ 1  # Use global rank for P2P (not local Ulysses rank)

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

    t_qk_prepare_end_actual = time.perf_counter() if fine_grained_profiling else None

    # =========================================================================
    # Step 2a: Wait for V Phase1 BEFORE issuing Q+K P2P
    # CRITICAL: oneCCL isend/irecv is pseudo-synchronous and has no tags.
    # Concurrent P2P ops on the same tile_group from different threads causes
    # send/recv mismatch and deadlock. V must complete before Q+K starts.
    # =========================================================================
    if rank == 0:
        print(f"[DEBUG V-First BATCHED] Step2a: waiting for V Phase1 before Q+K P2P", flush=True)

    if fine_grained_profiling:
        wait_start = time.perf_counter()

    # Wait for V Phase1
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

    if fine_grained_profiling:
        v_wait_end = time.perf_counter()

    # =========================================================================
    # Step 2b: Now issue Q+K P2P (V P2P is complete, no concurrent P2P)
    # =========================================================================
    # MULTI-NODE FIX: Use my_tile_group (node-local) for P2P
    if tile_id == 0:
        qk_send_req = dist.isend(qk_send, dst=peer_rank, group=my_tile_group)
        qk_recv_req = dist.irecv(qk_recv, src=peer_rank, group=my_tile_group)
    else:
        qk_recv_req = dist.irecv(qk_recv, src=peer_rank, group=my_tile_group)
        qk_send_req = dist.isend(qk_send, dst=peer_rank, group=my_tile_group)

    if rank == 0:
        print(f"[DEBUG V-First BATCHED] waiting for Q+K P2P...", flush=True)
    qk_send_req.wait()
    qk_recv_req.wait()
    if rank == 0:
        print(f"[DEBUG V-First BATCHED] Q+K P2P completed!", flush=True)

    t_qk_issue_end = time.perf_counter() if fine_grained_profiling else None

    if fine_grained_profiling:
        qk_prepare_time = (t_qk_prepare_end_actual - t_qk_prepare_start) * 1000
        v_wait_time = (v_wait_end - wait_start) * 1000 if 'v_wait_end' in dir() else 0
        qk_p2p_time = (t_qk_issue_end - v_wait_end) * 1000 if 'v_wait_end' in dir() else 0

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
                time_ms=v_wait_time,
                layer_name="v_phase1_wait",
                bytes_per_element=query.element_size(),
                process_group=group
            )
            profiler.record_all_to_all(
                input_shape=qk_send.shape,
                output_shape=qk_recv.shape,
                time_ms=qk_p2p_time,
                layer_name="qk_merged_phase1_p2p",
                bytes_per_element=query.element_size(),
                process_group=group
            )

    # Synchronize for Intel GPU
    # if hasattr(torch, 'xpu') and query.device.type == 'xpu':
    #     torch.xpu.synchronize()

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

    # if hasattr(torch, 'xpu') and query.device.type == 'xpu':
    #     torch.xpu.synchronize()
    # elif use_sync and query.device.type == 'cuda':
    #     torch.cuda.synchronize()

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

    Note: This function always does full (non-cached) all-to-all.
    V-MAJOR caching: v_major_hierarchical_alltoall() in phase2_cache.py
    EMBEDDING-MAJOR caching: embedding_major_forward() in embedding_cache.py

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

    # # DEBUG: Check input_tensor for NaN at entry (trace source of NaN)
    # input_nan = torch.isnan(input_tensor).any().item()
    # input_inf = torch.isinf(input_tensor).any().item()
    # input_max = input_tensor.abs().max().item()
    # if rank == 0 and (input_nan or input_inf or input_max > 100):
    #     print(f"[ENTRY DEBUG] input_tensor: max={input_max:.4f} NaN={input_nan} Inf={input_inf}, "
    #           f"shape={input_tensor.shape}", flush=True)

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
            cross_gpu_groups, use_sync,
        )
    elif scatter_idx == 1 and gather_idx == 2:
        # Backward path: head-sharded → seq-sharded (reverse of forward)
        if rank == 0:
            print(f"[SP_AURORA HIERARCHICAL] Using hierarchical BACKWARD path (scatter=1, gather=2)", flush=True)
            print(f"[SP_AURORA HIERARCHICAL] num_gpus={num_gpus}, gpu_id={gpu_id}, tile_id={tile_id}", flush=True)
        return _hierarchical_backward(
            input_tensor, world_size, rank, gpu_id, tile_id,
            num_gpus, tiles_per_gpu, group, tile_groups,
            cross_gpu_groups, use_sync,
        )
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
    Forward hierarchical all-to-all implementation (STANDARD, non-cached path).
    V-MAJOR caching is handled by v_major_hierarchical_alltoall() in phase2_cache.py.
    EMBEDDING-MAJOR caching is handled by embedding_major_forward() in embedding_cache.py.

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

    peer_rank = dist.get_rank() ^ 1  # Use global rank for P2P (not local Ulysses rank)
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
    # NOTE: This is the STANDARD (non-cached) path. V-MAJOR cached all-to-all
    # is handled externally by v_major_hierarchical_alltoall() in phase2_cache.py.
    # EMBEDDING-MAJOR cached all-to-all is in embedding_cache.py.
    # ============================================================================
    if fine_grained_profiling:
        phase2_start = time.perf_counter()

    if verbose and rank == 0:
        print(f"[HIERARCHICAL PHASE2] Starting inter-GPU all-to-all", flush=True)

    # Use pre-created cross-GPU groups (REQUIRED)
    my_cross_gpu_group = cross_gpu_groups[tile_id]

    # STANDARD FULL Phase 2 all-to-all (no V-MAJOR / EMBEDDING-MAJOR caching)
    if fine_grained_profiling:
        phase2_prep_start = time.perf_counter()

    send_phase2 = phase1_output.contiguous()
    recv_phase2 = torch.zeros_like(send_phase2)

    if fine_grained_profiling:
        phase2_prep_time = (time.perf_counter() - phase2_prep_start) * 1000
        phase2_comm_start = time.perf_counter()

    # All-to-all within cross-GPU group
    # MULTI-NODE: all_to_all_single uses P2P internally which may fail across
    # nodes on CCL. Use dist.all_to_all (collective) when group spans nodes.
    local_size = int(os.environ.get(
        'MPI_LOCALNRANKS', os.environ.get(
        'PALS_LOCAL_SIZE', os.environ.get(
        'LOCAL_WORLD_SIZE', str(world_size)))))
    gpus_per_node = local_size // tiles_per_gpu
    is_multi_node = num_gpus > gpus_per_node

    if is_multi_node:
        num_cross_gpu = dist.get_world_size(group=my_cross_gpu_group)
        input_list = list(torch.chunk(send_phase2, num_cross_gpu, dim=0))
        output_list = [torch.empty_like(input_list[0]) for _ in range(num_cross_gpu)]
        dist.all_to_all(output_list, input_list, group=my_cross_gpu_group)
        recv_phase2 = torch.cat(output_list, dim=0)
    else:
        dist.all_to_all_single(recv_phase2, send_phase2, group=my_cross_gpu_group)

    if fine_grained_profiling:
        phase2_comm_time = (time.perf_counter() - phase2_comm_start) * 1000
        phase2_sync_start = time.perf_counter()

    # Synchronize for Intel GPU
    if hasattr(torch, 'xpu') and input_tensor.device.type == 'xpu':
        torch.xpu.synchronize()
    # elif use_sync and input_tensor.device.type == 'cuda':
    #     torch.cuda.synchronize()

    if fine_grained_profiling:
        phase2_sync_time = (time.perf_counter() - phase2_sync_start) * 1000
        phase2_time = (time.perf_counter() - phase2_start) * 1000

        profiler.record_all_to_all(
            input_shape=send_phase2.shape,
            output_shape=recv_phase2.shape,
            time_ms=phase2_time,
            layer_name="hierarchical_phase2_inter_gpu_alltoall",
            bytes_per_element=send_phase2.element_size(),
            process_group=my_cross_gpu_group
        )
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


def _hierarchical_backward(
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
    Backward hierarchical all-to-all implementation (scatter=1, gather=2).
    Reverses the forward hierarchical all-to-all: head-sharded → seq-sharded.

    Input: (bs, seq_total, heads_per_rank, head_dim)   [head-sharded, full sequence]
    Output: (bs, shard_seqlen, heads_full, head_dim)    [seq-sharded, full heads]

    Three phases (reverse of forward):
    - Reverse Phase 3: Reshape 4D → 6D
    - Reverse Phase 2: Inter-GPU all-to-all among same-parity tiles
    - Reverse Phase 1: Intra-GPU P2P exchange between tile pairs
    """
    bs, seq_total, heads_per_rank, head_dim = input_tensor.shape
    shard_seqlen = seq_total // world_size
    heads_full = heads_per_rank * world_size

    assert seq_total % world_size == 0, \
        f"seq_total {seq_total} must be divisible by world_size {world_size}"

    profiler = get_global_profiler() if PROFILING_AVAILABLE else None
    verbose = os.environ.get('XDIT_HIERARCHICAL_VERBOSE', 'false').lower() in ['true', '1', 'yes']
    fine_grained_profiling = profiler and profiler._active

    # ============================================================================
    # Reverse Phase 3: Reshape 4D → 6D
    # Forward did: [num_gpus, 2, seq/P, bs, H/P, dim] → [seq_total, bs, H/P, dim] → [bs, seq_total, H/P, dim]
    # Reverse:     [bs, seq_total, H/P, dim] → [seq_total, bs, H/P, dim] → [num_gpus, 2, seq/P, bs, H/P, dim]
    # ============================================================================
    if fine_grained_profiling:
        phase3_start = time.perf_counter()

    if hasattr(torch, 'xpu') and input_tensor.is_xpu:
        if not input_tensor.is_contiguous():
            input_tensor = input_tensor.contiguous()

    data_6d = input_tensor.transpose(0, 1).contiguous().reshape(
        num_gpus, tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim
    )

    if fine_grained_profiling:
        phase3_time = (time.perf_counter() - phase3_start) * 1000
        profiler.record_all_to_all(
            input_shape=input_tensor.shape,
            output_shape=data_6d.shape,
            time_ms=phase3_time,
            layer_name="hierarchical_backward_phase3_reshape",
            bytes_per_element=input_tensor.element_size(),
            process_group=group
        )

    # ============================================================================
    # Reverse Phase 2: Inter-GPU all-to-all (self-inverse)
    # ============================================================================
    if fine_grained_profiling:
        phase2_start = time.perf_counter()

    if verbose and rank == 0:
        print(f"[HIERARCHICAL BACKWARD PHASE2] Starting inter-GPU all-to-all", flush=True)

    my_cross_gpu_group = cross_gpu_groups[tile_id]

    if fine_grained_profiling:
        phase2_prep_start = time.perf_counter()

    send_phase2 = data_6d.contiguous()
    recv_phase2 = torch.zeros_like(send_phase2)

    if fine_grained_profiling:
        phase2_prep_time = (time.perf_counter() - phase2_prep_start) * 1000
        phase2_comm_start = time.perf_counter()

    # All-to-all within cross-GPU group (same op as forward — self-inverse)
    # MULTI-NODE: all_to_all_single uses P2P internally which may fail across
    # nodes on CCL. Use dist.all_to_all (collective) when group spans nodes.
    local_size = int(os.environ.get(
        'MPI_LOCALNRANKS', os.environ.get(
        'PALS_LOCAL_SIZE', os.environ.get(
        'LOCAL_WORLD_SIZE', str(world_size)))))
    gpus_per_node = local_size // tiles_per_gpu
    is_multi_node = num_gpus > gpus_per_node

    if is_multi_node:
        num_cross_gpu = dist.get_world_size(group=my_cross_gpu_group)
        input_list = list(torch.chunk(send_phase2, num_cross_gpu, dim=0))
        output_list = [torch.empty_like(input_list[0]) for _ in range(num_cross_gpu)]
        dist.all_to_all(output_list, input_list, group=my_cross_gpu_group)
        recv_phase2 = torch.cat(output_list, dim=0)
    else:
        dist.all_to_all_single(recv_phase2, send_phase2, group=my_cross_gpu_group)

    if fine_grained_profiling:
        phase2_comm_time = (time.perf_counter() - phase2_comm_start) * 1000
        phase2_sync_start = time.perf_counter()

    # Synchronize for Intel GPU
    if hasattr(torch, 'xpu') and input_tensor.device.type == 'xpu':
        torch.xpu.synchronize()

    if fine_grained_profiling:
        phase2_sync_time = (time.perf_counter() - phase2_sync_start) * 1000
        phase2_time = (time.perf_counter() - phase2_start) * 1000

        profiler.record_all_to_all(
            input_shape=send_phase2.shape,
            output_shape=recv_phase2.shape,
            time_ms=phase2_time,
            layer_name="hierarchical_backward_phase2_inter_gpu_alltoall",
            bytes_per_element=send_phase2.element_size(),
            process_group=my_cross_gpu_group
        )
        profiler.record_all_to_all(
            input_shape=send_phase2.shape,
            output_shape=recv_phase2.shape,
            time_ms=phase2_prep_time,
            layer_name="hierarchical_backward_phase2_prep",
            bytes_per_element=send_phase2.element_size(),
            process_group=my_cross_gpu_group
        )
        profiler.record_all_to_all(
            input_shape=send_phase2.shape,
            output_shape=recv_phase2.shape,
            time_ms=phase2_comm_time,
            layer_name="hierarchical_backward_phase2_alltoall_comm",
            bytes_per_element=send_phase2.element_size(),
            process_group=my_cross_gpu_group
        )
        profiler.record_all_to_all(
            input_shape=send_phase2.shape,
            output_shape=recv_phase2.shape,
            time_ms=phase2_sync_time,
            layer_name="hierarchical_backward_phase2_xpu_sync",
            bytes_per_element=send_phase2.element_size(),
            process_group=my_cross_gpu_group
        )

    # ============================================================================
    # Reverse Phase 1: Intra-GPU P2P exchange
    # Forward stacked: tile_id=0: (keep, recv), tile_id=1: (recv, keep)
    # Reverse: unstack, return peer's data via P2P, reconstruct per_gpu
    # ============================================================================
    if fine_grained_profiling:
        phase1_start = time.perf_counter()

    peer_rank = dist.get_rank() ^ 1  # Global rank of peer tile
    peer_tile = 1 - tile_id

    if verbose and rank == 0:
        print(f"[HIERARCHICAL BACKWARD PHASE1] Starting intra-GPU P2P (peer_rank={peer_rank})", flush=True)

    # Unstack: extract keep (our data) and send_back (peer's data to return)
    if tile_id == 0:
        # Forward stacked: (keep, recv) → [:, 0]=our data, [:, 1]=peer's data
        keep = recv_phase2[:, 0].contiguous()
        send_back = recv_phase2[:, 1].contiguous()
    else:
        # Forward stacked: (recv, keep) → [:, 0]=peer's data, [:, 1]=our data
        send_back = recv_phase2[:, 0].contiguous()
        keep = recv_phase2[:, 1].contiguous()

    recv = torch.empty_like(send_back)

    # Async P2P exchange with peer
    my_tile_group = tile_groups[gpu_id] if tile_groups else group

    if fine_grained_profiling:
        p2p_start = time.perf_counter()

    if tile_id == 0:
        send_req = dist.isend(send_back, dst=peer_rank, group=my_tile_group)
        recv_req = dist.irecv(recv, src=peer_rank, group=my_tile_group)
    else:
        recv_req = dist.irecv(recv, src=peer_rank, group=my_tile_group)
        send_req = dist.isend(send_back, dst=peer_rank, group=my_tile_group)

    send_req.wait()
    recv_req.wait()

    if fine_grained_profiling:
        p2p_time = (time.perf_counter() - p2p_start) * 1000
        p2p_sync_start = time.perf_counter()

    # Synchronize for Intel GPU
    if hasattr(torch, 'xpu') and input_tensor.device.type == 'xpu':
        torch.xpu.synchronize()

    if fine_grained_profiling:
        p2p_sync_time = (time.perf_counter() - p2p_sync_start) * 1000
        stack_start = time.perf_counter()

    # Reconstruct per_gpu: [num_gpus, tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim]
    # per_gpu[:, tile_id] = keep (our original data), per_gpu[:, peer_tile] = recv (peer's original data)
    if tile_id == 0:
        per_gpu = torch.stack((keep, recv), dim=1)
    else:
        per_gpu = torch.stack((recv, keep), dim=1)

    # Reshape back to output (reverse of forward Phase 1 reshape)
    # [num_gpus, 2, seq/P, bs, H/P, dim] → [P, seq/P, bs, H/P, dim]
    transposed = per_gpu.reshape(world_size, shard_seqlen, bs, heads_per_rank, head_dim)
    # [P, seq/P, bs, H/P, dim] → [bs, seq/P, P, H/P, dim] (reverse transpose(0, 2))
    output = transposed.transpose(0, 2).contiguous().reshape(bs, shard_seqlen, heads_full, head_dim)

    if fine_grained_profiling:
        stack_time = (time.perf_counter() - stack_start) * 1000
        phase1_time = (time.perf_counter() - phase1_start) * 1000

        profiler.record_all_to_all(
            input_shape=recv_phase2.shape,
            output_shape=output.shape,
            time_ms=phase1_time,
            layer_name="hierarchical_backward_phase1_intra_gpu_p2p",
            bytes_per_element=recv_phase2.element_size(),
            process_group=group
        )
        profiler.record_all_to_all(
            input_shape=send_back.shape,
            output_shape=recv.shape,
            time_ms=p2p_time,
            layer_name="hierarchical_backward_phase1_p2p_exchange",
            bytes_per_element=send_back.element_size(),
            process_group=group
        )
        profiler.record_all_to_all(
            input_shape=send_back.shape,
            output_shape=recv.shape,
            time_ms=p2p_sync_time,
            layer_name="hierarchical_backward_phase1_xpu_sync",
            bytes_per_element=send_back.element_size(),
            process_group=group
        )
        profiler.record_all_to_all(
            input_shape=per_gpu.shape,
            output_shape=output.shape,
            time_ms=stack_time,
            layer_name="hierarchical_backward_phase1_reconstruct",
            bytes_per_element=per_gpu.element_size(),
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
