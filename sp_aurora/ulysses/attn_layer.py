# Copyright (c) Microsoft Corporation and Jiarui Fang
# SPDX-License-Identifier: Apache-2.0
# Adapted for Intel GPU support

import os
import time
import torch
from typing import Any, Optional, Tuple
from torch import Tensor
import torch.distributed as dist
import torch.nn.functional as F
from ..comm.all_to_all import SeqAllToAll4D
from ..profiling.all_to_all_profiler import get_global_profiler, PROFILING_DISABLED
from enum import Enum

# Environment variable to enable SDPA profiling (ignored if PROFILING_DISABLED)
SDPA_PROFILING_ENABLED = (
    not PROFILING_DISABLED and
    os.environ.get('SP_AURORA_PROFILE_SDPA', 'false').lower() in ['true', '1', 'yes']
)

try:
    import intel_extension_for_pytorch as ipex
    IPEX_AVAILABLE = True
except ImportError:
    IPEX_AVAILABLE = False


class AttnType(str, Enum):
    """Attention implementation types.
    
    Compatible with yunchang's AttnType enum. Flash Attention variants
    use PyTorch's scaled_dot_product_attention.
    """
    TORCH = "torch"
    INTEL_SYCL = "intel_sycl"
    INTEL_ONEDNN = "intel_onednn"
    # Yunchang compatibility - use PyTorch SDPA
    FA = "flash_attn"  # Uses torch.nn.functional.scaled_dot_product_attention
    FA3 = "flash_attn_3"  # Uses torch.nn.functional.scaled_dot_product_attention


def select_flash_attn_impl(attn_type: AttnType):
    """Select the appropriate attention implementation based on the type.
    
    Compatible with yunchang's select_flash_attn_impl API.
    """
    
    # Map yunchang flash attention types to PyTorch SDPA
    if attn_type in (AttnType.FA, AttnType.FA3):
        def sdpa_attn_fn(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False,
                        window_size=(-1, -1), softcap=0.0, alibi_slopes=None,
                        deterministic=False, return_attn_probs=False):
            """PyTorch scaled_dot_product_attention wrapper.

            Handles [B, S, H, D] input format and transposes to SDPA's expected
            [B, H, S, D] format.
            """
            if softmax_scale is None:
                softmax_scale = q.shape[-1] ** -0.5

            # Input is [B, S, H, D], SDPA expects [B, H, S, D]
            q_t = q.transpose(1, 2)
            k_t = k.transpose(1, 2)
            v_t = v.transpose(1, 2)

            # Apply scaling to query
            q_scaled = q_t * softmax_scale

            # Use PyTorch's optimized SDPA
            out = F.scaled_dot_product_attention(
                q_scaled, k_t, v_t,
                attn_mask=None,
                dropout_p=dropout_p if not deterministic else 0.0,
                is_causal=causal,
                scale=1.0  # Already scaled q
            )

            # Transpose output back: [B, H, S, D] -> [B, S, H, D]
            out = out.transpose(1, 2)

            if return_attn_probs:
                # SDPA doesn't return attention probs, return None as placeholder
                return out, None
            return out

        return sdpa_attn_fn
    
    elif attn_type == AttnType.INTEL_SYCL:
        try:
            from sp_aurora.intel_flash_attn_sycl import (
                intel_flash_attention_forward,
                intel_flash_attention_backward
            )
            
            def attn_fn(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, 
                       window_size=(-1, -1), softcap=0.0, alibi_slopes=None, 
                       deterministic=False, return_attn_probs=False):
                if softmax_scale is None:
                    softmax_scale = q.shape[-1] ** -0.5
                
                out, lse = intel_flash_attention_forward(
                    q, k, v,
                    softmax_scale=softmax_scale,
                    dropout_p=dropout_p,
                    causal=causal,
                    window_size=window_size,
                    alibi_slopes=alibi_slopes,
                    deterministic=deterministic
                )
                
                if return_attn_probs:
                    return out, lse
                return out
            
            return attn_fn
        except ImportError:
            pass
    
    # Default to PyTorch SDPA
    def pytorch_attn_fn(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False,
                       window_size=(-1, -1), softcap=0.0, alibi_slopes=None,
                       deterministic=False, return_attn_probs=False):
        """PyTorch SDPA wrapper that handles [B, S, H, D] input format.

        F.scaled_dot_product_attention expects [B, H, S, D] format, so we need to
        transpose the input and output tensors.
        """
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5

        # Input is [B, S, H, D], SDPA expects [B, H, S, D]
        # Transpose: (0, 1, 2, 3) -> (0, 2, 1, 3)
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q_t, k_t, v_t,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale
        )

        # Transpose output back: [B, H, S, D] -> [B, S, H, D]
        out = out.transpose(1, 2)

        if return_attn_probs:
            # Calculate LSE for compatibility (use transposed tensors)
            batch_size, num_heads, seq_len, head_dim = q_t.shape
            scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * softmax_scale
            if causal:
                causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=scores.device), diagonal=1).bool()
                scores.masked_fill_(causal_mask, float('-inf'))
            lse = torch.logsumexp(scores, dim=-1, keepdim=True)
            return out, lse

        return out

    return pytorch_attn_fn


class UlyssesAttention(torch.nn.Module):
    """
    Ulysses Attention module for sequence parallel attention computation.
    
    This module redistributes sequences across GPUs using all-to-all communication,
    computes local attention, then redistributes back.
    
    Arguments:
        sequence_process_group (ProcessGroup): sequence parallel process group
        scatter_idx (int): scatter_idx for all2all comm (default: 2)
        gather_idx (int): gather_idx for all2all comm (default: 1)
        use_sync (bool): whether to synchronize after all-to-all
        attn_type (AttnType): attention implementation type
    """
    
    def __init__(
        self,
        sequence_process_group: dist.ProcessGroup = None,
        scatter_idx: int = 2,
        gather_idx: int = 1,
        use_sync: bool = False,
        attn_type: AttnType = AttnType.TORCH,
    ) -> None:
        super(UlyssesAttention, self).__init__()
        self.spg = sequence_process_group
        self.scatter_idx = scatter_idx
        self.gather_idx = gather_idx
        self.use_sync = use_sync
        self.attn_type = attn_type
        
        # Auto-detect device and select appropriate implementation
        if IPEX_AVAILABLE and hasattr(torch, 'xpu') and torch.xpu.is_available():
            device = torch.device("xpu")
            gpu_name = torch.xpu.get_device_properties(device).name
            
            # Try to use Intel SYCL implementation if available
            if attn_type == AttnType.TORCH:
                try:
                    from sp_aurora.intel_flash_attn_sycl import intel_flash_attention_forward
                    self.attn_type = AttnType.INTEL_SYCL
                except ImportError:
                    pass
        
        self.attn_fn = select_flash_attn_impl(self.attn_type)
    
    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        dropout_p: float = 0.0,
        softmax_scale: Optional[float] = None,
        causal: bool = False,
        window_size: Tuple[int, int] = (-1, -1),
        softcap: float = 0.0,
        alibi_slopes: Optional[Tensor] = None,
        deterministic: bool = False,
        return_attn_probs: bool = False,
        *args: Any
    ) -> Tensor:
        """
        Forward pass of Ulysses attention.
        
        Arguments:
            query (Tensor): query input to the layer (bs, seq_len/P, num_heads, head_dim)
            key (Tensor): key input to the layer
            value (Tensor): value input to the layer
            dropout_p: dropout probability
            softmax_scale: scale factor for softmax
            causal: whether to apply causal masking
            window_size: local attention window size
            softcap: softmax capping value
            alibi_slopes: ALiBi slopes for position bias
            deterministic: whether to use deterministic algorithms
            return_attn_probs: whether to return attention probabilities
            
        Returns:
            output (Tensor): context output (bs, seq_len/P, num_heads, head_dim)
        """
        # Handle single GPU case
        if not dist.is_initialized() or dist.get_world_size(self.spg) == 1:
            return self.attn_fn(
                query, key, value,
                dropout_p=dropout_p,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=window_size,
                softcap=softcap,
                alibi_slopes=alibi_slopes,
                deterministic=deterministic,
                return_attn_probs=return_attn_probs,
            )
        
        # All-to-all to redistribute tensors
        # (bs, seq_len/P, num_heads, head_dim) -> (bs, seq_len, num_heads/P, head_dim)
        q = SeqAllToAll4D.apply(self.spg, query, self.scatter_idx, self.gather_idx, self.use_sync)
        k = SeqAllToAll4D.apply(self.spg, key, self.scatter_idx, self.gather_idx, self.use_sync)
        v = SeqAllToAll4D.apply(self.spg, value, self.scatter_idx, self.gather_idx, self.use_sync)
        
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5

        # Compute local attention with optional profiling
        if SDPA_PROFILING_ENABLED:
            # Synchronize before timing for accurate measurement on XPU
            if hasattr(torch, 'xpu') and torch.xpu.is_available():
                torch.xpu.synchronize()

            sdpa_start = time.perf_counter()

            context_layer = self.attn_fn(
                q, k, v,
                dropout_p=dropout_p,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=window_size,
                softcap=softcap,
                alibi_slopes=alibi_slopes,
                deterministic=deterministic,
                return_attn_probs=return_attn_probs,
            )

            # Synchronize after for accurate timing
            if hasattr(torch, 'xpu') and torch.xpu.is_available():
                torch.xpu.synchronize()

            sdpa_end = time.perf_counter()
            sdpa_time_ms = (sdpa_end - sdpa_start) * 1000

            # Record SDPA timing using global profiler
            profiler = get_global_profiler()
            profiler.record_all_to_all(
                input_shape=tuple(q.shape),
                output_shape=tuple(q.shape),
                time_ms=sdpa_time_ms,
                layer_name="sdpa_core_attention",
                bytes_per_element=q.element_size(),
                process_group=self.spg
            )
        else:
            context_layer = self.attn_fn(
                q, k, v,
                dropout_p=dropout_p,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=window_size,
                softcap=softcap,
                alibi_slopes=alibi_slopes,
                deterministic=deterministic,
                return_attn_probs=return_attn_probs,
            )

        if isinstance(context_layer, tuple):
            context_layer = context_layer[0]

        # All-to-all to redistribute back
        # (bs, seq_len, num_heads/P, head_dim) -> (bs, seq_len/P, num_heads, head_dim)
        output = SeqAllToAll4D.apply(
            self.spg, context_layer, self.gather_idx, self.scatter_idx, self.use_sync
        )

        return output


class HierarchicalUlyssesAttention(UlyssesAttention):
    """
    Hierarchical Ulysses Attention optimized for Aurora GPU topology.

    Extends UlyssesAttention with hierarchical all-to-all communication
    that exploits fast intra-GPU links and parallelizes inter-GPU transfers.

    Optionally supports async computation overlap when enabled.

    Arguments:
        sequence_process_group (ProcessGroup): sequence parallel process group
        scatter_idx (int): scatter_idx for all2all comm (default: 2)
        gather_idx (int): gather_idx for all2all comm (default: 1)
        use_sync (bool): whether to synchronize after all-to-all
        attn_type (AttnType): attention implementation type
        tiles_per_gpu (int): number of tiles per GPU (default: 2 for Aurora)
        enable_async_overlap (bool): enable async computation overlap (default: False)
    """

    def __init__(
        self,
        sequence_process_group: dist.ProcessGroup = None,
        scatter_idx: int = 2,
        gather_idx: int = 1,
        use_sync: bool = False,
        attn_type: AttnType = AttnType.TORCH,
        tiles_per_gpu: int = 2,
        enable_async_overlap: bool = False,
    ) -> None:
        super().__init__(
            sequence_process_group, scatter_idx, gather_idx, use_sync, attn_type
        )
        self.tiles_per_gpu = tiles_per_gpu
        self.enable_async_overlap = enable_async_overlap

        # Import hierarchical components
        from sp_aurora.comm.hierarchical_alltoall import hierarchical_ulysses_alltoall_4D
        from sp_aurora.comm.async_alltoall import AsyncHierarchicalAllToAll
        from sp_aurora.globals import (
            get_tile_groups,
            get_cross_gpu_groups,
            setup_hierarchical_process_groups,
        )

        self.hierarchical_alltoall_fn = hierarchical_ulysses_alltoall_4D
        self.async_alltoall_cls = AsyncHierarchicalAllToAll

        # Setup hierarchical process groups if not already done
        try:
            setup_hierarchical_process_groups(
                tiles_per_gpu=tiles_per_gpu,
                process_group=sequence_process_group,
                
            )
            self.tile_groups = get_tile_groups()
            self.cross_gpu_groups = get_cross_gpu_groups()
        except Exception:
            # Fallback if hierarchical setup fails
            self.tile_groups = None
            self.cross_gpu_groups = None

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        dropout_p: float = 0.0,
        softmax_scale: Optional[float] = None,
        causal: bool = False,
        window_size: Tuple[int, int] = (-1, -1),
        softcap: float = 0.0,
        alibi_slopes: Optional[Tensor] = None,
        deterministic: bool = False,
        return_attn_probs: bool = False,
        *args: Any
    ) -> Tensor:
        """
        Forward pass with hierarchical all-to-all communication.

        Arguments:
            query (Tensor): query input (bs, seq_len/P, num_heads, head_dim)
            key (Tensor): key input
            value (Tensor): value input
            [other args same as UlyssesAttention]

        Returns:
            output (Tensor): context output (bs, seq_len/P, num_heads, head_dim)
        """
        # Handle single GPU case - use parent implementation
        if not dist.is_initialized() or dist.get_world_size(self.spg) == 1:
            return super().forward(
                query, key, value, dropout_p, softmax_scale, causal,
                window_size, softcap, alibi_slopes, deterministic,
                return_attn_probs, *args
            )

        # Use hierarchical all-to-all for forward redistribution
        # (bs, seq_len/P, num_heads, head_dim) -> (bs, seq_len, num_heads/P, head_dim)
        if self.enable_async_overlap and self.cross_gpu_groups is not None:
            # V-First async optimization: overlap V's P2P with Q/K processing
            from sp_aurora.comm.hierarchical_alltoall import (
                hierarchical_phase1_async,
                hierarchical_batched_qkv_alltoall,
            )
            v_handle = hierarchical_phase1_async(
                value, self.scatter_idx, self.gather_idx, self.spg,
                self.use_sync, self.tiles_per_gpu, self.cross_gpu_groups,
            )
            q, k, v = hierarchical_batched_qkv_alltoall(
                query, key, v_handle, self.scatter_idx, self.gather_idx,
                self.spg, self.use_sync, self.tiles_per_gpu, self.cross_gpu_groups,
            )
        else:
            # Standard synchronous hierarchical all-to-all
            q = self.hierarchical_alltoall_fn(
                query, self.scatter_idx, self.gather_idx, self.spg, self.use_sync,
                self.tiles_per_gpu, self.tile_groups, self.cross_gpu_groups
            )
            k = self.hierarchical_alltoall_fn(
                key, self.scatter_idx, self.gather_idx, self.spg, self.use_sync,
                self.tiles_per_gpu, self.tile_groups, self.cross_gpu_groups
            )
            v = self.hierarchical_alltoall_fn(
                value, self.scatter_idx, self.gather_idx, self.spg, self.use_sync,
                self.tiles_per_gpu, self.tile_groups, self.cross_gpu_groups
            )

        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5

        # Compute local attention with optional profiling
        if SDPA_PROFILING_ENABLED:
            # Synchronize before timing for accurate measurement on XPU
            if hasattr(torch, 'xpu') and torch.xpu.is_available():
                torch.xpu.synchronize()

            sdpa_start = time.perf_counter()

            context_layer = self.attn_fn(
                q, k, v,
                dropout_p=dropout_p,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=window_size,
                softcap=softcap,
                alibi_slopes=alibi_slopes,
                deterministic=deterministic,
                return_attn_probs=return_attn_probs,
            )

            # Synchronize after for accurate timing
            if hasattr(torch, 'xpu') and torch.xpu.is_available():
                torch.xpu.synchronize()

            sdpa_end = time.perf_counter()
            sdpa_time_ms = (sdpa_end - sdpa_start) * 1000

            # Record SDPA timing using global profiler
            profiler = get_global_profiler()
            profiler.record_all_to_all(
                input_shape=tuple(q.shape),
                output_shape=tuple(q.shape),
                time_ms=sdpa_time_ms,
                layer_name="sdpa_core_attention_hierarchical",
                bytes_per_element=q.element_size(),
                process_group=self.spg
            )
        else:
            context_layer = self.attn_fn(
                q, k, v,
                dropout_p=dropout_p,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=window_size,
                softcap=softcap,
                alibi_slopes=alibi_slopes,
                deterministic=deterministic,
                return_attn_probs=return_attn_probs,
            )

        if isinstance(context_layer, tuple):
            context_layer = context_layer[0]

        # Hierarchical all-to-all to redistribute back
        # (bs, seq_len, num_heads/P, head_dim) -> (bs, seq_len/P, num_heads, head_dim)
        output = self.hierarchical_alltoall_fn(
            context_layer, self.gather_idx, self.scatter_idx, self.spg, self.use_sync,
            self.tiles_per_gpu, self.tile_groups, self.cross_gpu_groups
        )

        return output