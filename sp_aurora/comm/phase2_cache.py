# Phase 2 Cache Optimization Module
# This module provides caching functionality for the second phase of hierarchical all-to-all.
# Supports V_MAJOR (V-based L1 diff) and EMBEDDING modes via XDIT_PHASE2_CACHE_MAJOR.
#
# ╔══════════════════════════════════════════════════════════════════════════════════════════════╗
# ║                HIERARCHICAL ALL-TO-ALL V-MAJOR CACHE OPTIMIZATION (v3)                      ║
# ║                                                                                              ║
# ║  Configuration: XDIT_PHASE2_CACHE_ENABLED=true, XDIT_PHASE2_CACHE_MAJOR=V                   ║
# ║                 XDIT_PHASE2_CACHE_RATIO=0.9  (fixed) or 0.7-0.95 (floating linear ramp)    ║
# ║                 WARMUP=5, FORCE_FULL_SYNC=10, NUM_INFERENCE_STEPS=50                        ║
# ║                                                                                              ║
# ║  Entry point: v_major_hierarchical_alltoall(query, key, value, layer_id, ulysses_pg, ...)    ║
# ║  Called ONCE per layer per timestep with all three Q, K, V tensors.                          ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════════╝
#
# ┌─────────────────────────────────────────────────────────────────────────────────────────────┐
# │ INPUT                                                                                        │
# │                                                                                              │
# │   query, key, value: [bs, shard_seqlen, heads_per_rank, head_dim]                           │
# │                      Example: [1, 6144, 4, 128]  (for FLUX with SP=6)                      │
# │                                                                                              │
# │   Optional: v_handle (from V-First async P2P started earlier)                               │
# └─────────────────────────────────────────────────────────────────────────────────────────────┘
#                                            │
#                                            ▼
# ┌─────────────────────────────────────────────────────────────────────────────────────────────┐
# │ DECISION POINT: should_use_cache()                                                          │
# ├─────────────────────────────────────────────────────────────────────────────────────────────┤
# │                                                                                              │
# │   Uses _step_in_run() = timestep % num_inference_steps  (periodic across runs)              │
# │   Returns TRUE if: enabled AND step >= warmup AND NOT force_full_sync step                  │
# │   At run boundaries (_is_new_run_start): invalidates stale cache from previous image        │
# │                                                                                              │
# │   Timeline (num_inference_steps=10, warmup=3, force_full_sync=5):                           │
# │     step:   0     1     2     3     4     5     6     7     8     9                         │
# │             ───── ───── ───── ───── ───── ───── ───── ───── ───── ─────                    │
# │             FULL  FULL  FULL  CACHE CACHE FULL  CACHE CACHE CACHE CACHE                    │
# │             warm  warm  warm              sync                                              │
# │                                                                                              │
# │   Floating cache_ratio (e.g., "0.7-0.95"):                                                  │
# │     step 3: ratio=0.7  → 30% active     (most communication, best quality)                 │
# │     step 6: ratio=0.83 → 17% active                                                        │
# │     step 9: ratio=0.95 →  5% active     (least communication, fastest)                     │
# │     progress = (step - warmup) / (num_inference_steps - 1 - warmup)                         │
# │     ratio   = ratio_start + progress * (ratio_end - ratio_start)                            │
# │                                                                                              │
# └─────────────────────────────────────────────────────────────────────────────────────────────┘
#                         │                                           │
#           ┌─────────────┘                                           └─────────────┐
#           ▼                                                                       ▼
# ┌────────────────────────────────────────────┐ ┌──────────────────────────────────────────────┐
# │ WARMUP PATH (Full All-to-All)              │ │ CACHED PATH (V-Major Active-Only)             │
# │ ts < warmup OR force_full_sync             │ │ ts >= warmup AND NOT force_full_sync          │
# ├────────────────────────────────────────────┤ ├──────────────────────────────────────────────┤
# │                                            │ │                                              │
# │  Phase 1: all_gather Q+K+V between tiles   │ │  STEP 1: V PHASE 1 (full allgather)         │
# │  ┌──────────────────────────────────────┐  │ │  ┌────────────────────────────────────────┐ │
# │  │ (V-First: V via async handle,       │  │ │  │ (V-First: complete v_handle)            │ │
# │  │  else: batch Q+K+V all_gather)      │  │ │  │ (else: V all_gather_into_tensor async,  │ │
# │  │                                     │  │ │  │  prepare Q+K keep/send while V flies)   │ │
# │  │ q_p1,k_p1,v_p1: 6D tensors         │  │ │  │                                        │ │
# │  │  [num_gpus, 2, seq, bs, heads, dim] │  │ │  │ v_p1: [num_gpus,2,seq,bs,heads,dim]    │ │
# │  └──────────────────────────────────────┘  │ │  └────────────────────────────────────────┘ │
# │                                            │ │                                              │
# │  Phase 2: full all-to-all (cross-GPU)      │ │  STEP 2: ACTIVE INDEX COMPUTATION           │
# │  ┌──────────────────────────────────────┐  │ │  ┌────────────────────────────────────────┐ │
# │  │ q_p2 = _phase2_full(q_p1)           │  │ │  │ L1 diff: (v_p1 - cached_V_pre).abs()  │ │
# │  │ k_p2 = _phase2_full(k_p1)           │  │ │  │ diff_per_token = diff.sum(all but seq) │ │
# │  │ v_p2 = _phase2_full(v_p1)           │  │ │  │ my_active = topk(diff, num_active)     │ │
# │  └──────────────────────────────────────┘  │ │  │ all_active = all_gather(my_active,     │ │
# │                                            │ │  │              cross_gpu_group)           │ │
# │  Phase 3: reshape 6D → 4D                  │ │  │ Shape: [world_size, num_active]        │ │
# │  ┌──────────────────────────────────────┐  │ │  └────────────────────────────────────────┘ │
# │  │ q_out = _phase3(q_p2)  → 4D output  │  │ │                                              │
# │  │ k_out = _phase3(k_p2)  → 4D output  │  │ │  STEP 3: Q+K ACTIVE-ONLY PHASE 1            │
# │  │ v_out = _phase3(v_p2)  → 4D output  │  │ │  ┌────────────────────────────────────────┐ │
# │  │                                     │  │ │  │ Extract active positions from Q+K:      │ │
# │  │ [bs, total_seqlen, heads/rank, dim] │  │ │  │  qk_all = stack([q_keep, q_send,       │ │
# │  │ [1,  36864,        4,         128]  │  │ │  │                  k_keep, k_send])       │ │
# │  └──────────────────────────────────────┘  │ │  │  qk_active = qk_all[:,:,my_active,...] │ │
# │                                            │ │  │                                        │ │
# │  Cache init: store for next timestep       │ │  │ all_gather active Q+K between tiles    │ │
# │  ┌──────────────────────────────────────┐  │ │  │  (small message: only num_active pos)  │ │
# │  │ cached_V_pre = v_p1    (6D, for diff)│  │ │  │                                        │ │
# │  │ cached_Q_4d  = q_out   (4D output)  │  │ │  │ q_p1_active, k_p1_active: 6D active   │ │
# │  │ cached_K_4d  = k_out   (4D output)  │  │ │  │  [num_gpus, 2, num_active, bs, h, d]  │ │
# │  │ cached_V_4d  = v_out   (4D output)  │  │ │  └────────────────────────────────────────┘ │
# │  └──────────────────────────────────────┘  │ │                                              │
# │                                            │ │  STEP 4: ACTIVE-ONLY PHASE 2 (cross-GPU)    │
# └────────────────────────────────────────────┘ │  ┌────────────────────────────────────────┐ │
#                                                │  │ q_active_recv = _phase2_active_only(   │ │
#                                                │  │                   q_p1_active)         │ │
#                                                │  │ k_active_recv = _phase2_active_only(   │ │
#                                                │  │                   k_p1_active)         │ │
#                                                │  │ v_active_recv = _phase2_active_only(   │ │
#                                                │  │                   v_p1, my_active)     │ │
#                                                │  │                                        │ │
#                                                │  │ Floating: 30% early → 5% late in run!  │ │
#                                                │  └────────────────────────────────────────┘ │
#                                                │                                              │
#                                                │  STEP 5: SCATTER INTO 4D CACHE              │
#                                                │  ┌────────────────────────────────────────┐ │
#                                                │  │ _scatter_active_to_4d(                 │ │
#                                                │  │   cached_Q_4d, q_active_recv,          │ │
#                                                │  │   all_active)                          │ │
#                                                │  │ _scatter_active_to_4d(                 │ │
#                                                │  │   cached_K_4d, k_active_recv,          │ │
#                                                │  │   all_active)                          │ │
#                                                │  │ _scatter_active_to_4d(                 │ │
#                                                │  │   cached_V_4d, v_active_recv,          │ │
#                                                │  │   all_active)                          │ │
#                                                │  │                                        │ │
#                                                │  │ 6D active_recv → 4D seq positions,     │ │
#                                                │  │ written in-place into cached 4D tensor. │ │
#                                                │  │ Stale positions preserved from prev ts. │ │
#                                                │  └────────────────────────────────────────┘ │
#                                                │                                              │
#                                                │  Update V_pre cache (ref swap, no copy):     │
#                                                │    cached_V_pre = v_p1                       │
#                                                │                                              │
#                                                │  Return: cached_Q_4d, cached_K_4d,           │
#                                                │          cached_V_4d (in-place updated)      │
#                                                └──────────────────────────────────────────────┘
#
# ╔══════════════════════════════════════════════════════════════════════════════════════════════╗
# ║ V_MAJOR_compute_active_indices() - INDEX COMPUTATION DETAIL                                  ║
# ╠══════════════════════════════════════════════════════════════════════════════════════════════╣
# ║                                                                                              ║
# ║   Input:  current_v  [6, 2, 6144, 1, 4, 128]  ← This timestep's V Phase 1 output           ║
# ║           cached_v   [6, 2, 6144, 1, 4, 128]  ← Previous timestep's V Phase 1 output       ║
# ║                                                                                              ║
# ║   ┌────────────────────────────────────────────────────────────────────────────────────────┐║
# ║   │  1. diff = (current_v - cached_v).abs()                                                │║
# ║   │     Shape: [6, 2, 6144, 1, 4, 128]                                                     │║
# ║   │                                                                                         │║
# ║   │  2. diff_per_token = diff.sum(dim=(0,1,3,4,5))                                         │║
# ║   │     Shape: [6144]  ← L1 diff aggregated per sequence position                          │║
# ║   │                                                                                         │║
# ║   │  3. num_active = int(6144 * (1 - ratio)) where ratio = get_current_cache_ratio()        │║
# ║   │     e.g., ratio=0.9 → 614 active (10% fresh), ratio=0.7 → 1843 active (30% fresh)   │║
# ║   │                                                                                         │║
# ║   │  4. _, top_indices = torch.topk(diff_per_token, num_active, largest=True)              │║
# ║   │     Select tokens with LARGEST diff (most changed)                                     │║
# ║   │                                                                                         │║
# ║   │  5. my_active = top_indices.sort().values                                              │║
# ║   │     Shape: [num_active]                                                                 │║
# ║   │                                                                                         │║
# ║   │  6. all_active = all_gather(my_active, cross_gpu_group)                                │║
# ║   │     Shape: [world_size, num_active] = [6, num_active]                                  │║
# ║   └────────────────────────────────────────────────────────────────────────────────────────┘║
# ║                                                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════════╝
#
# ╔══════════════════════════════════════════════════════════════════════════════════════════════╗
# ║ CACHE STATE (Phase2CacheState) - KEY ATTRIBUTES                                              ║
# ╠══════════════════════════════════════════════════════════════════════════════════════════════╣
# ║                                                                                              ║
# ║   Cache Key: "vmajor_layer{layer_id}"                                                       ║
# ║              (e.g., "vmajor_layer11")                                                        ║
# ║                                                                                              ║
# ║   ┌─────────────────────────────────────────────────────────────────────────────────────┐   ║
# ║   │ Configuration                                                                        │   ║
# ║   │   enabled: bool                      # From XDIT_PHASE2_CACHE_ENABLED               │   ║
# ║   │   cache_ratio: float                 # Current effective ratio (updated per step)    │   ║
# ║   │   cache_ratio_start: float           # From XDIT_PHASE2_CACHE_RATIO start (0.7)     │   ║
# ║   │   cache_ratio_end: float             # From XDIT_PHASE2_CACHE_RATIO end (0.95)      │   ║
# ║   │   num_inference_steps: int           # From XDIT_NUM_INFERENCE_STEPS (50)            │   ║
# ║   │   warmup_steps: int                  # From XDIT_PHASE2_CACHE_WARMUP (3)            │   ║
# ║   │   force_full_sync_interval: int      # From XDIT_PHASE2_CACHE_FORCE_FULL_SYNC (5)   │   ║
# ║   ├─────────────────────────────────────────────────────────────────────────────────────┤   ║
# ║   │ Timestep State                                                                       │   ║
# ║   │   timestep: int                      # Global diffusion step counter                 │   ║
# ║   │   _step_in_run(): int                # timestep % num_inference_steps (periodic)     │   ║
# ║   │   _is_new_run_start(): bool          # True at first step of 2nd+ inference run     │   ║
# ║   │   get_current_cache_ratio(): float   # Linear interpolation over sparse steps       │   ║
# ║   ├─────────────────────────────────────────────────────────────────────────────────────┤   ║
# ║   │ Cached Tensors                                                                       │   ║
# ║   │   cached_V_pre: Tensor               # 6D V Phase 1 output for L1 diff (next ts)    │   ║
# ║   │   cached_Q_4d: Tensor                # 4D Q output (in-place updated on cached ts)  │   ║
# ║   │   cached_K_4d: Tensor                # 4D K output (in-place updated on cached ts)  │   ║
# ║   │   cached_V_4d: Tensor                # 4D V output (in-place updated on cached ts)  │   ║
# ║   └─────────────────────────────────────────────────────────────────────────────────────┘   ║
# ║                                                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════════╝
#
# ╔══════════════════════════════════════════════════════════════════════════════════════════════╗
# ║ PROFILING TAGS                                                                               ║
# ╠══════════════════════════════════════════════════════════════════════════════════════════════╣
# ║                                                                                              ║
# ║   Warmup path:                                                                               ║
# ║     vmajor_warmup_phase1_allgather     Q+K+V tile all_gather (or V-First variant)           ║
# ║     vmajor_warmup_phase2_alltoall      Full cross-GPU all-to-all for Q,K,V                  ║
# ║     vmajor_warmup_phase3_reshape       6D → 4D reconstruction                                ║
# ║     vmajor_warmup_cache_update         Store 6D V_pre + 4D Q/K/V outputs                    ║
# ║                                                                                              ║
# ║   Cached path:                                                                               ║
# ║     vmajor_cached_v_phase1_allgather         V full tile all_gather (or vfirst_complete)    ║
# ║     vmajor_cached_active_index_compute       L1 diff + topk + cross-GPU index all_gather    ║
# ║     vmajor_cached_qk_phase1_active_allgather Q+K active-only tile all_gather (small msg)   ║
# ║     vmajor_cached_phase2_active_alltoall     Active-only cross-GPU all-to-all for Q,K,V    ║
# ║     vmajor_cached_4d_scatter                 Scatter 6D active results into 4D cache        ║
# ║                                                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════════╝

import os
import time
import threading
from dataclasses import dataclass
from typing import Optional, Dict, List, Any, Tuple
import torch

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

# ============================================================================
# Configuration Environment Variables
# ============================================================================
# PHASE2_CACHE_ENABLED: Enable phase 2 caching (default: false)
# PHASE2_CACHE_RATIO: Fraction of tokens to select as active (default: 0.5)
# PHASE2_CACHE_WARMUP: Number of warmup steps before caching (default: 2)
# PHASE2_CACHE_FORCE_FULL_SYNC: Force full synchronization interval (default: 0)
# PHASE2_CACHE_PROFILE: Enable profiling (default: false)


# ============================================================================
# Thread-local State Management
# ============================================================================
_thread_local = threading.local()


def set_current_layer_id(layer_id: int) -> None:
    """Set the current layer ID for cache mapping."""
    _thread_local.layer_id = layer_id


def get_current_layer_id() -> Optional[int]:
    """Get the current layer ID for cache mapping."""
    return getattr(_thread_local, 'layer_id', None)


def clear_current_layer_id() -> None:
    """Clear the current layer ID."""
    if hasattr(_thread_local, 'layer_id'):
        delattr(_thread_local, 'layer_id')


def set_current_tensor_type(tensor_type: str) -> None:
    """Set the current tensor type (Q, K, or V) for Q_MAJOR caching."""
    _thread_local.tensor_type = tensor_type


def get_current_tensor_type() -> Optional[str]:
    """Get the current tensor type for Q_MAJOR caching."""
    return getattr(_thread_local, 'tensor_type', None)


def clear_current_tensor_type() -> None:
    """Clear the current tensor type."""
    if hasattr(_thread_local, 'tensor_type'):
        delattr(_thread_local, 'tensor_type')


def set_current_active_indices(
    indices: Optional[torch.Tensor],
    sparse_tile_indices: Optional[torch.Tensor] = None,
    tensor_type: Optional[str] = None,
) -> None:
    """Set the current active indices for compatibility.

    Args:
        indices: Active token indices tensor
        sparse_tile_indices: Sparse tile indices for hierarchical communication
        tensor_type: Type of tensor ('Q', 'K', or 'V')
    """
    _thread_local.active_indices = indices
    _thread_local.sparse_tile_indices = sparse_tile_indices
    if tensor_type is not None:
        _thread_local.tensor_type = tensor_type


def get_current_active_indices() -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Get the current active indices and sparse tile indices."""
    return (
        getattr(_thread_local, 'active_indices', None),
        getattr(_thread_local, 'sparse_tile_indices', None),
    )


def clear_current_active_indices() -> None:
    """Clear the current active indices."""
    if hasattr(_thread_local, 'active_indices'):
        delattr(_thread_local, 'active_indices')
    if hasattr(_thread_local, 'sparse_tile_indices'):
        delattr(_thread_local, 'sparse_tile_indices')


# ============================================================================
# Configuration Getters
# ============================================================================
def _get_env(name: str, default: str) -> str:
    """Get environment variable, checking XDIT_ prefix first."""
    return os.environ.get(f'XDIT_{name}', os.environ.get(name, default))


def get_phase2_cache_enabled() -> bool:
    """Check if phase 2 caching is enabled."""
    return _get_env('PHASE2_CACHE_ENABLED', 'false').lower() in ['true', '1', 'yes']


def get_phase2_cache_ratio() -> Tuple[float, float]:
    """Get the cache ratio. Returns (start, end) tuple.

    Formats:
        "0.9"       -> fixed ratio (0.9, 0.9)
        "0.7-1.0"   -> linear ramp from 0.7 to 1.0 over sparse steps
    """
    val = _get_env('PHASE2_CACHE_RATIO', '0.5')
    if '-' in val:
        parts = val.split('-', 1)
        return (float(parts[0]), float(parts[1]))
    r = float(val)
    return (r, r)


def get_phase2_cache_warmup() -> int:
    """Get the number of warmup steps before caching."""
    return int(_get_env('PHASE2_CACHE_WARMUP', '2'))


def get_phase2_cache_force_full_sync() -> int:
    """Get the force full sync interval (0 = disabled)."""
    val = _get_env('PHASE2_CACHE_FORCE_FULL_SYNC', '0')
    # Handle both numeric and boolean values
    if val.lower() in ['true', 'yes']:
        return 1  # Force sync every step
    elif val.lower() in ['false', 'no']:
        return 0  # Disabled
    else:
        return int(val)  # Numeric interval


def get_phase2_cache_profile() -> bool:
    """Check if profiling is enabled."""
    return _get_env('PHASE2_CACHE_PROFILE', 'false').lower() in ['true', '1', 'yes']


def is_phase2_cache_enabled() -> bool:
    """Alias for get_phase2_cache_enabled."""
    return get_phase2_cache_enabled()


def get_phase2_cache_major() -> str:
    """Get the phase 2 cache major mode ('V' or 'EMBEDDING')."""
    return _get_env('PHASE2_CACHE_MAJOR', 'V').upper()


def is_v_major_enabled() -> bool:
    """Check if V_MAJOR mode is enabled."""
    enabled = get_phase2_cache_enabled()
    mode = get_phase2_cache_major()
    return enabled and mode == 'V'


def print_phase2_cache_config(rank: Optional[int] = None) -> None:
    """Print the current phase 2 cache configuration.

    Args:
        rank: If provided, only print on rank 0 to avoid duplicate output.
              If None, always print (backward compatible).
    """
    if rank is not None and rank != 0:
        return
    ratio_start, ratio_end = get_phase2_cache_ratio()
    num_inf_steps = int(_get_env('NUM_INFERENCE_STEPS', '0'))
    print(f"Phase 2 Cache Configuration:")
    print(f"  Enabled: {get_phase2_cache_enabled()}")
    print(f"  Mode: {get_phase2_cache_major()}")
    if ratio_start == ratio_end:
        print(f"  Cache Ratio: {ratio_start} (fixed)")
    else:
        print(f"  Cache Ratio: {ratio_start} -> {ratio_end} (linear ramp, num_inference_steps={num_inf_steps or 'auto'})")
    print(f"  Warmup: {get_phase2_cache_warmup()}")
    print(f"  Force Full Sync: {get_phase2_cache_force_full_sync()}")
    print(f"  Profile: {get_phase2_cache_profile()}")


# ============================================================================
# Phase 2 Cache State
# ============================================================================
@dataclass
class Phase2CacheState:
    """State for phase 2 caching per layer (V_MAJOR mode).

    V_MAJOR caches:
    - V Phase 1 output BEFORE Phase 2 (for L1 diff to select active tokens)
    - Q/K/V Phase 2 outputs AFTER Phase 2 (for merge with active-only updates)
    """
    # Configuration
    enabled: bool = True
    cache_ratio: float = 0.5  # Current effective ratio (updated dynamically)
    cache_ratio_start: float = 0.5
    cache_ratio_end: float = 0.5
    num_inference_steps: int = 0  # From XDIT_NUM_INFERENCE_STEPS
    warmup_steps: int = 2
    force_full_sync_interval: int = 10

    # State
    timestep: int = 0
    layer_id: int = 0

    # Cached tensors for V_MAJOR mode:
    # - cached_V_pre: V Phase 1 output for L1 diff (6D)
    # - cached_*_4d: Final 4D outputs for direct SDPA use [bs, seq_total, heads/P, dim]
    cached_V_pre: Optional[torch.Tensor] = None   # V Phase 1 output for diff [6D]
    cached_Q_4d: Optional[torch.Tensor] = None    # Q final output [4D]
    cached_K_4d: Optional[torch.Tensor] = None    # K final output [4D]
    cached_V_4d: Optional[torch.Tensor] = None    # V final output [4D]

    # Token partition indices (computed from V diff)
    my_active_indices: Optional[torch.Tensor] = None
    all_active_indices: Optional[torch.Tensor] = None

    # Pre-allocated buffers for active index gather (avoid per-call allocation)
    _all_active_buf: Optional[torch.Tensor] = None
    _all_active_buf_shape: Optional[tuple] = None

    # Index computation state
    indices_computed: bool = False
    num_active: int = 0

    # Statistics
    total_calls: int = 0
    cached_calls: int = 0
    full_sync_calls: int = 0

    def __post_init__(self):
        # Read configuration from environment
        self.enabled = get_phase2_cache_enabled()
        ratio_start, ratio_end = get_phase2_cache_ratio()
        self.cache_ratio_start = ratio_start
        self.cache_ratio_end = ratio_end
        self.cache_ratio = ratio_start  # Initial value
        self.num_inference_steps = int(_get_env('NUM_INFERENCE_STEPS', '0'))
        self.warmup_steps = get_phase2_cache_warmup()
        self.force_full_sync_interval = get_phase2_cache_force_full_sync()

    def _step_in_run(self) -> int:
        """Get the current step within the current inference run (periodic)."""
        if self.num_inference_steps > 0:
            return self.timestep % self.num_inference_steps
        return self.timestep

    def _is_new_run_start(self) -> bool:
        """Check if this timestep is the start of a new inference run."""
        if self.num_inference_steps > 0 and self.timestep >= self.num_inference_steps:
            return self._step_in_run() == 0
        return False

    def get_current_cache_ratio(self) -> float:
        """Get cache ratio for current timestep. Supports linear interpolation.

        Fixed:    "0.9"     -> always returns 0.9
        Floating: "0.7-1.0" -> linearly ramps from 0.7 to 1.0 over sparse steps

        Periodic with num_inference_steps:
          - step_in_run = timestep % num_inference_steps
          - first sparse step = warmup_steps (0-indexed: warmup_steps is the first sparse)
          - last step = num_inference_steps - 1
          - progress = (step_in_run - warmup_steps) / (num_inference_steps - 1 - warmup_steps)
        """
        if self.cache_ratio_start == self.cache_ratio_end:
            return self.cache_ratio_start

        if self.num_inference_steps <= 0:
            # Fallback: no periodicity info, use start value
            return self.cache_ratio_start

        step_in_run = self._step_in_run()
        sparse_start = self.warmup_steps
        sparse_end = self.num_inference_steps - 1
        total_sparse = sparse_end - sparse_start
        if total_sparse <= 0:
            return self.cache_ratio_start

        progress = max(0.0, min(1.0, (step_in_run - sparse_start) / total_sparse))
        ratio = self.cache_ratio_start + progress * (self.cache_ratio_end - self.cache_ratio_start)
        return ratio

    def should_force_full_sync(self) -> bool:
        """Check if current timestep requires forced full synchronization."""
        if self.force_full_sync_interval <= 0:
            return False
        step = self._step_in_run()
        return (step % self.force_full_sync_interval) == 0

    def should_use_cache(self) -> bool:
        """Determine if selective (cached) communication should be used."""
        if not self.enabled:
            return False
        step = self._step_in_run()
        if step < self.warmup_steps:
            # New run start: invalidate stale cache from previous image
            if self._is_new_run_start():
                self.cached_V_pre = None
                self.cached_Q_4d = None
                self.cached_K_4d = None
                self.cached_V_4d = None
                self.indices_computed = False
            return False
        if self.should_force_full_sync():
            return False
        if self.cached_V_pre is None:
            return False
        return True

    def reset(self):
        """Reset cache state for new image generation."""
        self.timestep = 0
        self.cached_V_pre = None
        self.cached_Q_4d = None
        self.cached_K_4d = None
        self.cached_V_4d = None
        self.my_active_indices = None
        self.all_active_indices = None
        # Keep _all_active_buf across resets (same shape reused)
        self.indices_computed = False
        self.num_active = 0
        # Statistics
        self.total_calls = 0
        self.cached_calls = 0
        self.full_sync_calls = 0

    def increment_timestep(self):
        """Increment timestep counter."""
        self.timestep += 1
        self.indices_computed = False

    def get_cached_tensor(self, tensor_type: str) -> Optional[torch.Tensor]:
        """Get cached 4D output tensor by type ('Q', 'K', or 'V')."""
        tensor_type = tensor_type.upper()
        if tensor_type == 'Q':
            return self.cached_Q_4d
        elif tensor_type == 'K':
            return self.cached_K_4d
        elif tensor_type == 'V':
            return self.cached_V_4d
        else:
            raise ValueError(f"Invalid tensor_type: {tensor_type}, must be 'Q', 'K', or 'V'")

    def set_cached_tensor(self, tensor_type: str, tensor: torch.Tensor) -> None:
        """Set cached 4D output tensor by type ('Q', 'K', or 'V').
        Uses in-place copy when existing cache has matching shape to avoid allocation."""
        tensor_type = tensor_type.upper()
        if tensor_type == 'Q':
            self.cached_Q_4d = self._inplace_update(self.cached_Q_4d, tensor)
        elif tensor_type == 'K':
            self.cached_K_4d = self._inplace_update(self.cached_K_4d, tensor)
        elif tensor_type == 'V':
            self.cached_V_4d = self._inplace_update(self.cached_V_4d, tensor)
        else:
            raise ValueError(f"Invalid tensor_type: {tensor_type}, must be 'Q', 'K', or 'V'")

    @staticmethod
    def _inplace_update(cached: Optional[torch.Tensor], new: torch.Tensor) -> torch.Tensor:
        """Overwrite cached tensor in-place if shape/dtype/device match, else allocate."""
        if cached is new:
            return cached  # already modified in-place, skip self-copy
        if (cached is not None
                and cached.shape == new.shape
                and cached.dtype == new.dtype
                and cached.device == new.device):
            cached.copy_(new)
            return cached
        return new.clone()


# Global cache states per layer
_layer_cache_states: Dict[int, Phase2CacheState] = {}


def get_phase2_cache_state(layer_id: int = 0) -> Phase2CacheState:
    """Get the phase 2 cache state for a specific layer."""
    if layer_id not in _layer_cache_states:
        state = Phase2CacheState()
        state.layer_id = layer_id
        _layer_cache_states[layer_id] = state
    return _layer_cache_states[layer_id]


def reset_all_phase2_caches(
    save_profile: bool = True,
    profile_output_dir: str = "profiling_results"
) -> None:
    """Reset all phase 2 caches.

    Args:
        save_profile: Whether to save profiling data before reset
        profile_output_dir: Directory to save profiling data
    """
    global _layer_cache_states

    # Optionally save profiling data before reset
    if save_profile and profile_output_dir:
        import os
        os.makedirs(profile_output_dir, exist_ok=True)
        # Save token selection profile if available
        if _token_selection_profile['compute_time']:
            save_token_selection_profile(
                os.path.join(profile_output_dir, "token_selection_profile.json")
            )
        # Save memory profile if available
        if _memory_profile['allocations']:
            save_phase2_cache_memory(
                os.path.join(profile_output_dir, "phase2_cache_memory.json")
            )

    # Reset all per-layer caches
    for layer_id, state in _layer_cache_states.items():
        state.reset()
    _layer_cache_states.clear()


def free_all_phase2_cache_tensors() -> None:
    """Free cached tensors from all layers to reclaim GPU memory.

    Keeps profiling stats and counters intact — only nulls out tensor fields.
    Call this before memory-intensive operations like VAE decode.
    """
    for state in _layer_cache_states.values():
        state.cached_V_pre = None
        state.cached_Q_4d = None
        state.cached_K_4d = None
        state.cached_V_4d = None
        state._all_active_buf = None
        state._all_active_buf_shape = None


def reset_phase2_call_counter() -> None:
    """Reset the phase 2 call counter for all layers."""
    for state in _layer_cache_states.values():
        state.timestep = 0
        state.indices_frozen = False


# ============================================================================
# V_MAJOR Mode Functions
# ============================================================================
def V_MAJOR_compute_active_indices(
    current_v: torch.Tensor,
    cached_v: torch.Tensor,
    cache_ratio: float,
    cross_gpu_group: Optional[Any] = None,
    cache_state: Optional['Phase2CacheState'] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    [V_MAJOR] Compute active token indices based on V L1 diff.

    Compares current V (Phase 1 output) with cached V (previous Phase 1 output)
    to identify tokens that changed significantly and need fresh all-to-all data.

    Args:
        current_v: Current V Phase 1 output [num_gpus, tiles, seq_len, bs, heads, head_dim]
        cached_v: Cached V Phase 1 output from previous timestep (same shape)
        cache_ratio: Fraction of tokens to cache (0.0 to 1.0). 0.9 = 90% cached, 10% active
        cross_gpu_group: Process group for cross-GPU all-gather of indices
        cache_state: Optional cache state for pre-allocated buffers

    Returns:
        Tuple of (my_active_indices, all_active_indices, num_active)
    """
    import torch.distributed as dist

    device = current_v.device

    # Compute L1 diff per token based on tensor shape
    if current_v.dim() == 6:
        # [num_gpus, tiles, seq_len, bs, heads, head_dim]
        # Subsample first head only to reduce diff computation cost
        seq_len = current_v.shape[2]
        diff = (current_v[:, :, :, :, 0:1, :] - cached_v[:, :, :, :, 0:1, :]).abs()
        diff_per_token = diff.sum(dim=(0, 1, 3, 4, 5))  # [seq_len]
    elif current_v.dim() == 4:
        # [bs, seq_len, heads, head_dim]
        seq_len = current_v.shape[1]
        diff = (current_v - cached_v).abs()
        diff_per_token = diff.sum(dim=(0, 2, 3))  # [seq_len]
    else:
        seq_len = current_v.shape[-3] if current_v.dim() >= 3 else current_v.numel()
        diff = (current_v - cached_v).abs()
        diff_per_token = diff.view(seq_len, -1).sum(dim=1)

    # cache_ratio=0.9 means 90% cached (stale), 10% active (fresh)
    num_active = max(1, int(seq_len * (1.0 - cache_ratio)))

    # Top-k tokens with largest L1 diff
    _, top_indices = torch.topk(diff_per_token, num_active, largest=True, sorted=False)
    my_active = top_indices.sort().values

    # All-gather indices from all GPUs
    if cross_gpu_group is not None and dist.is_initialized():
        world_size = dist.get_world_size(cross_gpu_group)
        desired_shape = (world_size, num_active)
        # Reuse pre-allocated buffer if available and shape matches
        if (cache_state is not None
                and cache_state._all_active_buf is not None
                and cache_state._all_active_buf_shape == desired_shape
                and cache_state._all_active_buf.device == device):
            all_active = cache_state._all_active_buf
        else:
            all_active = torch.empty(desired_shape, device=device, dtype=torch.long)
            if cache_state is not None:
                cache_state._all_active_buf = all_active
                cache_state._all_active_buf_shape = desired_shape
        dist.all_gather_into_tensor(all_active, my_active, group=cross_gpu_group)
    else:
        all_active = my_active.unsqueeze(0)

    return my_active, all_active, num_active


# ============================================================================
# V_MAJOR Hierarchical All-to-All
# ============================================================================
def v_major_hierarchical_alltoall(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layer_id: int,
    ulysses_pg,
    scatter_idx: int = 2,
    gather_idx: int = 1,
    use_sync: bool = False,
    tiles_per_gpu: int = 2,
    tile_groups: Optional[list] = None,
    cross_gpu_groups: Optional[list] = None,
    v_handle=None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    V-major hierarchical all-to-all for Q, K, V.

    Performs complete hierarchical all-to-all with V-based active token selection:
    - Phase 1: V full all_gather (or complete V-First handle), then Q,K active-only all_gather
    - Active index computation: L1 diff on V Phase 1 output vs cached
    - Phase 2: Selective inter-GPU all-to-all (active tokens only) + merge with cache
    - Phase 3: Reshape to output format

    Args:
        query: [bs, seq/P, heads, dim] after normalization and RoPE
        key: [bs, seq/P, heads, dim] after normalization and RoPE
        value: [bs, seq/P, heads, dim] after projection
        layer_id: Attention layer ID for per-layer cache state
        ulysses_pg: Ulysses process group
        scatter_idx: Dimension to scatter (2 for heads)
        gather_idx: Dimension to gather (1 for sequence)
        use_sync: Whether to synchronize after operations
        tiles_per_gpu: Number of tiles per GPU (2 for Aurora)
        tile_groups: Pre-created intra-GPU tile groups for P2P
        cross_gpu_groups: Pre-created inter-GPU groups for all-to-all
        v_handle: Optional Phase1Handle from V-First async start

    Returns:
        (query_out, key_out, value_out) each [bs, seq_total, heads/P, dim]
    """
    import torch.distributed as dist

    # Use Ulysses group rank/size (not global) for correct group indexing
    if ulysses_pg is not None:
        rank = dist.get_rank(ulysses_pg)
        world_size = dist.get_world_size(ulysses_pg)
    else:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    gpu_id = rank // tiles_per_gpu
    tile_id = rank % tiles_per_gpu
    num_gpus = world_size // tiles_per_gpu

    bs, shard_seqlen, heads_full, head_dim = query.shape
    heads_per_rank = heads_full // world_size
    seq_total = shard_seqlen * world_size

    # Get or create groups
    if tile_groups is None or cross_gpu_groups is None:
        from sp_aurora.globals import get_cross_gpu_groups, get_tile_groups
        if tile_groups is None:
            tile_groups = get_tile_groups()
        if cross_gpu_groups is None:
            cross_gpu_groups = get_cross_gpu_groups()

    my_tile_group = tile_groups[gpu_id]
    my_cross_gpu_group = cross_gpu_groups[tile_id]
    peer_rank = rank ^ 1

    cache_state = get_phase2_cache_state(layer_id)
    use_cache = cache_state.should_use_cache()

    # Profiling setup
    profiler = get_global_profiler() if PROFILING_AVAILABLE else None
    fine_grained_profiling = profiler and profiler._active

    # --- Helper: Phase 1 using all_gather_into_tensor ---
    peer_tile = 1 - tile_id

    def _phase1_prepare(tensor):
        """Reshape for Phase 1. Returns (keep, send)."""
        t = tensor if tensor.is_contiguous() else tensor.contiguous()
        reshaped = t.reshape(bs, shard_seqlen, world_size, heads_per_rank, head_dim)
        transposed = reshaped.transpose(0, 2).contiguous()
        per_gpu = transposed.reshape(num_gpus, tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim)
        keep = per_gpu[:, tile_id].contiguous()
        send = per_gpu[:, peer_tile].contiguous()
        return keep, send

    def _phase1_stack(keep, recv):
        """Stack Phase 1 results into 6D tensor."""
        if tile_id == 0:
            return torch.stack((keep, recv), dim=1)
        else:
            return torch.stack((recv, keep), dim=1)

    def _complete_v_handle(handle):
        """Complete Phase 1 from a V-First Phase1Handle. Returns 6D tensor."""
        if handle.use_background_thread and handle.p2p_future is not None:
            handle.p2p_future.result()
            handle.p2p_future = None
            if handle.error:
                raise RuntimeError(f"V Phase1 background error: {handle.error}")
        if handle.send_req is not None and handle.recv_req is not None:
            handle.send_req.wait()
            handle.recv_req.wait()
        return _phase1_stack(handle.keep, handle.recv)

    # --- Helper: Phase 2 full all-to-all ---
    def _phase2_full(phase1_out):
        """Full inter-GPU all-to-all. Returns 6D recv tensor."""
        send = phase1_out.contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=my_cross_gpu_group)
        return recv

    # --- Helper: Phase 2 active-only all-to-all ---
    def _phase2_active_only(phase1_out, my_active=None, pre_extracted=False):
        """Phase 2 all-to-all on active tokens only. Returns active_recv (6D).

        Args:
            phase1_out: Full 6D Phase 1 output, or active-only if pre_extracted=True.
            my_active: Active indices for extraction (unused if pre_extracted).
            pre_extracted: If True, phase1_out is already active-only.
        """
        if pre_extracted:
            active_send = phase1_out.contiguous()
        else:
            active_send = phase1_out[:, :, my_active, :, :, :].contiguous()
        active_recv = torch.zeros_like(active_send)
        dist.all_to_all_single(active_recv, active_send, group=my_cross_gpu_group)
        return active_recv

    # --- Helper: Scatter 6D active_recv into 4D cache ---
    def _scatter_active_to_4d(cached_4d, active_recv, all_active):
        """Scatter active Phase 2 results directly into 4D cache tensor in-place.

        active_recv: [num_gpus, tiles_per_gpu, num_active, bs, heads_per_rank, head_dim]
        cached_4d:   [bs, seq_total, heads_per_rank, head_dim]
        all_active:  [num_gpus, num_active] indices into shard_seqlen dimension
        """
        ng, nt = active_recv.shape[0], active_recv.shape[1]
        for g in range(ng):
            for t in range(nt):
                base = (g * nt + t) * shard_seqlen
                idx = base + all_active[g]
                # active_recv[g, t]: [num_active, bs, heads, dim]
                # transpose → [bs, num_active, heads, dim] to match cached_4d layout
                cached_4d[:, idx] = active_recv[g, t].transpose(0, 1)

    # --- Helper: Phase 3 reshape ---
    def _phase3(recv_phase2):
        """Reshape from 6D Phase 2 output to 4D. Returns [bs, seq_total, heads/P, dim]."""
        r = recv_phase2 if recv_phase2.is_contiguous() else recv_phase2.contiguous()
        output = r.reshape(seq_total, bs, heads_per_rank, head_dim)
        return output.transpose(0, 1).contiguous()

    # =================================================================
    # MAIN LOGIC
    # =================================================================
    cache_state.total_calls += 1

    if not use_cache:
        # WARMUP / FORCE_FULL_SYNC: Full all-to-all for Q, K, V
        if cache_state.should_force_full_sync():
            cache_state.full_sync_calls += 1

        if fine_grained_profiling:
            phase1_start = time.perf_counter()

        if v_handle is not None:
            # V-First: complete V Phase 1 (P2P handle), then Q+K via all_gather
            v_p1 = _complete_v_handle(v_handle)
            q_keep, q_send = _phase1_prepare(query)
            k_keep, k_send = _phase1_prepare(key)
            qk_send = torch.stack([q_send, k_send], dim=0)
            qk_gathered = torch.empty(tiles_per_gpu, *qk_send.shape,
                                      dtype=qk_send.dtype, device=qk_send.device)
            dist.all_gather_into_tensor(qk_gathered, qk_send, group=my_tile_group)
            peer_qk = qk_gathered[peer_tile]
            q_p1 = _phase1_stack(q_keep, peer_qk[0])
            k_p1 = _phase1_stack(k_keep, peer_qk[1])
        else:
            # Batch Q+K+V into single all_gather
            q_keep, q_send = _phase1_prepare(query)
            k_keep, k_send = _phase1_prepare(key)
            v_keep, v_send = _phase1_prepare(value)
            qkv_send = torch.stack([q_send, k_send, v_send], dim=0)
            qkv_gathered = torch.empty(tiles_per_gpu, *qkv_send.shape,
                                       dtype=qkv_send.dtype, device=qkv_send.device)
            dist.all_gather_into_tensor(qkv_gathered, qkv_send, group=my_tile_group)
            peer_qkv = qkv_gathered[peer_tile]
            q_p1 = _phase1_stack(q_keep, peer_qkv[0])
            k_p1 = _phase1_stack(k_keep, peer_qkv[1])
            v_p1 = _phase1_stack(v_keep, peer_qkv[2])

        if fine_grained_profiling:
            phase1_time = (time.perf_counter() - phase1_start) * 1000
            profiler.record_all_to_all(
                input_shape=query.shape, output_shape=q_p1.shape,
                time_ms=phase1_time, layer_name="vmajor_warmup_phase1_allgather",
                bytes_per_element=query.element_size(), process_group=my_tile_group,
            )

        # Phase 2: full all-to-all
        if fine_grained_profiling:
            phase2_start = time.perf_counter()

        q_p2 = _phase2_full(q_p1)
        k_p2 = _phase2_full(k_p1)
        v_p2 = _phase2_full(v_p1)

        if fine_grained_profiling:
            phase2_time = (time.perf_counter() - phase2_start) * 1000
            profiler.record_all_to_all(
                input_shape=q_p1.shape, output_shape=q_p2.shape,
                time_ms=phase2_time, layer_name="vmajor_warmup_phase2_alltoall",
                bytes_per_element=query.element_size(), process_group=my_cross_gpu_group,
            )

        # Phase 3: reshape 6D → 4D
        if fine_grained_profiling:
            phase3_start = time.perf_counter()

        q_out = _phase3(q_p2)
        k_out = _phase3(k_p2)
        v_out = _phase3(v_p2)

        if fine_grained_profiling:
            phase3_time = (time.perf_counter() - phase3_start) * 1000
            profiler.record_all_to_all(
                input_shape=q_p2.shape, output_shape=q_out.shape,
                time_ms=phase3_time, layer_name="vmajor_warmup_phase3_reshape",
                bytes_per_element=query.element_size(), process_group=ulysses_pg,
            )

        # Cache V_pre (6D for L1 diff) and 4D outputs (for direct SDPA use on cached steps)
        if fine_grained_profiling:
            cache_start = time.perf_counter()

        # Reference swap — all are fresh tensors, no copy needed
        cache_state.cached_V_pre = v_p1
        cache_state.cached_Q_4d = q_out
        cache_state.cached_K_4d = k_out
        cache_state.cached_V_4d = v_out

        if fine_grained_profiling:
            cache_time = (time.perf_counter() - cache_start) * 1000
            profiler.record_all_to_all(
                input_shape=q_out.shape, output_shape=q_out.shape,
                time_ms=cache_time, layer_name="vmajor_warmup_cache_update",
                bytes_per_element=query.element_size(), process_group=ulysses_pg,
            )

        cache_state.increment_timestep()

        if rank == 0:
            print(f"[V-MAJOR] layer={layer_id} ts={cache_state.timestep-1} FULL all-to-all", flush=True)

        return q_out, k_out, v_out

    else:
        # CACHED PATH: V-major selective all-to-all
        cache_state.cached_calls += 1

        # Update cache_ratio dynamically (supports linear ramp)
        cache_state.cache_ratio = cache_state.get_current_cache_ratio()

        if v_handle is not None:
            # V-First + V-major: complete V Phase 1, then active-only Q,K Phase 1
            if fine_grained_profiling:
                vfirst_complete_start = time.perf_counter()

            v_p1 = _complete_v_handle(v_handle)

            if fine_grained_profiling:
                vfirst_complete_time = (time.perf_counter() - vfirst_complete_start) * 1000
                profiler.record_all_to_all(
                    input_shape=value.shape, output_shape=v_p1.shape,
                    time_ms=vfirst_complete_time, layer_name="vmajor_cached_vfirst_complete",
                    bytes_per_element=value.element_size(), process_group=ulysses_pg,
                )

            # Compute active indices from V
            if fine_grained_profiling:
                active_idx_start = time.perf_counter()

            my_active, all_active, num_active = V_MAJOR_compute_active_indices(
                current_v=v_p1,
                cached_v=cache_state.cached_V_pre,
                cache_ratio=cache_state.cache_ratio,
                cross_gpu_group=my_cross_gpu_group,
                cache_state=cache_state,
            )

            if fine_grained_profiling:
                active_idx_time = (time.perf_counter() - active_idx_start) * 1000
                profiler.record_all_to_all(
                    input_shape=v_p1.shape, output_shape=v_p1.shape,
                    time_ms=active_idx_time, layer_name="vmajor_cached_active_index_compute",
                    bytes_per_element=value.element_size(), process_group=my_cross_gpu_group,
                )

            # Q,K active-only Phase 1
            if fine_grained_profiling:
                qk_phase1_start = time.perf_counter()

            q_keep, q_send = _phase1_prepare(query)
            k_keep, k_send = _phase1_prepare(key)

            # Fused active-extract: single index-select instead of 4 separate
            qk_all = torch.stack([q_keep, q_send, k_keep, k_send], dim=0)
            qk_active = qk_all[:, :, my_active, :, :, :].contiguous()
            q_keep_active, q_send_active, k_keep_active, k_send_active = qk_active.unbind(0)

            qk_send_active = torch.stack([q_send_active, k_send_active], dim=0)
            qk_gathered_active = torch.empty(tiles_per_gpu, *qk_send_active.shape,
                                             dtype=qk_send_active.dtype,
                                             device=qk_send_active.device)
            dist.all_gather_into_tensor(
                qk_gathered_active, qk_send_active, group=my_tile_group)
            peer_qk_active = qk_gathered_active[peer_tile]

            q_p1_active = _phase1_stack(q_keep_active, peer_qk_active[0])
            k_p1_active = _phase1_stack(k_keep_active, peer_qk_active[1])

            if fine_grained_profiling:
                qk_phase1_time = (time.perf_counter() - qk_phase1_start) * 1000
                profiler.record_all_to_all(
                    input_shape=q_keep_active.shape, output_shape=q_p1_active.shape,
                    time_ms=qk_phase1_time,
                    layer_name="vmajor_cached_qk_phase1_active_allgather",
                    bytes_per_element=query.element_size(), process_group=my_tile_group,
                )

        else:
            # Standalone V-major: V full Phase 1 → active indices → Q,K active-only Phase 1
            if fine_grained_profiling:
                phase1_start = time.perf_counter()

            # 1a. Start V all_gather async (full size)
            v_keep, v_send = _phase1_prepare(value)
            v_gathered = torch.empty(tiles_per_gpu, *v_send.shape,
                                     dtype=v_send.dtype, device=v_send.device)
            v_ag_handle = dist.all_gather_into_tensor(
                v_gathered, v_send, group=my_tile_group, async_op=True)

            # 1b. Prepare Q+K while V communicates (compute keep/send but don't all_gather yet)
            q_keep, q_send = _phase1_prepare(query)
            k_keep, k_send = _phase1_prepare(key)

            # 2. Wait for V, build V Phase 1 output
            v_ag_handle.wait()
            v_p1 = _phase1_stack(v_keep, v_gathered[peer_tile])

            if fine_grained_profiling:
                phase1_v_time = (time.perf_counter() - phase1_start) * 1000
                profiler.record_all_to_all(
                    input_shape=value.shape, output_shape=v_p1.shape,
                    time_ms=phase1_v_time, layer_name="vmajor_cached_v_phase1_allgather",
                    bytes_per_element=value.element_size(), process_group=my_tile_group,
                )

            # 3. Compute active indices from V
            if fine_grained_profiling:
                active_idx_start = time.perf_counter()

            my_active, all_active, num_active = V_MAJOR_compute_active_indices(
                current_v=v_p1,
                cached_v=cache_state.cached_V_pre,
                cache_ratio=cache_state.cache_ratio,
                cross_gpu_group=my_cross_gpu_group,
                cache_state=cache_state,
            )

            if fine_grained_profiling:
                active_idx_time = (time.perf_counter() - active_idx_start) * 1000
                profiler.record_all_to_all(
                    input_shape=v_p1.shape, output_shape=v_p1.shape,
                    time_ms=active_idx_time, layer_name="vmajor_cached_active_index_compute",
                    bytes_per_element=value.element_size(), process_group=my_cross_gpu_group,
                )

            # 4. Q+K active-only Phase 1: extract active positions, all_gather only those
            if fine_grained_profiling:
                qk_phase1_start = time.perf_counter()

            # Fused active-extract: single index-select instead of 4 separate
            qk_all = torch.stack([q_keep, q_send, k_keep, k_send], dim=0)
            qk_active = qk_all[:, :, my_active, :, :, :].contiguous()
            q_keep_active, q_send_active, k_keep_active, k_send_active = qk_active.unbind(0)

            # Stack Q+K active and all_gather between tiles (small message)
            qk_send_active = torch.stack([q_send_active, k_send_active], dim=0)
            qk_gathered_active = torch.empty(tiles_per_gpu, *qk_send_active.shape,
                                             dtype=qk_send_active.dtype,
                                             device=qk_send_active.device)
            dist.all_gather_into_tensor(
                qk_gathered_active, qk_send_active, group=my_tile_group)
            peer_qk_active = qk_gathered_active[peer_tile]

            # Stack into 6D active-only tensors [num_gpus, 2, num_active, bs, heads, dim]
            q_p1_active = _phase1_stack(q_keep_active, peer_qk_active[0])
            k_p1_active = _phase1_stack(k_keep_active, peer_qk_active[1])

            if fine_grained_profiling:
                qk_phase1_time = (time.perf_counter() - qk_phase1_start) * 1000
                profiler.record_all_to_all(
                    input_shape=q_keep_active.shape, output_shape=q_p1_active.shape,
                    time_ms=qk_phase1_time,
                    layer_name="vmajor_cached_qk_phase1_active_allgather",
                    bytes_per_element=query.element_size(), process_group=my_tile_group,
                )

        # Phase 2: active-only all-to-all (no 6D merge needed)
        if fine_grained_profiling:
            phase2_start = time.perf_counter()

        q_active_recv = _phase2_active_only(q_p1_active, pre_extracted=True)
        k_active_recv = _phase2_active_only(k_p1_active, pre_extracted=True)
        v_active_recv = _phase2_active_only(v_p1, my_active=my_active)

        if fine_grained_profiling:
            phase2_time = (time.perf_counter() - phase2_start) * 1000
            profiler.record_all_to_all(
                input_shape=q_p1_active.shape, output_shape=q_active_recv.shape,
                time_ms=phase2_time, layer_name="vmajor_cached_phase2_active_alltoall",
                bytes_per_element=query.element_size(), process_group=my_cross_gpu_group,
            )

        # Phase 3 on active subset: reshape 6D active_recv → scatter into 4D cache
        # This is the Phase 3 reshape (6D→4D) applied only to active positions:
        #   6D (g, t, active_s) → 4D seq pos = g*tiles*shard_seq + t*shard_seq + active_s
        # Stale positions remain in the cached 4D tensor from previous timestep.
        if fine_grained_profiling:
            scatter_start = time.perf_counter()

        _scatter_active_to_4d(cache_state.cached_Q_4d, q_active_recv, all_active)
        _scatter_active_to_4d(cache_state.cached_K_4d, k_active_recv, all_active)
        _scatter_active_to_4d(cache_state.cached_V_4d, v_active_recv, all_active)

        # Update V_pre cache (6D, for next timestep's L1 diff)
        # Reference swap — v_p1 is already a fresh tensor from _phase1_stack, no copy needed
        cache_state.cached_V_pre = v_p1

        if fine_grained_profiling:
            scatter_time = (time.perf_counter() - scatter_start) * 1000
            profiler.record_all_to_all(
                input_shape=q_active_recv.shape, output_shape=cache_state.cached_Q_4d.shape,
                time_ms=scatter_time, layer_name="vmajor_cached_4d_scatter",
                bytes_per_element=query.element_size(), process_group=ulysses_pg,
            )

        # Return 4D cache references — Phase 3 was applied only to active subset
        q_out = cache_state.cached_Q_4d
        k_out = cache_state.cached_K_4d
        v_out = cache_state.cached_V_4d

        cache_state.increment_timestep()

        if rank == 0:
            print(f"[V-MAJOR] layer={layer_id} ts={cache_state.timestep-1} "
                  f"CACHED active={num_active}/{shard_seqlen} "
                  f"({100*(1-cache_state.cache_ratio):.0f}%)", flush=True)

        return q_out, k_out, v_out


# ============================================================================
# Token Selection Profiling
# ============================================================================
_token_selection_profile: Dict[str, List[float]] = {
    'compute_time': [],
    'num_tokens': [],
    'active_ratio': [],
}


def get_token_selection_profile() -> Dict[str, List[float]]:
    """Get the token selection profile data."""
    return _token_selection_profile


def reset_token_selection_profile() -> None:
    """Reset the token selection profile."""
    global _token_selection_profile
    _token_selection_profile = {
        'compute_time': [],
        'num_tokens': [],
        'active_ratio': [],
    }


def save_token_selection_profile(path: str) -> None:
    """Save the token selection profile to a file."""
    import json
    with open(path, 'w') as f:
        json.dump(_token_selection_profile, f, indent=2)


# ============================================================================
# Memory Profiling
# ============================================================================
_memory_profile: Dict[str, Any] = {
    'cache_size_bytes': 0,
    'peak_memory_bytes': 0,
    'allocations': [],
}


def get_phase2_cache_memory() -> Dict[str, Any]:
    """Get memory profiling data."""
    return _memory_profile


def print_phase2_cache_memory() -> None:
    """Print memory profiling data."""
    print(f"Phase 2 Cache Memory:")
    print(f"  Cache Size: {_memory_profile['cache_size_bytes'] / 1024 / 1024:.2f} MB")
    print(f"  Peak Memory: {_memory_profile['peak_memory_bytes'] / 1024 / 1024:.2f} MB")
    print(f"  Allocations: {len(_memory_profile['allocations'])}")


def save_phase2_cache_memory(path: str) -> None:
    """Save memory profiling data to a file."""
    import json
    with open(path, 'w') as f:
        json.dump(_memory_profile, f, indent=2)


# ============================================================================
# Module exports
# ============================================================================
__all__ = [
    # Cache state
    'Phase2CacheState',
    'get_phase2_cache_state',
    'reset_all_phase2_caches',
    'reset_phase2_call_counter',
    # Configuration getters
    'get_phase2_cache_enabled',
    'get_phase2_cache_ratio',
    'get_phase2_cache_warmup',
    'get_phase2_cache_force_full_sync',
    'get_phase2_cache_profile',
    'is_phase2_cache_enabled',
    'get_phase2_cache_major',
    'is_v_major_enabled',
    'print_phase2_cache_config',
    # Thread-local layer ID
    'set_current_layer_id',
    'get_current_layer_id',
    'clear_current_layer_id',
    # Thread-local tensor type
    'set_current_tensor_type',
    'get_current_tensor_type',
    'clear_current_tensor_type',
    # Active indices API
    'set_current_active_indices',
    'get_current_active_indices',
    'clear_current_active_indices',
    # V_MAJOR functions
    'V_MAJOR_compute_active_indices',
    'v_major_hierarchical_alltoall',
    # Profiling
    'get_token_selection_profile',
    'reset_token_selection_profile',
    'save_token_selection_profile',
    # Memory profiling
    'get_phase2_cache_memory',
    'print_phase2_cache_memory',
    'save_phase2_cache_memory',
]
