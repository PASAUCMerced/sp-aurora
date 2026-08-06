# Embedding-Major Cache Optimization Module
# This module provides caching functionality for the second phase of hierarchical all-to-all
# using EMBEDDING_MAJOR mode (embedding-based L1 diff for active token selection).
#
# ╔══════════════════════════════════════════════════════════════════════════════════════════════╗
# ║               HIERARCHICAL ALL-TO-ALL EMBEDDING_MAJOR CACHE OPTIMIZATION                     ║
# ║                                                                                              ║
# ║  Configuration: XDIT_PHASE2_CACHE_ENABLED=true, XDIT_PHASE2_CACHE_MAJOR=EMBEDDING           ║
# ║                 XDIT_PHASE2_CACHE_RATIO=0.9, WARMUP=3, FORCE_FULL_SYNC=5                    ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════════╝
#
# ┌─────────────────────────────────────────────────────────────────────────────────────────────┐
# │ KEY DIFFERENCE FROM Q_MAJOR:                                                                 │
# │                                                                                              │
# │   Q_MAJOR:       Full Projection → Full Phase 1 → Sparse Phase 2 → Merge                   │
# │   EMBEDDING_MAJOR: Sparse Projection → Sparse Phase 1 → Sparse Phase 2 → Merge             │
# │                                                                                              │
# │   EMBEDDING_MAJOR saves computation by doing sparse linear projection on active tokens.     │
# └─────────────────────────────────────────────────────────────────────────────────────────────┘
#
# ┌─────────────────────────────────────────────────────────────────────────────────────────────┐
# │ WORKFLOW                                                                                     │
# │                                                                                              │
# │  1. INPUT: image_embedding (before QKV projection)                                          │
# │     Shape: [bs, img_seq_len/P, hidden_dim]                                                  │
# │                                                                                              │
# │  2. CACHE CHECK: Compare with cached_ImgEmbedding_pre from last diffusion step             │
# │     - If warmup/force_sync: do full projection and full hierarchical all-to-all            │
# │     - Otherwise: compute active indices from L1 diff                                        │
# │                                                                                              │
# │  3. SPARSE PROJECTION: Project only active tokens                                           │
# │     active_embedding = image_embedding[:, tile_active_indices, :]                           │
# │     active_Q = linear_Q(active_embedding)                                                   │
# │     active_K = linear_K(active_embedding)                                                   │
# │     active_V = linear_V(active_embedding)                                                   │
# │     (Optionally apply normalization)                                                        │
# │                                                                                              │
# │  4. HIERARCHICAL ALL-TO-ALL (SPARSE)                                                        │
# │     Phase 1: Intra-GPU P2P                                                                  │
# │       - 2 tiles share active_Q, active_K, active_V, tile_active_indices                    │
# │       - Result: gpu_active_Q, gpu_active_K, gpu_active_V, GPU_active_indices               │
# │                                                                                              │
# │     Phase 2: Inter-GPU all-to-all                                                           │
# │       - All GPUs exchange gpu_active_Q/K/V and GPU_active_indices                          │
# │       - Merge received sparse with cached_Q/K/V_post                                        │
# │       - Result: full Q, K, V tensors                                                        │
# │                                                                                              │
# │     Phase 3: Reshape (same as Q_MAJOR)                                                      │
# │                                                                                              │
# │  5. UPDATE CACHE: Store current embeddings and Q/K/V_post for next step                    │
# └─────────────────────────────────────────────────────────────────────────────────────────────┘

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any, Tuple, Callable
import torch
import torch.distributed as dist

# Profiling support
from sp_aurora.profiling import get_global_profiler
from sp_aurora.profiling.all_to_all_profiler import PROFILING_DISABLED


# ============================================================================
# Configuration Environment Variables
# ============================================================================
# PHASE2_CACHE_ENABLED: Enable phase 2 caching (default: false)
# PHASE2_CACHE_MAJOR: Cache mode - Q or EMBEDDING (default: EMBEDDING)
# PHASE2_CACHE_RATIO: Fraction of tokens to cache (default: 0.5)
# PHASE2_CACHE_WARMUP: Number of warmup steps before caching (default: 2)
# PHASE2_CACHE_FORCE_FULL_SYNC: Force full synchronization interval (default: 0)
# PHASE2_CACHE_PROFILE: Enable profiling (default: false)


# ============================================================================
# Thread-local State Management (mirrors phase2_cache.py)
# ============================================================================
_thread_local = threading.local()


def set_embedding_layer_id(layer_id: int) -> None:
    """Set the current layer ID for embedding cache mapping."""
    _thread_local.embedding_layer_id = layer_id


def get_embedding_layer_id() -> Optional[int]:
    """Get the current layer ID for embedding cache mapping."""
    return getattr(_thread_local, 'embedding_layer_id', None)


def clear_embedding_layer_id() -> None:
    """Clear the current embedding layer ID."""
    if hasattr(_thread_local, 'embedding_layer_id'):
        delattr(_thread_local, 'embedding_layer_id')


def set_embedding_tensor_type(tensor_type: str) -> None:
    """Set the current tensor type (Q, K, or V) for EMBEDDING_MAJOR caching."""
    _thread_local.embedding_tensor_type = tensor_type


def get_embedding_tensor_type() -> Optional[str]:
    """Get the current tensor type for EMBEDDING_MAJOR caching."""
    return getattr(_thread_local, 'embedding_tensor_type', None)


def clear_embedding_tensor_type() -> None:
    """Clear the current embedding tensor type."""
    if hasattr(_thread_local, 'embedding_tensor_type'):
        delattr(_thread_local, 'embedding_tensor_type')


# ============================================================================
# Configuration Getters
# ============================================================================
def _get_env(name: str, default: str) -> str:
    """Get environment variable, checking XDIT_ prefix first."""
    return os.environ.get(f'XDIT_{name}', os.environ.get(name, default))


def is_embedding_major_enabled() -> bool:
    """Check if EMBEDDING_MAJOR mode is enabled."""
    enabled = _get_env('PHASE2_CACHE_ENABLED', 'false').lower() in ['true', '1', 'yes']
    mode = _get_env('PHASE2_CACHE_MAJOR', 'EMBEDDING').upper()
    return enabled and mode == 'EMBEDDING'


def get_embedding_cache_enabled() -> bool:
    """Check if embedding caching is enabled."""
    return is_embedding_major_enabled()


def get_embedding_cache_ratio() -> Tuple[float, float]:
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


def get_embedding_cache_warmup() -> int:
    """Get the number of warmup steps before caching."""
    return int(_get_env('PHASE2_CACHE_WARMUP', '2'))


def get_embedding_cache_force_full_sync() -> int:
    """Get the force full sync interval (0 = disabled)."""
    val = _get_env('PHASE2_CACHE_FORCE_FULL_SYNC', '0')
    if val.lower() in ['true', 'yes']:
        return 1
    elif val.lower() in ['false', 'no']:
        return 0
    return int(val)


def get_embedding_cache_profile() -> bool:
    """Check if profiling is enabled."""
    return _get_env('PHASE2_CACHE_PROFILE', 'false').lower() in ['true', '1', 'yes']


def print_embedding_cache_config(rank: Optional[int] = None) -> None:
    """Print the current embedding cache configuration."""
    if rank is not None and rank != 0:
        return
    ratio_start, ratio_end = get_embedding_cache_ratio()
    num_inf_steps = int(_get_env('NUM_INFERENCE_STEPS', '0'))
    print(f"Embedding Cache Configuration (EMBEDDING_MAJOR mode):")
    print(f"  Enabled: {is_embedding_major_enabled()}")
    print(f"  Mode: EMBEDDING_MAJOR")
    if ratio_start == ratio_end:
        print(f"  Cache Ratio: {ratio_start} (fixed)")
    else:
        print(f"  Cache Ratio: {ratio_start} -> {ratio_end} (linear ramp, num_inference_steps={num_inf_steps or 'auto'})")
    print(f"  Warmup Steps: {get_embedding_cache_warmup()}")
    print(f"  Num Inference Steps: {num_inf_steps}")
    print(f"  Force Full Sync Interval: {get_embedding_cache_force_full_sync()}")
    print(f"  Profiling: {get_embedding_cache_profile()}")


# ============================================================================
# Embedding Cache State
# ============================================================================
@dataclass
class EmbeddingCacheState:
    """State for EMBEDDING_MAJOR caching per layer per tile.

    Unlike Q_MAJOR which caches Q after Phase 1, EMBEDDING_MAJOR caches:
    - Image embeddings BEFORE projection (for L1 diff)
    - Q/K/V AFTER all-to-all (for merge)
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
    layer_id: str = ""
    tile_id: int = 0

    # Cached tensors - BEFORE projection (for L1 diff)
    # Shape: [bs, img_seq_len/P, hidden_dim] (tile-local sequence shard)
    cached_ImgEmbedding_pre: Optional[torch.Tensor] = None

    # Cached tensors - AFTER all-to-all (for merge)
    # Shape: [num_gpus, tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim]
    cached_Q_post: Optional[torch.Tensor] = None
    cached_K_post: Optional[torch.Tensor] = None
    cached_V_post: Optional[torch.Tensor] = None

    # Active indices (computed once per layer per timestep from embedding diff)
    # tile_active_indices: [num_active_tile] - indices within this tile's sequence shard
    # gpu_active_indices: [num_active_gpu] - indices within GPU's combined sequence (both tiles)
    tile_active_indices: Optional[torch.Tensor] = None
    gpu_active_indices: Optional[torch.Tensor] = None
    all_gpu_active_indices: Optional[torch.Tensor] = None  # [world_size/2, num_active_gpu]
    num_active_tile: int = 0
    num_active_gpu: int = 0
    indices_computed: bool = False

    # Step-to-step L1 tracking
    prev_step_img_embedding: Optional[torch.Tensor] = None

    # Statistics
    total_calls: int = 0
    cached_calls: int = 0
    full_sync_calls: int = 0

    def __post_init__(self):
        self.enabled = is_embedding_major_enabled()
        ratio_start, ratio_end = get_embedding_cache_ratio()
        self.cache_ratio_start = ratio_start
        self.cache_ratio_end = ratio_end
        self.cache_ratio = ratio_start  # Initial value
        self.num_inference_steps = int(_get_env('NUM_INFERENCE_STEPS', '0'))
        self.warmup_steps = get_embedding_cache_warmup()
        self.force_full_sync_interval = get_embedding_cache_force_full_sync()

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

    def should_force_full_sync(self) -> bool:
        """Check if current timestep requires forced full synchronization."""
        if self.force_full_sync_interval <= 0:
            return False
        step = self._step_in_run()
        return (step % self.force_full_sync_interval) == 0

    def should_use_cache(self) -> bool:
        """Determine if cached communication should be used."""
        if not self.enabled:
            return False
        step = self._step_in_run()
        if step < self.warmup_steps:
            # New run start: invalidate stale cache from previous image
            if self._is_new_run_start():
                self.cached_ImgEmbedding_pre = None
                self.cached_Q_post = None
                self.cached_K_post = None
                self.cached_V_post = None
                self.indices_computed = False
            return False
        if self.should_force_full_sync():
            return False
        if self.cached_ImgEmbedding_pre is None:
            return False
        return True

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
            # Fallback: no periodicity info, use timestep directly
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

    def reset(self):
        """Reset cache state for new image generation."""
        self.timestep = 0
        self.cached_ImgEmbedding_pre = None
        self.cached_Q_post = None
        self.cached_K_post = None
        self.cached_V_post = None
        self.tile_active_indices = None
        self.gpu_active_indices = None
        self.all_gpu_active_indices = None
        self.num_active_tile = 0
        self.num_active_gpu = 0
        self.indices_computed = False
        self.total_calls = 0
        self.cached_calls = 0
        self.full_sync_calls = 0

    def increment_timestep(self):
        """Increment timestep counter (called after V processing)."""
        self.timestep += 1
        self.indices_computed = False  # Reset for next timestep

    def get_cached_qkv_post(self, tensor_type: str) -> Optional[torch.Tensor]:
        """Get cached post-all-to-all tensor by type."""
        tensor_type = tensor_type.upper()
        if tensor_type == 'Q':
            return self.cached_Q_post
        elif tensor_type == 'K':
            return self.cached_K_post
        elif tensor_type == 'V':
            return self.cached_V_post
        else:
            raise ValueError(f"Invalid tensor_type: {tensor_type}, must be 'Q', 'K', or 'V'")

    def set_cached_qkv_post(self, tensor_type: str, tensor: torch.Tensor) -> None:
        """Set cached post-all-to-all tensor by type."""
        tensor_type = tensor_type.upper()
        if tensor_type == 'Q':
            self.cached_Q_post = tensor
        elif tensor_type == 'K':
            self.cached_K_post = tensor
        elif tensor_type == 'V':
            self.cached_V_post = tensor
        else:
            raise ValueError(f"Invalid tensor_type: {tensor_type}, must be 'Q', 'K', or 'V'")


# Global cache states: keyed by "tile{tile_id}_layer{layer_id}"
_embedding_cache_states: Dict[str, EmbeddingCacheState] = {}


def get_embedding_cache_state(layer_id: str, tile_id: int = 0) -> EmbeddingCacheState:
    """Get the embedding cache state for a specific layer and tile."""
    key = f"tile{tile_id}_{layer_id}"
    if key not in _embedding_cache_states:
        state = EmbeddingCacheState()
        state.layer_id = layer_id
        state.tile_id = tile_id
        _embedding_cache_states[key] = state
    return _embedding_cache_states[key]


def reset_all_embedding_caches() -> None:
    """Reset all embedding caches for new inference."""
    global _embedding_cache_states
    for state in _embedding_cache_states.values():
        state.reset()
    _embedding_cache_states.clear()


# ============================================================================
# Active Index Computation from Embedding L1 Diff
# ============================================================================
def compute_active_indices_from_embedding(
    current_embedding: torch.Tensor,
    cached_embedding: torch.Tensor,
    cache_ratio: float,
    tile_id: int,
    shard_seqlen: int,
    tile_group: Optional[dist.ProcessGroup] = None,
) -> Tuple[torch.Tensor, int]:
    """
    Compute active token indices based on embedding L1 diff.

    This is called once per layer per timestep. The computed indices are reused
    for Q, K, and V sparse projections.

    NOTE: This function only computes tile-local indices. The GPU-level indices
    are computed in embedding_sparse_phase1_p2p() where index exchange happens
    together with Q/K/V exchange, requiring only ONE xpu.sync instead of two.

    Args:
        current_embedding: Current image embedding [bs, seq_len/P, hidden_dim]
        cached_embedding: Cached embedding from previous timestep (same shape)
        cache_ratio: Fraction of tokens to cache (0.0 to 1.0)
        tile_id: This tile's ID (0 or 1)
        shard_seqlen: Sequence length per tile
        tile_group: Process group for intra-GPU P2P (2 tiles on same GPU)

    Returns:
        Tuple of (tile_active_indices, num_active_tile)
        - tile_active_indices: Indices within this tile's sequence [num_active_tile]
        - num_active_tile: Number of active tokens for this tile
    """
    fine_grained_profiling = not PROFILING_DISABLED
    profiler = get_global_profiler() if fine_grained_profiling else None
    rank = dist.get_rank() if dist.is_initialized() else 0

    if fine_grained_profiling:
        l1_diff_start = time.perf_counter()

    device = current_embedding.device
    bs = current_embedding.shape[0]
    tile_seqlen = current_embedding.shape[1]

    # Compute L1 diff per token position using strided comparison
    # current_embedding: [bs, seq_len/P, hidden_dim]
    # Stride=4 reduces computation from 9.4M to 2.4M elements (4x speedup)
    stride = 1
    diff = (current_embedding[:, :, ::stride] - cached_embedding[:, :, ::stride]).abs()
    # Sum over batch and strided hidden_dim to get per-token diff
    diff_per_token = diff.sum(dim=(0, 2))  # Shape: [seq_len/P]

    # Compute number of active tokens (tokens with largest L1 diff)
    # cache_ratio = 0.9 means 90% cached, 10% active
    num_active_tile = max(1, int(tile_seqlen * (1.0 - cache_ratio)))

    # Select top-k tokens with largest L1 diff
    # No need to sort - just knowing which tokens are active is sufficient
    _, tile_active_indices = torch.topk(diff_per_token, num_active_tile, largest=True, sorted=False)

    if fine_grained_profiling:
        l1_diff_time = (time.perf_counter() - l1_diff_start) * 1000
        profiler.record_all_to_all(
            input_shape=current_embedding.shape,
            output_shape=tile_active_indices.shape,
            time_ms=l1_diff_time,
            layer_name="embedding_l1_diff_compute",
            bytes_per_element=current_embedding.element_size(),
            process_group=tile_group
        )

    # NOTE: Index P2P exchange is deferred to embedding_sparse_phase1_p2p()
    # where it happens together with Q/K/V exchange, requiring only ONE xpu.sync
    # instead of two separate syncs. This eliminates ~15 seconds of overhead.
    #
    # We only return tile_active_indices here. gpu_active_indices will be
    # computed in embedding_sparse_phase1_p2p() via all_gather.

    return tile_active_indices, num_active_tile


def compute_tile_active_indices_for_sparse_projection(
    gpu_active_indices: torch.Tensor,
    tile_id: int,
    shard_seqlen: int,
) -> Tuple[torch.Tensor, int]:
    """
    Extract this tile's active indices from GPU-level indices.

    After Phase 1 P2P exchange, both tiles have GPU_active_indices.
    This function extracts the indices that belong to this tile.

    Args:
        gpu_active_indices: GPU-level active indices [num_active_gpu]
        tile_id: This tile's ID (0 or 1)
        shard_seqlen: Sequence length per tile

    Returns:
        Tuple of (tile_indices, num_active_tile)
        - tile_indices: Indices within this tile's sequence [num_active_tile]
        - num_active_tile: Number of active tokens for this tile
    """
    tile_start = tile_id * shard_seqlen
    tile_end = (tile_id + 1) * shard_seqlen

    # Find which GPU indices belong to this tile
    mask = (gpu_active_indices >= tile_start) & (gpu_active_indices < tile_end)
    tile_indices_shifted = gpu_active_indices[mask]

    # Convert to tile-local indices (0 to shard_seqlen-1)
    tile_indices = tile_indices_shifted - tile_start
    num_active_tile = tile_indices.shape[0]

    return tile_indices, num_active_tile


# ============================================================================
# Sparse Linear Projection API
# ============================================================================
def sparse_linear_projection(
    embedding: torch.Tensor,
    active_indices: torch.Tensor,
    linear_layer: torch.nn.Linear,
    normalizer: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    """
    Perform sparse linear projection on active tokens only.

    This is the key computation saving of EMBEDDING_MAJOR mode.
    Instead of projecting all tokens, we only project active ones.

    Args:
        embedding: Full embedding tensor [bs, seq_len, hidden_dim]
        active_indices: Indices of active tokens [num_active]
        linear_layer: Linear layer for projection (e.g., attn.to_q)
        normalizer: Optional normalization function (e.g., attn.norm_q)

    Returns:
        Projected sparse tensor [bs, num_active, proj_dim]
    """
    # Extract active embeddings
    active_embedding = embedding[:, active_indices, :]

    # Project
    projected = linear_layer(active_embedding)

    # Optionally normalize
    if normalizer is not None:
        projected = normalizer(projected)

    return projected


def sparse_qkv_projection(
    embedding: torch.Tensor,
    active_indices: torch.Tensor,
    to_q: torch.nn.Linear,
    to_k: torch.nn.Linear,
    to_v: torch.nn.Linear,
    norm_q: Optional[Callable] = None,
    norm_k: Optional[Callable] = None,
    heads: int = 1,
    head_dim: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Perform sparse Q, K, V projection on active tokens only.

    Args:
        embedding: Full embedding tensor [bs, seq_len, hidden_dim]
        active_indices: Indices of active tokens [num_active]
        to_q, to_k, to_v: Linear layers for Q, K, V projection
        norm_q, norm_k: Optional normalization functions
        heads: Number of attention heads
        head_dim: Dimension per head

    Returns:
        Tuple of (active_Q, active_K, active_V)
        Each has shape [bs, num_active, heads, head_dim]
    """
    fine_grained_profiling = not PROFILING_DISABLED
    profiler = get_global_profiler() if fine_grained_profiling else None
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

    if fine_grained_profiling:
        sparse_proj_start = time.perf_counter()

    bs = embedding.shape[0]
    num_active = active_indices.shape[0]
    device = embedding.device

    # Extract active embeddings
    active_embedding = embedding[:, active_indices, :].contiguous()  # [bs, num_active, hidden_dim]

    # Project Q, K, V
    q = to_q(active_embedding)  # [bs, num_active, inner_dim]
    k = to_k(active_embedding)
    v = to_v(active_embedding)

    # Reshape to [bs, num_active, heads, head_dim]
    q = q.view(bs, num_active, heads, head_dim)
    k = k.view(bs, num_active, heads, head_dim)
    v = v.view(bs, num_active, heads, head_dim)

    # Apply normalization if provided
    if norm_q is not None:
        q = norm_q(q)
    if norm_k is not None:
        k = norm_k(k)

    if fine_grained_profiling:
        # Sync before measuring
        # if hasattr(torch, 'xpu') and device.type == 'xpu':
        #     torch.xpu.synchronize()
        sparse_proj_time = (time.perf_counter() - sparse_proj_start) * 1000
        profiler.record_all_to_all(
            input_shape=embedding.shape,
            output_shape=q.shape,
            time_ms=sparse_proj_time,
            layer_name="embedding_sparse_qkv_projection",
            bytes_per_element=embedding.element_size(),
            process_group=None
        )

    return q, k, v


# ============================================================================
# V-First Async Phase 1 for Embedding-Major
# ============================================================================
@dataclass
class EmbeddingVFirstHandle:
    """Handle for async V Phase1 operation in embedding-major mode.

    Used to overlap V's Phase1 communication with Q/K normalization.
    """
    # Async handle for V all_gather
    handle_v: Optional[dist.Work]
    handle_idx: Optional[dist.Work]
    # Receive buffers
    all_v_tensor: torch.Tensor
    all_indices_tensor: torch.Tensor
    # Context
    num_active_tile: int
    shard_seqlen: int
    bs: int
    heads: int
    head_dim: int
    tile_group: Optional[dist.ProcessGroup]
    # Profiling
    phase1_start: Optional[float] = None


def sparse_v_phase1_async(
    active_V: torch.Tensor,
    tile_active_indices: torch.Tensor,
    tile_id: int,
    shard_seqlen: int,
    tile_group: Optional[dist.ProcessGroup] = None,
) -> EmbeddingVFirstHandle:
    """
    V-First: Start V's Phase1 all_gather asynchronously.

    This should be called BEFORE Q/K normalization to overlap communication.

    Args:
        active_V: This tile's sparse V [bs, num_active_tile, heads, head_dim]
        tile_active_indices: This tile's active indices [num_active_tile]
        tile_id: This tile's ID (0 or 1)
        shard_seqlen: Sequence length per tile
        tile_group: Process group for intra-GPU communication

    Returns:
        EmbeddingVFirstHandle to complete Phase1 later
    """
    fine_grained_profiling = not PROFILING_DISABLED
    phase1_start = time.perf_counter() if fine_grained_profiling else None

    device = active_V.device
    bs, num_active_tile, heads, head_dim = active_V.shape

    if tile_group is not None and dist.is_initialized():
        tile_group_size = dist.get_world_size(tile_group)
        if tile_group_size == 2:
            # Pre-allocate receive buffers
            all_v_tensor = torch.empty((2, bs, num_active_tile, heads, head_dim),
                                       dtype=active_V.dtype, device=device)
            all_indices_tensor = torch.empty((2, num_active_tile),
                                             dtype=tile_active_indices.dtype, device=device)

            # Start V and indices all_gather asynchronously
            handle_v = dist.all_gather_into_tensor(all_v_tensor, active_V, group=tile_group, async_op=True)
            handle_idx = dist.all_gather_into_tensor(all_indices_tensor, tile_active_indices, group=tile_group, async_op=True)

            return EmbeddingVFirstHandle(
                handle_v=handle_v,
                handle_idx=handle_idx,
                all_v_tensor=all_v_tensor,
                all_indices_tensor=all_indices_tensor,
                num_active_tile=num_active_tile,
                shard_seqlen=shard_seqlen,
                bs=bs,
                heads=heads,
                head_dim=head_dim,
                tile_group=tile_group,
                phase1_start=phase1_start,
            )

    # Fallback for single tile mode
    return EmbeddingVFirstHandle(
        handle_v=None,
        handle_idx=None,
        all_v_tensor=active_V.unsqueeze(0),
        all_indices_tensor=tile_active_indices.unsqueeze(0),
        num_active_tile=num_active_tile,
        shard_seqlen=shard_seqlen,
        bs=bs,
        heads=heads,
        head_dim=head_dim,
        tile_group=tile_group,
        phase1_start=phase1_start,
    )


def sparse_qk_phase1_and_complete_v(
    active_Q: torch.Tensor,
    active_K: torch.Tensor,
    v_handle: EmbeddingVFirstHandle,
    tile_id: int,
    world_size: int = 1,
    tiles_per_gpu: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    V-First: Complete Phase1 for Q, K, and wait for V.

    This batches Q+K into single all_gather while V's all_gather completes.

    Args:
        active_Q: This tile's sparse Q [bs, num_active_tile, heads, head_dim]
        active_K: This tile's sparse K [bs, num_active_tile, heads, head_dim]
        v_handle: Handle from sparse_v_phase1_async
        tile_id: This tile's ID (0 or 1)
        world_size: Total number of ranks
        tiles_per_gpu: Number of tiles per GPU

    Returns:
        Tuple of (gpu_active_Q, gpu_active_K, gpu_active_V, gpu_active_indices)
    """
    fine_grained_profiling = not PROFILING_DISABLED
    profiler = get_global_profiler() if fine_grained_profiling else None

    device = active_Q.device
    bs, num_active_tile, heads, head_dim = active_Q.shape
    tile_group = v_handle.tile_group
    shard_seqlen = v_handle.shard_seqlen

    if tile_group is not None and dist.is_initialized():
        tile_group_size = dist.get_world_size(tile_group)
        if tile_group_size == 2:
            # Batch Q+K into single all_gather (1 comm call vs 2)
            qk_stacked = torch.stack([active_Q, active_K], dim=0)  # [2, bs, N, H, D]

            # Single all_gather for Q+K together
            all_qk_tensor = torch.empty((2, 2, bs, num_active_tile, heads, head_dim),
                                         dtype=active_Q.dtype, device=device)
            handle_qk = dist.all_gather_into_tensor(all_qk_tensor, qk_stacked, group=tile_group, async_op=True)

            # Wait for V first (should be done by now - started earlier)
            if v_handle.handle_v is not None:
                v_handle.handle_v.wait()
            if v_handle.handle_idx is not None:
                v_handle.handle_idx.wait()

            # Wait for Q+K
            handle_qk.wait()

            # Extract Q and K from gathered tensor
            # all_qk_tensor: [2_tiles, 2_qk, bs, N, H, D]
            # Slice Q/K → [2_tiles, bs, N, H, D] → transpose → [bs, 2_tiles, N, H, D] → reshape → [bs, 2*N, H, D]
            output_shape = (bs, 2 * num_active_tile, heads, head_dim)
            gpu_active_Q = all_qk_tensor[:, 0].transpose(0, 1).contiguous().view(output_shape)
            gpu_active_K = all_qk_tensor[:, 1].transpose(0, 1).contiguous().view(output_shape)

            # Same for V
            gpu_active_V = v_handle.all_v_tensor.transpose(0, 1).contiguous().view(output_shape)

            # Shift tile 1's indices and flatten
            v_handle.all_indices_tensor[1].add_(shard_seqlen)
            gpu_active_indices = v_handle.all_indices_tensor.view(-1)

            if fine_grained_profiling and v_handle.phase1_start is not None:
                phase1_time = (time.perf_counter() - v_handle.phase1_start) * 1000
                profiler.record_all_to_all(
                    input_shape=active_Q.shape,
                    output_shape=gpu_active_Q.shape,
                    time_ms=phase1_time,
                    layer_name="embedding_vfirst_phase1_allgather",
                    bytes_per_element=active_Q.element_size(),
                    process_group=tile_group
                )

            return gpu_active_Q, gpu_active_K, gpu_active_V, gpu_active_indices

    # Single tile mode
    return active_Q, active_K, v_handle.all_v_tensor.squeeze(0), v_handle.all_indices_tensor.squeeze(0)


# ============================================================================
# Sparse Phase 1: Intra-GPU P2P for Active Tokens (legacy, non-V-First)
# ============================================================================
def embedding_sparse_phase1_p2p(
    active_Q: torch.Tensor,
    active_K: torch.Tensor,
    active_V: torch.Tensor,
    tile_active_indices: torch.Tensor,
    tile_id: int,
    shard_seqlen: int,
    tile_group: Optional[dist.ProcessGroup] = None,
    world_size: int = 1,
    tiles_per_gpu: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Phase 1: Intra-GPU P2P exchange of sparse Q, K, V and active indices.

    After this, each tile has:
    - gpu_active_Q, gpu_active_K, gpu_active_V: Combined sparse tensors from both tiles
    - gpu_active_indices: Combined active indices from both tiles

    Args:
        active_Q: This tile's sparse Q [bs, num_active_tile, heads, head_dim]
        active_K: This tile's sparse K [bs, num_active_tile, heads, head_dim]
        active_V: This tile's sparse V [bs, num_active_tile, heads, head_dim]
        tile_active_indices: This tile's active indices [num_active_tile]
        tile_id: This tile's ID (0 or 1)
        shard_seqlen: Sequence length per tile
        tile_group: Process group for intra-GPU communication
        world_size: Total number of ranks
        tiles_per_gpu: Number of tiles per GPU (2 for Aurora)

    Returns:
        Tuple of (gpu_active_Q, gpu_active_K, gpu_active_V, gpu_active_indices)
    """
    fine_grained_profiling = not PROFILING_DISABLED
    profiler = get_global_profiler() if fine_grained_profiling else None
    rank = dist.get_rank() if dist.is_initialized() else 0

    if fine_grained_profiling:
        phase1_start = time.perf_counter()

    device = active_Q.device
    bs, num_active_tile, heads, head_dim = active_Q.shape
    num_gpus = world_size // tiles_per_gpu
    heads_per_rank = heads // world_size

    # # Sync before P2P
    # if hasattr(torch, 'xpu') and device.type == 'xpu':
    #     torch.xpu.synchronize()

    if tile_group is not None and dist.is_initialized():
        tile_group_size = dist.get_world_size(tile_group)
        if tile_group_size == 2:
            # V-First Style Optimization: Start indices all_gather BEFORE QKV stacking
            # This overlaps small indices communication with QKV tensor preparation
            num_active_tile = active_Q.shape[1]

            # Step 1: Pre-allocate indices buffer and start all_gather EARLY (small tensor)
            all_indices_tensor = torch.empty((2, num_active_tile),
                                             dtype=tile_active_indices.dtype, device=device)
            handle_idx = dist.all_gather_into_tensor(all_indices_tensor, tile_active_indices, group=tile_group, async_op=True)

            # Step 2: Stack QKV while indices all_gather is in flight
            # This computation is hidden behind indices communication
            qkv_stacked = torch.stack([active_Q, active_K, active_V], dim=0).contiguous()

            # Step 3: Allocate QKV buffer and start all_gather
            all_qkv_tensor = torch.empty((2, 3, bs, num_active_tile, heads, head_dim),
                                         dtype=active_Q.dtype, device=device)
            handle_qkv = dist.all_gather_into_tensor(all_qkv_tensor, qkv_stacked, group=tile_group, async_op=True)

            # Step 4: Wait for indices first (should be done by now - small tensor)
            handle_idx.wait()
            # Then wait for QKV
            handle_qkv.wait()

            # Extract Q, K, V from gathered tensor
            # all_qkv_tensor: [2, 3, bs, num_active, heads, dim]
            # -> transpose to [3, bs, 2, num_active, heads, dim]
            # -> reshape to [3, bs, 2*num_active, heads, dim]
            output_shape = (bs, 2 * num_active_tile, heads, head_dim)
            all_qkv_transposed = all_qkv_tensor.permute(1, 2, 0, 3, 4, 5).contiguous()
            all_qkv_reshaped = all_qkv_transposed.view(3, bs, 2 * num_active_tile, heads, head_dim)
            gpu_active_Q = all_qkv_reshaped[0]
            gpu_active_K = all_qkv_reshaped[1]
            gpu_active_V = all_qkv_reshaped[2]

            # Shift tile 1's indices and flatten: [2, num_active] -> [2*num_active]
            all_indices_tensor[1].add_(shard_seqlen)
            gpu_active_indices = all_indices_tensor.view(-1)

            if fine_grained_profiling:
                phase1_time = (time.perf_counter() - phase1_start) * 1000
                profiler.record_all_to_all(
                    input_shape=active_Q.shape,
                    output_shape=gpu_active_Q.shape,
                    time_ms=phase1_time,
                    layer_name="embedding_sparse_phase1_allgather",
                    bytes_per_element=active_Q.element_size(),
                    process_group=tile_group
                )

            return gpu_active_Q, gpu_active_K, gpu_active_V, gpu_active_indices

    # Single tile mode (no P2P needed)
    return active_Q, active_K, active_V, tile_active_indices


# ============================================================================
# Sparse Phase 2: Inter-GPU All-to-All and Merge
# ============================================================================
def embedding_sparse_phase2_alltoall_and_merge(
    gpu_active_Q: torch.Tensor,
    gpu_active_K: torch.Tensor,
    gpu_active_V: torch.Tensor,
    gpu_active_indices: torch.Tensor,
    cache_state: EmbeddingCacheState,
    cross_gpu_group: dist.ProcessGroup,
    tile_group: Optional[dist.ProcessGroup] = None,
    tile_id: int = 0,
    shard_seqlen: int = 0,
    world_size: int = 1,
    tiles_per_gpu: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Phase 2: Inter-GPU all-to-all of sparse Q, K, V and merge with cached.

    Each GPU sends its sparse Q/K/V and indices to all other GPUs in the group.
    Received sparse data is merged with cached Q/K/V_post to recover full tensors.

    Args:
        gpu_active_Q: GPU's sparse Q [bs, num_active_gpu, heads, head_dim]
        gpu_active_K: GPU's sparse K [bs, num_active_gpu, heads, head_dim]
        gpu_active_V: GPU's sparse V [bs, num_active_gpu, heads, head_dim]
        gpu_active_indices: GPU's active indices [num_active_gpu]
        cache_state: Embedding cache state with cached Q/K/V_post
        cross_gpu_group: Process group for inter-GPU all-to-all
        tile_group: Process group for intra-GPU tile exchange (for slot fix)
        tile_id: This tile's ID (0 or 1)
        shard_seqlen: Sequence length per tile
        world_size: Total number of ranks
        tiles_per_gpu: Number of tiles per GPU (2 for Aurora)

    Returns:
        Tuple of (full_Q, full_K, full_V) after merge
        Each has shape [bs, seq_total, heads_per_rank, head_dim]
    """
    fine_grained_profiling = not PROFILING_DISABLED
    profiler = get_global_profiler() if fine_grained_profiling else None

    if fine_grained_profiling:
        phase2_total_start = time.perf_counter()

    device = gpu_active_Q.device
    rank = dist.get_rank() if dist.is_initialized() else 0
    num_gpus = world_size // tiles_per_gpu
    group_size = dist.get_world_size(cross_gpu_group) if cross_gpu_group else 1

    bs = gpu_active_Q.shape[0]
    num_active_gpu = gpu_active_indices.shape[0]
    heads = gpu_active_Q.shape[2]
    head_dim = gpu_active_Q.shape[3]
    heads_per_rank = heads // world_size
    seq_total = shard_seqlen * world_size

    # Ensure cached tensors are in 6D format for merge
    # During warmup, cache is stored in 4D format [bs, seq_total, heads_per_rank, head_dim]
    # Merge needs 6D format [num_gpus, tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim]
    def ensure_6d_cache(cached_tensor):
        if cached_tensor is None:
            return None
        if cached_tensor.dim() == 4:
            # Convert from 4D [bs, seq_total, heads_per_rank, head_dim]
            # to 6D [num_gpus, tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim]
            # First: [bs, seq_total, heads_per_rank, head_dim] -> [seq_total, bs, heads_per_rank, head_dim]
            transposed = cached_tensor.transpose(0, 1).contiguous()
            # Then reshape to 6D
            reshaped = transposed.reshape(num_gpus, tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim)
            return reshaped
        return cached_tensor  # Already 6D

    cache_Q_6d = ensure_6d_cache(cache_state.cached_Q_post)
    cache_K_6d = ensure_6d_cache(cache_state.cached_K_post)
    cache_V_6d = ensure_6d_cache(cache_state.cached_V_post)

    if fine_grained_profiling:
        prep_start = time.perf_counter()

    # All-gather indices into contiguous tensor (enables vectorized merge)
    all_indices_tensor = torch.empty((group_size, num_active_gpu), dtype=gpu_active_indices.dtype, device=device)
    all_indices_handle = dist.all_gather_into_tensor(all_indices_tensor, gpu_active_indices, group=cross_gpu_group, async_op=True)
    all_indices_handle.wait()

    # Pre-allocate receive buffers
    recv_shape = (num_gpus, tiles_per_gpu, num_active_gpu, bs, heads_per_rank, head_dim)
    Q_recv = torch.empty(recv_shape, dtype=gpu_active_Q.dtype, device=device)
    K_recv = torch.empty(recv_shape, dtype=gpu_active_K.dtype, device=device)
    V_recv = torch.empty(recv_shape, dtype=gpu_active_V.dtype, device=device)

    def reshape_for_phase2(tensor):
        reshaped = tensor.reshape(bs, num_active_gpu, world_size, heads_per_rank, head_dim)
        transposed = reshaped.transpose(0, 2).contiguous()
        per_gpu = transposed.reshape(num_gpus, tiles_per_gpu, num_active_gpu, bs, heads_per_rank, head_dim)
        return per_gpu

    Q_send = reshape_for_phase2(gpu_active_Q)
    K_send = reshape_for_phase2(gpu_active_K)
    V_send = reshape_for_phase2(gpu_active_V)

    if fine_grained_profiling:
        prep_time = (time.perf_counter() - prep_start) * 1000
        comm_start = time.perf_counter()

    dist.all_to_all_single(Q_recv, Q_send.contiguous(), group=cross_gpu_group)
    dist.all_to_all_single(K_recv, K_send.contiguous(), group=cross_gpu_group)
    dist.all_to_all_single(V_recv, V_send.contiguous(), group=cross_gpu_group)

    if fine_grained_profiling:
        comm_time = (time.perf_counter() - comm_start) * 1000
        merge_start = time.perf_counter()

    # Merge with cached tensors (fully vectorized - no Python loops)
    # Pre-compute all indices once, flatten for single advanced indexing operation
    valid_mask = all_indices_tensor >= 0  # [num_gpus, num_active_gpu]
    tile_slots = (all_indices_tensor // shard_seqlen).clamp(0, tiles_per_gpu - 1)
    seq_positions = all_indices_tensor % shard_seqlen

    # Index grids
    gpu_idx = torch.arange(num_gpus, device=device).unsqueeze(1).expand(-1, num_active_gpu)
    recv_idx = torch.arange(num_active_gpu, device=device).unsqueeze(0).expand(num_gpus, -1)

    # Flatten all indices and filter valid ones (computed once, reused for Q, K, V)
    flat_valid = valid_mask.flatten()
    merge_g = gpu_idx.flatten()[flat_valid]       # GPU indices
    merge_t = tile_slots.flatten()[flat_valid]    # Tile indices
    merge_s = seq_positions.flatten()[flat_valid] # Sequence positions in merged
    merge_r = recv_idx.flatten()[flat_valid]      # Positions in recv buffer

    def merge_with_cached(recv_sparse, cached_tensor, tensor_type):
        """Fully vectorized merge - single advanced indexing operation, no Python loops.

        recv_sparse[g, t, i] = GPU g's token i, with heads for this GPU's tile t
        cached[g, t, s] = token at position (g, t, s), with this rank's head split

        We use tile_id to index recv_sparse (selects this rank's head split),
        and merge_t to index cached (selects target position's tile slot).
        """
        if cached_tensor is None:
            raise RuntimeError(f"No cached {tensor_type} tensor for merge")

        # Clone cached tensor
        merged = cached_tensor.clone()

        # Single vectorized update: all GPUs, all tiles, all positions at once
        # Use tile_id for recv indexing (head split), merge_t for cached indexing (target tile)
        merged[merge_g, merge_t, merge_s] = recv_sparse[merge_g, tile_id, merge_r]

        return merged

    Q_merged = merge_with_cached(Q_recv, cache_Q_6d, 'Q')
    K_merged = merge_with_cached(K_recv, cache_K_6d, 'K')
    V_merged = merge_with_cached(V_recv, cache_V_6d, 'V')

    if fine_grained_profiling:
        merge_time = (time.perf_counter() - merge_start) * 1000
        cache_update_start = time.perf_counter()

    # Update cache for next timestep (no clone needed - Q_merged is already fresh from merge)
    # reshape_output creates new tensor via .contiguous(), so Q_merged won't be modified
    cache_state.cached_Q_post = Q_merged
    cache_state.cached_K_post = K_merged
    cache_state.cached_V_post = V_merged

    # # Sync
    # if hasattr(torch, 'xpu') and device.type == 'xpu':
    #     torch.xpu.synchronize()

    if fine_grained_profiling:
        cache_update_time = (time.perf_counter() - cache_update_start) * 1000
        reshape_start = time.perf_counter()

    # Phase 3: Reshape to output format
    # merged: [num_gpus, tiles_per_gpu, shard_seqlen, bs, heads_per_rank, head_dim]
    # output: [bs, seq_total, heads_per_rank, head_dim]
    def reshape_output(merged):
        output = merged.reshape(seq_total, bs, heads_per_rank, head_dim)
        output = output.transpose(0, 1).contiguous()
        return output

    full_Q = reshape_output(Q_merged)
    full_K = reshape_output(K_merged)
    full_V = reshape_output(V_merged)

    if fine_grained_profiling:
        reshape_time = (time.perf_counter() - reshape_start) * 1000
        phase2_total_time = (time.perf_counter() - phase2_total_start) * 1000

        # Record all profiling metrics
        profiler.record_all_to_all(
            input_shape=gpu_active_Q.shape,
            output_shape=full_Q.shape,
            time_ms=phase2_total_time,
            layer_name="embedding_phase2_cached_total",
            bytes_per_element=gpu_active_Q.element_size(),
            process_group=cross_gpu_group
        )
        profiler.record_all_to_all(
            input_shape=Q_send.shape,
            output_shape=Q_recv.shape,
            time_ms=prep_time,
            layer_name="embedding_phase2_cached_prep",
            bytes_per_element=Q_send.element_size(),
            process_group=cross_gpu_group
        )
        profiler.record_all_to_all(
            input_shape=Q_send.shape,
            output_shape=Q_recv.shape,
            time_ms=comm_time,
            layer_name="embedding_phase2_cached_alltoall_comm",
            bytes_per_element=Q_send.element_size(),
            process_group=cross_gpu_group
        )
        profiler.record_all_to_all(
            input_shape=Q_recv.shape,
            output_shape=Q_merged.shape,
            time_ms=merge_time,
            layer_name="embedding_phase2_cached_merge",
            bytes_per_element=Q_recv.element_size(),
            process_group=cross_gpu_group
        )
        profiler.record_all_to_all(
            input_shape=Q_merged.shape,
            output_shape=Q_merged.shape,
            time_ms=cache_update_time,
            layer_name="embedding_phase2_cached_cache_update",
            bytes_per_element=Q_merged.element_size(),
            process_group=None
        )
        profiler.record_all_to_all(
            input_shape=Q_merged.shape,
            output_shape=full_Q.shape,
            time_ms=reshape_time,
            layer_name="embedding_phase2_cached_reshape_output",
            bytes_per_element=Q_merged.element_size(),
            process_group=None
        )

    return full_Q, full_K, full_V


# ============================================================================
# Full EMBEDDING_MAJOR Workflow API
# ============================================================================
def embedding_major_forward(
    image_embedding: torch.Tensor,
    text_embedding: Optional[torch.Tensor],
    attn,  # Attention module with to_q, to_k, to_v, norm_q, norm_k
    layer_id: int,
    tile_id: int,
    rank: int,
    world_size: int,
    tiles_per_gpu: int,
    shard_seqlen: int,
    tile_group: Optional[dist.ProcessGroup] = None,
    cross_gpu_group: Optional[dist.ProcessGroup] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """
    EMBEDDING_MAJOR forward pass - main entry point for attention layers.

    This function handles the full workflow:
    1. Check if cache should be used
    2. If cached: compute active indices, sparse projection, sparse hierarchical all-to-all
    3. If not cached: full projection, full hierarchical all-to-all, cache results

    Args:
        image_embedding: Image token embeddings [bs, img_seq_len/P, hidden_dim]
        text_embedding: Text token embeddings (passed through unchanged)
        attn: Attention module with projection layers
        layer_id: Layer index
        tile_id: Tile index (0 or 1)
        rank: Global rank
        world_size: Total world size
        tiles_per_gpu: Tiles per GPU (2)
        shard_seqlen: Sequence length per tile
        tile_group: Process group for intra-GPU P2P
        cross_gpu_group: Process group for inter-GPU all-to-all

    Returns:
        Tuple of (Q, K, V, used_cache)
        - Q, K, V: Attention tensors after hierarchical all-to-all [bs, seq_total, heads/P, head_dim]
        - used_cache: Whether cache was used (for profiling)
    """
    cache_key = f"layer{layer_id}"
    cache_state = get_embedding_cache_state(cache_key, tile_id)

    bs = image_embedding.shape[0]
    inner_dim = attn.to_q.out_features
    head_dim = inner_dim // attn.heads
    heads = attn.heads
    heads_per_rank = heads // world_size

    use_cache = cache_state.should_use_cache()

    if use_cache:
        # CACHED PATH: Sparse projection + sparse hierarchical all-to-all
        cache_state.cached_calls += 1

        # Step 1: Compute active indices from embedding diff (once per layer per timestep)
        # NOTE: This only computes tile-local indices. GPU-level indices are computed
        # in embedding_sparse_phase1_p2p() where index exchange happens together with
        # Q/K/V exchange, requiring only ONE xpu.sync instead of two.
        if not cache_state.indices_computed:
            tile_active, num_tile = compute_active_indices_from_embedding(
                current_embedding=image_embedding,
                cached_embedding=cache_state.cached_ImgEmbedding_pre,
                cache_ratio=cache_state.cache_ratio,
                tile_id=tile_id,
                shard_seqlen=shard_seqlen,
                tile_group=tile_group,
            )
            # CRITICAL: Clone tensors to prevent memory corruption
            # Without .clone(), the tensors can be deallocated/reused by PyTorch
            cache_state.tile_active_indices = tile_active.clone()
            cache_state.num_active_tile = num_tile
            cache_state.indices_computed = True

        # =====================================================================
        # V-First Optimization: Overlap V Phase1 with Q/K normalization
        # =====================================================================
        # Step 2a: Project V ONLY and start V Phase1 async (V has no norm)
        active_embedding = image_embedding[:, cache_state.tile_active_indices, :].contiguous()
        num_active = cache_state.tile_active_indices.shape[0]

        # V projection (no normalization needed)
        v = attn.to_v(active_embedding)
        active_V = v.view(bs, num_active, heads, head_dim)

        # Start V Phase1 immediately (async) - communication overlaps with Q/K norm
        v_handle = sparse_v_phase1_async(
            active_V=active_V,
            tile_active_indices=cache_state.tile_active_indices,
            tile_id=tile_id,
            shard_seqlen=shard_seqlen,
            tile_group=tile_group,
        )

        # Step 2b: Project Q and K, apply normalization (V Phase1 is in flight)
        q = attn.to_q(active_embedding)
        k = attn.to_k(active_embedding)
        active_Q = q.view(bs, num_active, heads, head_dim)
        active_K = k.view(bs, num_active, heads, head_dim)

        # Apply normalization to Q and K (V Phase1 communication overlaps here)
        norm_q = getattr(attn, 'norm_q', None)
        norm_k = getattr(attn, 'norm_k', None)
        if norm_q is not None:
            active_Q = norm_q(active_Q)
        if norm_k is not None:
            active_K = norm_k(active_K)

        # Step 3: Complete Q/K Phase1 and wait for V
        gpu_Q, gpu_K, gpu_V, gpu_indices = sparse_qk_phase1_and_complete_v(
            active_Q=active_Q,
            active_K=active_K,
            v_handle=v_handle,
            tile_id=tile_id,
            world_size=world_size,
            tiles_per_gpu=tiles_per_gpu,
        )

        # Step 4: Phase 2 - Inter-GPU all-to-all + merge with cached
        Q, K, V = embedding_sparse_phase2_alltoall_and_merge(
            gpu_active_Q=gpu_Q,
            gpu_active_K=gpu_K,
            gpu_active_V=gpu_V,
            gpu_active_indices=gpu_indices,
            cache_state=cache_state,
            cross_gpu_group=cross_gpu_group,
            tile_group=tile_group,
            tile_id=tile_id,
            shard_seqlen=shard_seqlen,
            world_size=world_size,
            tiles_per_gpu=tiles_per_gpu,
        )

        # Update embedding cache for next timestep
        cache_state.cached_ImgEmbedding_pre = image_embedding.clone()

        # Increment timestep after V (we process Q, K, V together in embedding major)
        cache_state.increment_timestep()

        return Q, K, V, True

    else:
        # FULL PATH: Full projection + full hierarchical all-to-all
        cache_state.total_calls += 1
        if cache_state.should_force_full_sync():
            cache_state.full_sync_calls += 1

        # Full Q, K, V projection
        query = attn.to_q(image_embedding)
        key = attn.to_k(image_embedding)
        value = attn.to_v(image_embedding)

        # Reshape to [bs, seq, heads, head_dim]
        query = query.view(bs, -1, heads, head_dim)
        key = key.view(bs, -1, heads, head_dim)
        value = value.view(bs, -1, heads, head_dim)

        # Apply normalization
        if hasattr(attn, 'norm_q') and attn.norm_q is not None:
            query = attn.norm_q(query)
        if hasattr(attn, 'norm_k') and attn.norm_k is not None:
            key = attn.norm_k(key)

        # Full hierarchical all-to-all (use existing implementation)
        from .hierarchical_alltoall import hierarchical_ulysses_alltoall_4D
        from .phase2_cache import set_current_tensor_type

        # Process Q, K, V through standard hierarchical all-to-all
        set_current_tensor_type('Q')
        Q = hierarchical_ulysses_alltoall_4D(
            query, scatter_idx=2, gather_idx=1, group=None,
            use_sync=True, tiles_per_gpu=tiles_per_gpu,
            tile_groups=[tile_group] * (world_size // tiles_per_gpu),
            cross_gpu_groups=[cross_gpu_group, cross_gpu_group],
        )

        set_current_tensor_type('K')
        K = hierarchical_ulysses_alltoall_4D(
            key, scatter_idx=2, gather_idx=1, group=None,
            use_sync=True, tiles_per_gpu=tiles_per_gpu,
            tile_groups=[tile_group] * (world_size // tiles_per_gpu),
            cross_gpu_groups=[cross_gpu_group, cross_gpu_group],
        )

        set_current_tensor_type('V')
        V = hierarchical_ulysses_alltoall_4D(
            value, scatter_idx=2, gather_idx=1, group=None,
            use_sync=True, tiles_per_gpu=tiles_per_gpu,
            tile_groups=[tile_group] * (world_size // tiles_per_gpu),
            cross_gpu_groups=[cross_gpu_group, cross_gpu_group],
        )

        # Cache embedding for next timestep's diff computation
        cache_state.cached_ImgEmbedding_pre = image_embedding.clone()

        # Note: cached_Q/K/V_post are updated by hierarchical_ulysses_alltoall_4D
        # when Q_MAJOR mode is enabled. For EMBEDDING_MAJOR, we need to store them here.
        # But since we're using the standard hierarchical all-to-all, it will handle caching.

        # Increment timestep
        cache_state.increment_timestep()

        return Q, K, V, False


# ============================================================================
# Step-to-Step L1 Diff Tracking
# ============================================================================
_step_l1_data = {}  # {step: [(layer_id, mean_l1, max_l1, median_l1), ...]}

def record_step_l1_diff(step: int, layer_id: int, mean_l1: float, max_l1: float, median_l1: float):
    """Record a step-to-step L1 diff measurement."""
    if step not in _step_l1_data:
        _step_l1_data[step] = []
    _step_l1_data[step].append((layer_id, mean_l1, max_l1, median_l1))


def print_step_l1_summary():
    """Print step-to-step L1 diff summary table."""
    if not _step_l1_data:
        print("[L1 Trend] No step-to-step L1 data recorded.")
        return
    print("\n" + "=" * 70)
    print("Step-to-Step Embedding L1 Diff Trend")
    print("=" * 70)
    print(f"{'Step':>4}  {'Mean L1':>12}  {'Median L1':>12}  {'Max L1':>12}  {'Layers':>6}")
    print("-" * 70)
    for step in sorted(_step_l1_data.keys()):
        entries = _step_l1_data[step]
        mean_l1s = [e[1] for e in entries]
        max_l1s = [e[2] for e in entries]
        median_l1s = [e[3] for e in entries]
        avg_mean = sum(mean_l1s) / len(mean_l1s)
        avg_median = sum(median_l1s) / len(median_l1s)
        overall_max = max(max_l1s)
        print(f"{step:>4}  {avg_mean:>12.6f}  {avg_median:>12.6f}  {overall_max:>12.6f}  {len(entries):>6}")
    print("=" * 70)


def get_step_l1_data() -> dict:
    """Get raw step-to-step L1 data for saving to file."""
    result = {}
    for step in sorted(_step_l1_data.keys()):
        entries = _step_l1_data[step]
        mean_l1s = [e[1] for e in entries]
        max_l1s = [e[2] for e in entries]
        median_l1s = [e[3] for e in entries]
        result[step] = {
            'avg_mean_l1': sum(mean_l1s) / len(mean_l1s),
            'avg_median_l1': sum(median_l1s) / len(median_l1s),
            'max_l1': max(max_l1s),
            'num_layers': len(entries),
            'per_layer': [{'layer_id': e[0], 'mean_l1': e[1], 'max_l1': e[2], 'median_l1': e[3]} for e in entries],
        }
    return result


def reset_step_l1_data():
    """Reset L1 tracking data."""
    _step_l1_data.clear()


# ============================================================================
# Module Exports
# ============================================================================
__all__ = [
    # Configuration
    'is_embedding_major_enabled',
    'get_embedding_cache_enabled',
    'get_embedding_cache_ratio',
    'get_embedding_cache_warmup',
    'get_embedding_cache_force_full_sync',
    'get_embedding_cache_profile',
    'print_embedding_cache_config',
    # State Management
    'EmbeddingCacheState',
    'get_embedding_cache_state',
    'reset_all_embedding_caches',
    # Thread-local
    'set_embedding_layer_id',
    'get_embedding_layer_id',
    'clear_embedding_layer_id',
    'set_embedding_tensor_type',
    'get_embedding_tensor_type',
    'clear_embedding_tensor_type',
    # Active Index Computation
    'compute_active_indices_from_embedding',
    'compute_tile_active_indices_for_sparse_projection',
    # Sparse Projection
    'sparse_linear_projection',
    'sparse_qkv_projection',
    # Sparse Hierarchical All-to-All
    'embedding_sparse_phase1_p2p',
    'embedding_sparse_phase2_alltoall_and_merge',
    # Main API
    'embedding_major_forward',
    # Step-to-step L1 tracking
    'record_step_l1_diff',
    'print_step_l1_summary',
    'get_step_l1_data',
    'reset_step_l1_data',
]
