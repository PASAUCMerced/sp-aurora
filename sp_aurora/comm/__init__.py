from .all_to_all import SeqAllToAll4D, SeqAllToAll5D, all_to_all_4D, all_to_all_5D, seq_all_to_all_4d_inference
from .hierarchical_alltoall import (
    hierarchical_ulysses_alltoall_4D,
    hierarchical_phase1_async,
    hierarchical_complete_alltoall,
    hierarchical_batched_qkv_alltoall,
    Phase1Handle,
    is_vfirst_overlap_enabled,
)
from .head_padding import (
    HeadPaddingContext,
    compute_padded_heads,
    needs_head_padding,
    pad_heads,
    unpad_heads,
)
# Phase 2 cache optimization (V-MAJOR mode)
from .phase2_cache import (
    Phase2CacheState,
    # V-MAJOR mode
    V_MAJOR_compute_active_indices,
    v_major_hierarchical_alltoall,
    is_v_major_enabled,
    get_phase2_cache_major,
    # Cache state management
    get_phase2_cache_state,
    reset_all_phase2_caches,
    reset_phase2_call_counter,
    # Configuration getters
    get_phase2_cache_enabled,
    get_phase2_cache_ratio,
    get_phase2_cache_warmup,
    get_phase2_cache_force_full_sync,
    get_phase2_cache_profile,
    is_phase2_cache_enabled,
    print_phase2_cache_config,
    # Thread-local layer ID for cache mapping
    set_current_layer_id,
    get_current_layer_id,
    clear_current_layer_id,
    # Thread-local tensor type (used by EMBEDDING-MAJOR path)
    set_current_tensor_type,
    get_current_tensor_type,
    clear_current_tensor_type,
    # Active indices API (used by EMBEDDING-MAJOR path)
    set_current_active_indices,
    get_current_active_indices,
    clear_current_active_indices,
    # Token selection profiling
    get_token_selection_profile,
    reset_token_selection_profile,
    save_token_selection_profile,
    # Memory profiling
    get_phase2_cache_memory,
    print_phase2_cache_memory,
    save_phase2_cache_memory,
)
# Phase 2 cache optimization (EMBEDDING_MAJOR mode)
from .embedding_cache import (
    EmbeddingCacheState,
    is_embedding_major_enabled,
    get_embedding_cache_state,
    reset_all_embedding_caches,
    compute_active_indices_from_embedding,
    sparse_qkv_projection,
    embedding_sparse_phase1_p2p,
    embedding_sparse_phase2_alltoall_and_merge,
    embedding_major_forward,
    print_embedding_cache_config,
)

__all__ = [
    'SeqAllToAll4D',
    'SeqAllToAll5D',
    'all_to_all_4D',
    'all_to_all_5D',
    'seq_all_to_all_4d_inference',
    # Hierarchical all-to-all
    'hierarchical_ulysses_alltoall_4D',
    # V-First async optimization
    'hierarchical_phase1_async',
    'hierarchical_complete_alltoall',
    'hierarchical_batched_qkv_alltoall',
    'Phase1Handle',
    'is_vfirst_overlap_enabled',
    # Head padding for non-divisible num_heads
    'HeadPaddingContext',
    'compute_padded_heads',
    'needs_head_padding',
    'pad_heads',
    'unpad_heads',
    # Phase 2 cache optimization (V-MAJOR mode)
    'Phase2CacheState',
    # V-MAJOR mode
    'V_MAJOR_compute_active_indices',
    'v_major_hierarchical_alltoall',
    'is_v_major_enabled',
    'get_phase2_cache_major',
    # Cache state management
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
    'print_phase2_cache_config',
    # Thread-local layer ID for cache mapping
    'set_current_layer_id',
    'get_current_layer_id',
    'clear_current_layer_id',
    # Thread-local tensor type (used by EMBEDDING-MAJOR path)
    'set_current_tensor_type',
    'get_current_tensor_type',
    'clear_current_tensor_type',
    # Active indices API (used by EMBEDDING-MAJOR path)
    'set_current_active_indices',
    'get_current_active_indices',
    'clear_current_active_indices',
    # Token selection profiling
    'get_token_selection_profile',
    'reset_token_selection_profile',
    'save_token_selection_profile',
    # Memory profiling
    'get_phase2_cache_memory',
    'print_phase2_cache_memory',
    'save_phase2_cache_memory',
    # Embedding-major cache optimization (EMBEDDING_MAJOR mode)
    'EmbeddingCacheState',
    'is_embedding_major_enabled',
    'get_embedding_cache_state',
    'reset_all_embedding_caches',
    'compute_active_indices_from_embedding',
    'sparse_qkv_projection',
    'embedding_sparse_phase1_p2p',
    'embedding_sparse_phase2_alltoall_and_merge',
    'embedding_major_forward',
    'print_embedding_cache_config',
]
