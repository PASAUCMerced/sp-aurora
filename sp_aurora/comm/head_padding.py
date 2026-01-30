"""Head padding utilities for Ulysses sequence parallelism.

This module provides utilities to pad/unpad attention heads when num_heads
is not evenly divisible by ulysses_degree. This allows models like SD 3.5
(38 heads) to use Ulysses parallelism with 4 GPUs.

Example:
    # 38 heads with ulysses_degree=4 -> pad to 40 heads
    ctx = HeadPaddingContext(num_heads=38, ulysses_degree=4)

    # Before forward all-to-all (scatter heads)
    query_padded = ctx.pad(query, head_dim=2)  # 38 -> 40 heads

    # ... all-to-all communication ...

    # After backward all-to-all (gather heads)
    output = ctx.unpad(output_padded, head_dim=2)  # 40 -> 38 heads
"""

import math
import torch
from typing import Optional


def compute_padded_heads(num_heads: int, ulysses_degree: int) -> int:
    """Compute the padded head count for Ulysses parallelism.

    Args:
        num_heads: Original number of attention heads
        ulysses_degree: Number of Ulysses parallel ranks

    Returns:
        Padded head count that is divisible by ulysses_degree

    Example:
        >>> compute_padded_heads(38, 4)  # SD 3.5
        40
        >>> compute_padded_heads(24, 4)  # Already divisible
        24
        >>> compute_padded_heads(19, 4)  # Prime number
        20
    """
    if ulysses_degree <= 0:
        raise ValueError(f"ulysses_degree must be positive, got {ulysses_degree}")
    if num_heads <= 0:
        raise ValueError(f"num_heads must be positive, got {num_heads}")

    if num_heads % ulysses_degree == 0:
        return num_heads
    return math.ceil(num_heads / ulysses_degree) * ulysses_degree


def needs_head_padding(num_heads: int, ulysses_degree: int) -> bool:
    """Check if head padding is needed.

    Args:
        num_heads: Original number of attention heads
        ulysses_degree: Number of Ulysses parallel ranks

    Returns:
        True if padding is needed (num_heads % ulysses_degree != 0)
    """
    return num_heads % ulysses_degree != 0


def pad_heads(
    tensor: torch.Tensor,
    num_heads: int,
    padded_heads: int,
    head_dim: int = 2,
    pad_value: float = 0.0
) -> torch.Tensor:
    """Pad tensor with virtual heads before forward all-to-all.

    Args:
        tensor: Input tensor, typically (batch, seq_len, num_heads, head_size)
        num_heads: Original number of heads
        padded_heads: Target padded head count
        head_dim: Dimension index for heads (default: 2)
        pad_value: Value to fill padding with (default: 0.0)

    Returns:
        Padded tensor with shape[head_dim] == padded_heads

    Note:
        Zero-padding is used because:
        1. Attention softmax will give zero weight to padded heads
        2. Zero values don't affect the attention computation
        3. Memory overhead is minimal (only pad_count extra heads)
    """
    if num_heads == padded_heads:
        return tensor

    if padded_heads < num_heads:
        raise ValueError(f"padded_heads ({padded_heads}) must be >= num_heads ({num_heads})")

    pad_count = padded_heads - num_heads

    # Build padding tensor shape
    pad_shape = list(tensor.shape)
    pad_shape[head_dim] = pad_count

    # Create padding tensor (zeros for attention compatibility)
    if pad_value == 0.0:
        padding = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
    else:
        padding = torch.full(pad_shape, pad_value, dtype=tensor.dtype, device=tensor.device)

    # Concatenate along head dimension
    return torch.cat([tensor, padding], dim=head_dim)


def unpad_heads(
    tensor: torch.Tensor,
    num_heads: int,
    padded_heads: int,
    head_dim: int = 2
) -> torch.Tensor:
    """Remove padding from tensor after backward all-to-all.

    After the backward all-to-all (scatter=1, gather=2), each rank has:
    - Input: (batch, seq_len/P, padded_heads, head_size)
    - We need to remove the virtual heads to get original shape

    Args:
        tensor: Padded tensor
        num_heads: Original number of heads (before padding)
        padded_heads: Current padded head count
        head_dim: Dimension index for heads (default: 2)

    Returns:
        Tensor with padding removed, shape[head_dim] == num_heads
    """
    if num_heads == padded_heads:
        return tensor

    if num_heads > padded_heads:
        raise ValueError(f"num_heads ({num_heads}) must be <= padded_heads ({padded_heads})")

    # Use narrow for efficient slicing without copy
    return tensor.narrow(head_dim, 0, num_heads)


class HeadPaddingContext:
    """Context manager for head padding in Ulysses parallelism.

    This class manages the state needed for head padding/unpadding operations
    throughout the attention forward pass. It's designed to be zero-overhead
    when padding is not needed.

    Example:
        # In xFuserLongContextAttention.__init__
        self.head_pad_ctx = HeadPaddingContext(
            num_heads=model_num_heads,
            ulysses_degree=ulysses_world_size,
            enabled=config.enable_head_padding
        )

        # In forward pass
        if self.head_pad_ctx.enabled:
            query = self.head_pad_ctx.pad(query)
            key = self.head_pad_ctx.pad(key)
            value = self.head_pad_ctx.pad(value)

        # ... all-to-all and attention ...

        if self.head_pad_ctx.enabled:
            output = self.head_pad_ctx.unpad(output)

    Attributes:
        num_heads: Original head count
        ulysses_degree: Ulysses parallelism degree
        enabled: Whether padding is active
        padded_heads: Target padded head count
        pad_count: Number of virtual heads added
    """

    def __init__(
        self,
        num_heads: int,
        ulysses_degree: int,
        enabled: bool = True
    ):
        """Initialize head padding context.

        Args:
            num_heads: Original number of attention heads
            ulysses_degree: Number of Ulysses parallel ranks
            enabled: Whether to enable padding (can be disabled via config)
        """
        self.num_heads = num_heads
        self.ulysses_degree = ulysses_degree

        # Only enable if padding is needed AND explicitly enabled
        self.enabled = enabled and needs_head_padding(num_heads, ulysses_degree)

        if self.enabled:
            self.padded_heads = compute_padded_heads(num_heads, ulysses_degree)
            self.pad_count = self.padded_heads - num_heads
        else:
            self.padded_heads = num_heads
            self.pad_count = 0

    def pad(self, tensor: torch.Tensor, head_dim: int = 2) -> torch.Tensor:
        """Pad tensor with virtual heads.

        Args:
            tensor: Input tensor
            head_dim: Head dimension index

        Returns:
            Padded tensor (or original if padding not needed)
        """
        if not self.enabled:
            return tensor
        return pad_heads(tensor, self.num_heads, self.padded_heads, head_dim)

    def unpad(self, tensor: torch.Tensor, head_dim: int = 2) -> torch.Tensor:
        """Remove virtual head padding.

        Args:
            tensor: Padded tensor
            head_dim: Head dimension index

        Returns:
            Unpadded tensor (or original if padding not needed)
        """
        if not self.enabled:
            return tensor
        return unpad_heads(tensor, self.num_heads, self.padded_heads, head_dim)

    def __repr__(self) -> str:
        return (
            f"HeadPaddingContext(num_heads={self.num_heads}, "
            f"ulysses_degree={self.ulysses_degree}, "
            f"enabled={self.enabled}, "
            f"padded_heads={self.padded_heads}, "
            f"pad_count={self.pad_count})"
        )
