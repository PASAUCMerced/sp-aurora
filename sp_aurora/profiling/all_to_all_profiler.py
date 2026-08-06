"""
All-to-all communication profiler for Ulysses attention

This module provides profiling capabilities for all-to-all operations,
tracking data transfer volumes, timing, and bandwidth utilization.

Global profiling control:
    Set SP_AURORA_DISABLE_PROFILING=1 to disable ALL breakdown profiling.
    This removes profiler overhead for accurate end-to-end timing comparison.
"""

import time
import torch
import torch.distributed as dist
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
import csv
import os
from datetime import datetime

# Global switch to disable ALL profiling (for accurate end-to-end timing)
PROFILING_DISABLED = os.environ.get('SP_AURORA_DISABLE_PROFILING', '0').lower() in ['1', 'true', 'yes']


@dataclass
class AllToAllStats:
    """Statistics for a single all-to-all operation"""
    operation_id: int
    layer_name: str
    rank: int
    world_size: int
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    data_volume_mb: float
    time_ms: float
    bandwidth_gbps: float
    timestamp: float


class AllToAllProfiler:
    """
    Profiler for all-to-all communication operations in Ulysses attention
    
    Example usage:
        profiler = AllToAllProfiler()
        profiler.start()
        
        # Profile an all-to-all operation
        stats = profiler.profile_all_to_all(
            tensor, "layer_1", input_shape, output_shape
        )
        
        profiler.stop()
        profiler.print_summary()
        profiler.export_csv("profile_results.csv")
    """
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.stats: List[AllToAllStats] = []
        self.layer_stats: Dict[str, List[AllToAllStats]] = defaultdict(list)
        self.operation_counter = 0
        self.start_time = None
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self._active = False
    
    def __enter__(self):
        """Context manager entry"""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop()
        return False
    
    def start(self):
        """Start profiling"""
        if self.enabled:
            self._active = True
            self.start_time = time.time()
            self.stats = []
            self.layer_stats = defaultdict(list)
            self.operation_counter = 0
    
    def stop(self):
        """Stop profiling"""
        self._active = False
    
    def profile_all_to_all(
        self,
        tensor: torch.Tensor,
        layer_name: str = "unknown",
        output_shape: Optional[Tuple[int, ...]] = None,
        pre_hook: Optional[callable] = None,
        post_hook: Optional[callable] = None
    ) -> Tuple[torch.Tensor, Optional[AllToAllStats]]:
        """
        Profile an all-to-all operation
        
        Args:
            tensor: Input tensor for all-to-all
            layer_name: Name of the layer/operation for tracking
            output_shape: Expected output shape (if None, same as input)
            pre_hook: Optional function to call before all-to-all
            post_hook: Optional function to call after all-to-all
            
        Returns:
            Tuple of (output_tensor, stats) where stats is None if profiling is disabled
        """
        # Global kill switch - skip all profiling
        if PROFILING_DISABLED or not self.enabled or not self._active:
            # Just pass through without profiling
            if pre_hook:
                pre_hook()
            # Note: actual all-to-all operation should be performed by caller
            if post_hook:
                post_hook()
            return tensor, None
        
        # Record input shape and calculate data volume
        input_shape = tuple(tensor.shape)
        if output_shape is None:
            output_shape = input_shape
        
        # Calculate data volume in MB
        # For all-to-all, each rank sends/receives (world_size-1)/world_size of its data
        bytes_per_element = tensor.element_size()
        total_elements = tensor.numel()
        data_volume_bytes = total_elements * bytes_per_element * (self.world_size - 1) / self.world_size
        data_volume_mb = data_volume_bytes / (1024 * 1024)
        
        # Time the operation
        start_time = time.time()
        
        if pre_hook:
            pre_hook()
        
        # Note: The actual all-to-all operation is performed by the caller
        # This allows us to wrap existing code without modifying the communication
        
        end_time = time.time()
        
        if post_hook:
            post_hook()
        
        # Calculate timing and bandwidth
        time_ms = (end_time - start_time) * 1000
        time_sec = time_ms / 1000
        bandwidth_gbps = (data_volume_bytes * 8) / (time_sec * 1e9) if time_sec > 0 else 0
        
        # Create statistics record
        stats = AllToAllStats(
            operation_id=self.operation_counter,
            layer_name=layer_name,
            rank=self.rank,
            world_size=self.world_size,
            input_shape=input_shape,
            output_shape=output_shape,
            data_volume_mb=data_volume_mb,
            time_ms=time_ms,
            bandwidth_gbps=bandwidth_gbps,
            timestamp=time.time()
        )
        
        # Store statistics
        self.stats.append(stats)
        self.layer_stats[layer_name].append(stats)
        self.operation_counter += 1
        
        return tensor, stats
    
    def record_all_to_all(
        self,
        input_shape: Tuple[int, ...],
        output_shape: Tuple[int, ...],
        time_ms: float,
        layer_name: str = "unknown",
        bytes_per_element: int = 2,  # default to fp16
        process_group: Optional[Any] = None  # Add process group parameter
    ):
        """
        Record statistics for an all-to-all operation that was already performed

        This is useful when integrating with existing code where timing is done externally

        Args:
            input_shape: Shape of input tensor
            output_shape: Shape of output tensor
            time_ms: Time taken for the operation in milliseconds
            layer_name: Name of the layer/operation
            bytes_per_element: Size of each element in bytes (default: 2 for fp16)
            process_group: Optional process group used for the all-to-all operation
        """
        # Global kill switch - skip all profiling
        if PROFILING_DISABLED:
            return

        if not self.enabled or not self._active:
            return
        
        # Determine world size from process group if provided
        if process_group is not None:
            world_size = dist.get_world_size(process_group)
        else:
            world_size = self.world_size
        
        # Calculate data volume
        total_elements = 1
        for dim in input_shape:
            total_elements *= dim
        
        data_volume_bytes = total_elements * bytes_per_element * (world_size - 1) / world_size
        data_volume_mb = data_volume_bytes / (1024 * 1024)
        
        # Calculate bandwidth
        time_sec = time_ms / 1000
        bandwidth_gbps = (data_volume_bytes * 8) / (time_sec * 1e9) if time_sec > 0 else 0
        
        # Create and store statistics
        stats = AllToAllStats(
            operation_id=self.operation_counter,
            layer_name=layer_name,
            rank=self.rank,
            world_size=world_size,  # Use the determined world_size
            input_shape=input_shape,
            output_shape=output_shape,
            data_volume_mb=data_volume_mb,
            time_ms=time_ms,
            bandwidth_gbps=bandwidth_gbps,
            timestamp=time.time()
        )
        
        self.stats.append(stats)
        self.layer_stats[layer_name].append(stats)
        self.operation_counter += 1
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics"""
        if not self.stats:
            return {}
        
        total_volume_mb = sum(s.data_volume_mb for s in self.stats)
        total_time_ms = sum(s.time_ms for s in self.stats)
        avg_bandwidth_gbps = sum(s.bandwidth_gbps for s in self.stats) / len(self.stats)
        
        layer_summaries = {}
        for layer_name, layer_stats in self.layer_stats.items():
            layer_summaries[layer_name] = {
                "count": len(layer_stats),
                "total_volume_mb": sum(s.data_volume_mb for s in layer_stats),
                "total_time_ms": sum(s.time_ms for s in layer_stats),
                "avg_bandwidth_gbps": sum(s.bandwidth_gbps for s in layer_stats) / len(layer_stats)
            }
        
        return {
            "rank": self.rank,
            "world_size": self.world_size,
            "total_operations": len(self.stats),
            "total_volume_mb": total_volume_mb,
            "total_time_ms": total_time_ms,
            "avg_bandwidth_gbps": avg_bandwidth_gbps,
            "layer_summaries": layer_summaries
        }
    
    def print_summary(self):
        """Print summary to console"""
        summary = self.get_summary()
        if not summary:
            print("No profiling data collected")
            return
        
        print(f"\n{'='*60}")
        print(f"All-to-All Profiling Summary (Rank {summary['rank']}/{summary['world_size']})")
        print(f"{'='*60}")
        print(f"Total operations: {summary['total_operations']}")
        print(f"Total data volume: {summary['total_volume_mb']:.2f} MB")
        print(f"Total time: {summary['total_time_ms']:.2f} ms")
        print(f"Average bandwidth: {summary['avg_bandwidth_gbps']:.2f} Gbps")
        
        print(f"\n{'Layer':<20} {'Count':<8} {'Volume(MB)':<12} {'Time(ms)':<12} {'Avg BW(Gbps)':<12}")
        print("-" * 60)
        
        for layer_name, layer_summary in summary['layer_summaries'].items():
            print(f"{layer_name:<20} {layer_summary['count']:<8} "
                  f"{layer_summary['total_volume_mb']:<12.2f} "
                  f"{layer_summary['total_time_ms']:<12.2f} "
                  f"{layer_summary['avg_bandwidth_gbps']:<12.2f}")
    
    def export_csv(self, filename: str):
        """Export detailed statistics to CSV file"""
        if not self.stats:
            print("No profiling data to export")
            return
        
        # Create directory if needed
        os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else ".", exist_ok=True)
        
        with open(filename, 'w', newline='') as csvfile:
            fieldnames = [
                'operation_id', 'layer_name', 'rank', 'world_size',
                'input_shape', 'output_shape', 'data_volume_mb',
                'time_ms', 'bandwidth_gbps', 'timestamp'
            ]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for stats in self.stats:
                writer.writerow({
                    'operation_id': stats.operation_id,
                    'layer_name': stats.layer_name,
                    'rank': stats.rank,
                    'world_size': stats.world_size,
                    'input_shape': str(stats.input_shape),
                    'output_shape': str(stats.output_shape),
                    'data_volume_mb': f"{stats.data_volume_mb:.4f}",
                    'time_ms': f"{stats.time_ms:.4f}",
                    'bandwidth_gbps': f"{stats.bandwidth_gbps:.4f}",
                    'timestamp': stats.timestamp
                })
        
        print(f"Profiling data exported to: {filename}")
    
    def gather_all_ranks(self) -> Optional[List[List[AllToAllStats]]]:
        """
        Gather profiling data from all ranks (collective operation)
        
        Returns:
            List of stats from all ranks if on rank 0, None otherwise
        """
        if not dist.is_initialized():
            return [self.stats]
        
        # Gather all stats to rank 0
        gathered = [None] * self.world_size
        if self.rank == 0:
            gathered[0] = self.stats
            for src_rank in range(1, self.world_size):
                gathered[src_rank] = dist.recv(src=src_rank)
        else:
            dist.send(self.stats, dst=0)
        
        return gathered if self.rank == 0 else None


# Global profiler instance for convenience
_global_profiler: Optional[AllToAllProfiler] = None


def get_global_profiler() -> AllToAllProfiler:
    """Get or create the global profiler instance"""
    global _global_profiler
    if _global_profiler is None:
        _global_profiler = AllToAllProfiler()
    return _global_profiler


def set_global_profiler(profiler: Optional[AllToAllProfiler]):
    """Set the global profiler instance"""
    global _global_profiler
    _global_profiler = profiler