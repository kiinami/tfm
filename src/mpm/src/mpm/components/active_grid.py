"""Active-node grid normalization and compaction component."""

import warp as wp

from mpm.components.dense_grid import (
    DenseGrid,
    grid_index_from_flat,
    grid_index_to_flat,
)
from mpm.math import EPSILON


@wp.kernel
def k_normalize_grid(grid: DenseGrid, active_flags: wp.array[int]):
    """Divide nodal momentum by mass and mark active nodes."""
    i, j, k = wp.tid()

    mass = grid.masses[i, j, k]
    idx = grid_index_to_flat(grid, i, j, k)

    if mass > EPSILON:
        grid.velocities[i, j, k] = grid.velocities[i, j, k] / mass
        active_flags[idx] = 1
    else:
        grid.velocities[i, j, k] = wp.vec3(0.0, 0.0, 0.0)
        active_flags[idx] = 0


@wp.kernel
def k_collect_active_nodes(
    grid: DenseGrid,
    active_flags: wp.array[int],
    active_offsets: wp.array[int],
    active_nodes: wp.array[wp.vec3i],
    active_count: wp.array[int],
):
    """Scatter active ``(i, j, k)`` indices into a compact array."""
    flat_idx = wp.tid()
    dim_x = int(grid.dimensions[0])
    dim_y = int(grid.dimensions[1])
    dim_z = int(grid.dimensions[2])
    total_elements = dim_x * dim_y * dim_z

    if active_flags[flat_idx] == 1:
        offset = active_offsets[flat_idx]
        i, j, k = grid_index_from_flat(grid, flat_idx)
        active_nodes[offset] = wp.vec3i(i, j, k)

    if flat_idx == total_elements - 1:
        active_count[0] = active_offsets[flat_idx] + active_flags[flat_idx]


class ActiveGrid:
    """Fixed-capacity active grid node compaction via prefix sum."""

    flags: wp.array[int]
    offsets: wp.array[int]
    nodes: wp.array[wp.vec3i]
    count: wp.array[int]
    _device: str

    def __init__(self, grid: DenseGrid, device: str = "cuda") -> None:
        """Allocate compaction buffers sized for ``grid`` on ``device``."""
        flat_size = grid.flat_dimensions
        self._device = device
        self.flags = wp.zeros(shape=[flat_size], dtype=wp.int32, device=device)
        self.offsets = wp.zeros(
            shape=[flat_size],
            dtype=wp.int32,
            device=device,
        )
        self.nodes = wp.zeros(
            shape=[flat_size],
            dtype=wp.vec3i,
            device=device,
        )
        self.count = wp.zeros(shape=1, dtype=wp.int32, device=device)

    def record_compact(self, grid: DenseGrid) -> None:
        """Record normalization and active-node compaction for ``grid``."""
        wp.launch(
            kernel=k_normalize_grid,
            dim=grid.dimensions,
            inputs=[grid, self.flags],
            device=self._device,
        )
        wp.utils.array_scan(self.flags, self.offsets, inclusive=False)
        wp.launch(
            kernel=k_collect_active_nodes,
            dim=grid.flat_dimensions,
            inputs=[
                grid,
                self.flags,
                self.offsets,
                self.nodes,
                self.count,
            ],
            device=self._device,
        )
