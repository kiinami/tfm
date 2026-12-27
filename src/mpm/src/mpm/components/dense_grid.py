"""Dense Eulerian background grid struct and indexing helpers."""

import warp as wp

from mpm.scene import DomainSpec


@wp.struct
class DenseGrid:
    """Eulerian background grid holding nodal mass and velocity buffers."""

    min_coord: wp.vec3
    max_coord: wp.vec3
    dimensions: wp.vec3ui
    cell_size: wp.vec3

    masses: wp.array3d[float]
    velocities: wp.array3d[wp.vec3]
    new_velocities: wp.array3d[wp.vec3]

    # @wp.struct wraps the class via update_wrapper, so classmethod objects
    # remain unbound on DenseGrid; staticmethod is callable on both class and
    # instance in Python 3.10+.
    @staticmethod
    def from_domain(
        domain: DomainSpec,
        device: str = "cuda",
    ) -> "DenseGrid":
        """Allocate a zero-initialized ``DenseGrid`` for ``domain``."""
        grid = DenseGrid()
        grid.min_coord = wp.vec3(*domain.min_coord)
        grid.max_coord = wp.vec3(*domain.max_coord)
        grid.dimensions = wp.vec3ui(*domain.dimensions)
        grid.cell_size = wp.vec3(*domain.cell_size)

        grid.masses = wp.zeros(
            shape=domain.dimensions,
            dtype=float,
            device=device,
        )
        grid.velocities = wp.zeros(
            shape=domain.dimensions,
            dtype=wp.vec3,
            device=device,
        )
        grid.new_velocities = wp.zeros(
            shape=domain.dimensions,
            dtype=wp.vec3,
            device=device,
        )
        return grid

    @property
    def flat_dimensions(self) -> int:
        """Return total number of grid nodes."""
        return (
            int(self.dimensions[0])
            * int(self.dimensions[1])
            * int(self.dimensions[2])
        )

    def min_size(self) -> float:
        """Return the smallest cell spacing along all three axes."""
        return float(
            min(self.cell_size[0], self.cell_size[1], self.cell_size[2]),
        )

    def clear(self) -> None:
        """Zero all nodal mass and velocity buffers."""
        self.masses.zero_()
        self.velocities.zero_()
        self.new_velocities.zero_()


@wp.func
def grid_index_from_flat(
    grid: DenseGrid,
    idx: wp.int32,
) -> tuple[wp.int32, wp.int32, wp.int32]:
    """Convert a flat node index into 3D ``(i, j, k)`` grid indices."""
    dim_y = int(grid.dimensions[1])
    dim_z = int(grid.dimensions[2])
    i = idx // (dim_y * dim_z)
    rem = idx % (dim_y * dim_z)
    j = rem // dim_z
    k = rem % dim_z
    return (i, j, k)


@wp.func
def grid_index_to_flat(
    grid: DenseGrid,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.int32:
    """Convert 3D ``(i, j, k)`` grid indices into a flat node index."""
    return (i * int(grid.dimensions[1]) + j) * int(grid.dimensions[2]) + k


@wp.func
def grid_index_to_coord(
    grid: DenseGrid,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.vec3:
    """Return the world-space coordinate of grid node ``(i, j, k)``."""
    return wp.vec3(
        grid.min_coord[0] + float(i) * grid.cell_size[0],
        grid.min_coord[1] + float(j) * grid.cell_size[1],
        grid.min_coord[2] + float(k) * grid.cell_size[2],
    )
