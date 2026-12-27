"""Implicit velocity solver protocol and matrix-free CR component."""

from collections.abc import Callable
from typing import Protocol

import warp as wp
from warp.optim.linear import CR, LinearOperator, cr

from mpm.components.active_grid import ActiveGrid
from mpm.components.dense_grid import DenseGrid


class ImplicitSolver(Protocol):
    """Protocol for implicit velocity solvers invocable in CUDA graphs."""

    def record_solve(self) -> None:
        """Record the implicit velocity solve into the active CUDA graph."""
        ...


@wp.kernel
def k_gather_sqrt_mass(
    grid: DenseGrid,
    active_nodes: wp.array[wp.vec3i],
    active_count: wp.array[int],
    sqrt_mass: wp.array[float],
):
    """Gather ``sqrt(m)`` for each active grid node."""
    active_id = wp.tid()
    if active_id >= active_count[0]:
        return

    coord = active_nodes[active_id]
    i, j, k = coord[0], coord[1], coord[2]
    sqrt_mass[active_id] = wp.sqrt(grid.masses[i, j, k])


@wp.kernel
def k_gather_rhs(
    grid: DenseGrid,
    active_nodes: wp.array[wp.vec3i],
    active_count: wp.array[int],
    sqrt_mass: wp.array[float],
    rhs: wp.array[wp.vec3],
):
    """Assemble the mass-symmetrized right-hand side ``M^{1/2} v*``."""
    active_id = wp.tid()
    if active_id >= active_count[0]:
        return

    coord = active_nodes[active_id]
    i, j, k = coord[0], coord[1], coord[2]
    v_star = grid.new_velocities[i, j, k]
    rhs[active_id] = sqrt_mass[active_id] * v_star


@wp.kernel
def k_unscale_by_sqrt_mass(
    sqrt_mass: wp.array[float],
    active_count: wp.array[int],
    y: wp.array[wp.vec3],
    x_out: wp.array[wp.vec3],
):
    """Unscale CR state ``y`` back to velocity space ``M^{-1/2} y``."""
    tid = wp.tid()
    if tid >= active_count[0]:
        x_out[tid] = wp.vec3(0.0)
        return
    x_out[tid] = y[tid] / sqrt_mass[tid]


@wp.kernel
def k_matvec(
    sqrt_mass: wp.array[float],
    hx: wp.array[wp.vec3],
    active_count: wp.array[int],
    constrained: wp.array[int],
    beta_dt2: wp.array[float],
    y: wp.array[wp.vec3],
    y_other: wp.array[wp.vec3],
    z: wp.array[wp.vec3],
    alpha: float,
    beta: float,
):
    """Apply ``alpha * (I + beta_dt2 * M^{-1/2} H M^{-1/2}) y + beta * y2``."""
    tid = wp.tid()
    b_dt2 = beta_dt2[0]
    if tid >= active_count[0] or constrained[tid] == 1:
        z[tid] = alpha * y[tid] + beta * y_other[tid]
        return
    z[tid] = (
        alpha * (y[tid] + b_dt2 * hx[tid] / sqrt_mass[tid])
        + beta * y_other[tid]
    )


@wp.kernel
def k_scatter_solution(
    grid: DenseGrid,
    active_nodes: wp.array[wp.vec3i],
    active_count: wp.array[int],
    sqrt_mass: wp.array[float],
    solution: wp.array[wp.vec3],
):
    """Scatter ``M^{-1/2} y`` back into ``grid.new_velocities``."""
    active_id = wp.tid()
    if active_id >= active_count[0]:
        return

    coord = active_nodes[active_id]
    i, j, k = coord[0], coord[1], coord[2]
    grid.new_velocities[i, j, k] = solution[active_id] / sqrt_mass[active_id]


class MatrixFreeCR:
    """Matrix-free Conjugate Residuals solver for implicit MPM updates."""

    _grid: DenseGrid
    _active_grid: ActiveGrid
    _constrained: wp.array[int]
    _beta_dt2: wp.array[float]
    _device: str
    _hessian_action: Callable[[wp.array[wp.vec3], wp.array[wp.vec3]], None]

    _rhs: wp.array[wp.vec3]
    _solution: wp.array[wp.vec3]
    _node_sqrt_mass: wp.array[float]
    _v_candidate: wp.array[wp.vec3]
    _hx: wp.array[wp.vec3]
    _operator: LinearOperator
    _cr: CR

    def __init__(
        self,
        grid: DenseGrid,
        active_grid: ActiveGrid,
        constrained: wp.array[int],
        beta_dt2: wp.array[float],
        tol: float,
        maxiter: int,
        device: str,
        hessian_action: Callable[[wp.array[wp.vec3], wp.array[wp.vec3]], None],
    ) -> None:
        """Bind buffers and construct the matrix-free CR operator."""
        self._grid = grid
        self._active_grid = active_grid
        self._constrained = constrained
        self._beta_dt2 = beta_dt2
        self._device = device
        self._hessian_action = hessian_action

        flat_size = grid.flat_dimensions
        self._rhs = wp.zeros(shape=[flat_size], dtype=wp.vec3, device=device)
        self._solution = wp.zeros(
            shape=[flat_size],
            dtype=wp.vec3,
            device=device,
        )
        self._node_sqrt_mass = wp.zeros(
            shape=[flat_size],
            dtype=float,
            device=device,
        )
        self._v_candidate = wp.zeros(
            shape=[flat_size],
            dtype=wp.vec3,
            device=device,
        )
        self._hx = wp.zeros(shape=[flat_size], dtype=wp.vec3, device=device)

        def matvec(
            y: wp.array[wp.vec3],
            y_other: wp.array[wp.vec3],
            z: wp.array[wp.vec3],
            alpha: float,
            beta: float,
        ) -> None:
            wp.launch(
                kernel=k_unscale_by_sqrt_mass,
                dim=len(y),
                inputs=[
                    self._node_sqrt_mass,
                    self._active_grid.count,
                    y,
                    self._v_candidate,
                ],
                device=self._device,
            )
            self._hx.zero_()
            self._hessian_action(self._v_candidate, self._hx)
            wp.launch(
                kernel=k_matvec,
                dim=len(y),
                inputs=[
                    self._node_sqrt_mass,
                    self._hx,
                    self._active_grid.count,
                    self._constrained,
                    self._beta_dt2,
                    y,
                    y_other,
                    z,
                    alpha,
                    beta,
                ],
                device=self._device,
            )

        self._operator = LinearOperator(
            shape=(flat_size, flat_size),
            dtype=wp.vec3,
            device=device,
            matvec=matvec,
        )
        self._cr = cr(
            self._operator,
            self._rhs,
            self._solution,
            tol=tol,
            maxiter=maxiter,
            check_every=0,
            run=False,
        )

    def record_solve(self) -> None:
        """Record gather, CR solve, and scatter kernels."""
        flat_size = self._grid.flat_dimensions
        wp.launch(
            kernel=k_gather_sqrt_mass,
            dim=flat_size,
            inputs=[
                self._grid,
                self._active_grid.nodes,
                self._active_grid.count,
                self._node_sqrt_mass,
            ],
            device=self._device,
        )
        wp.launch(
            kernel=k_gather_rhs,
            dim=flat_size,
            inputs=[
                self._grid,
                self._active_grid.nodes,
                self._active_grid.count,
                self._node_sqrt_mass,
                self._rhs,
            ],
            device=self._device,
        )
        self._solution.assign(self._rhs)
        self._cr()
        wp.launch(
            kernel=k_scatter_solution,
            dim=flat_size,
            inputs=[
                self._grid,
                self._active_grid.nodes,
                self._active_grid.count,
                self._node_sqrt_mass,
                self._solution,
            ],
            device=self._device,
        )
