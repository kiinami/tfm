"""Adaptive CFL timestep computation component."""

import warp as wp

from mpm.config import SimParams
from mpm.math import EPSILON_SQ


@wp.kernel
def k_compute_max_speed_sq(
    velocities: wp.array[wp.vec3],
    max_speed_sq: wp.array[float],
):
    """Compute the maximum squared particle speed via atomic max."""
    p = wp.tid()
    v = velocities[p]
    wp.atomic_max(max_speed_sq, 0, wp.dot(v, v))


@wp.kernel
def k_compute_dt(
    max_speed_sq: wp.array[float],
    min_cell_size: float,
    params: SimParams,
    dt: wp.array[float],
    beta_dt2: wp.array[float],
):
    """Compute clamped CFL timestep ``dt`` and ``implicit_beta * dt^2``."""
    speed = wp.sqrt(wp.max(max_speed_sq[0], EPSILON_SQ))
    step_dt = wp.max(
        params.min_dt,
        wp.min(params.cfl * min_cell_size / speed, params.max_dt),
    )
    dt[0] = step_dt
    beta_dt2[0] = params.implicit_beta * step_dt * step_dt


class CflTimestep:
    """CUDA-graph-compatible adaptive CFL timestep controller."""

    dt: wp.array[float]
    beta_dt2: wp.array[float]
    _max_speed_sq: wp.array[float]
    _min_cell_size: float
    _params: SimParams
    _device: str

    def __init__(
        self,
        min_cell_size: float,
        params: SimParams,
        device: str = "cuda",
    ) -> None:
        """Allocate timestep device scalars and initialize ``dt`` to max."""
        self._min_cell_size = float(min_cell_size)
        self._params = params
        self._device = device

        self.dt = wp.zeros(1, dtype=float, device=device)
        self.dt.fill_(float(params.max_dt))
        self.beta_dt2 = wp.zeros(1, dtype=float, device=device)
        self._max_speed_sq = wp.zeros(1, dtype=float, device=device)

    def record_update(self, velocities: wp.array[wp.vec3]) -> None:
        """Record max-speed reduction and CFL timestep update kernels."""
        wp.launch(
            kernel=k_compute_max_speed_sq,
            dim=len(velocities),
            inputs=[velocities, self._max_speed_sq],
            device=self._device,
        )
        wp.launch(
            kernel=k_compute_dt,
            dim=1,
            inputs=[
                self._max_speed_sq,
                self._min_cell_size,
                self._params,
                self.dt,
                self.beta_dt2,
            ],
            device=self._device,
        )

    def record_clear(self) -> None:
        """Zero the max-speed accumulator for the next simulation step."""
        self._max_speed_sq.zero_()

    def read_dt(self) -> float:
        """Synchronize and return the most recent timestep scalar."""
        return float(self.dt.numpy()[0])
