"""Solver protocol and host-side render snapshot container."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol, Self, runtime_checkable

import numpy as np
import warp as wp

from mpm.config import SolverConfig
from mpm.scene import Scene


@dataclass
class RenderSnapshot:
    """Host-side particle state exported by a solver for visualization."""

    positions: np.ndarray
    densities: np.ndarray
    reference_densities: np.ndarray
    extra: dict[str, np.ndarray] = field(default_factory=dict)


@runtime_checkable
class Solver(Protocol):
    """Common interface implemented by all 3D MPM solver backends."""

    name: ClassVar[str]
    config_type: ClassVar[type[SolverConfig]]
    t: float
    obstacles: Sequence[wp.Mesh]

    @classmethod
    def from_scene(cls, scene: Scene, config: Any) -> Self:
        """Build a solver initialized from ``scene`` and ``config``."""
        ...

    def step(self) -> float:
        """Advance the simulation by one step and return its timestep ``dt``."""
        ...

    def snapshot(self) -> RenderSnapshot:
        """Return a host-side ``RenderSnapshot`` of the current state."""
        ...

    def stats(self) -> dict[str, float | int | str]:
        """Return runtime statistics for profiling and diagnostics."""
        ...
