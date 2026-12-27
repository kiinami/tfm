"""Backend-agnostic 3D MPM scene specification dataclasses."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from mpm.config import PhysicsConfig
from mpm.materials.base import MaterialConfig
from mpm.materials.snow import SnowMaterial
from mpm.paths import asset_path


@dataclass(frozen=True)
class DomainSpec:
    """Eulerian background grid domain bounds and node counts."""

    min_coord: tuple[float, float, float]
    max_coord: tuple[float, float, float]
    dimensions: tuple[int, int, int]

    @property
    def cell_size(self) -> tuple[float, float, float]:
        """Return cell spacing along ``(x, y, z)``."""
        return (
            (self.max_coord[0] - self.min_coord[0]) / float(self.dimensions[0]),
            (self.max_coord[1] - self.min_coord[1]) / float(self.dimensions[1]),
            (self.max_coord[2] - self.min_coord[2]) / float(self.dimensions[2]),
        )

    @property
    def min_cell_size(self) -> float:
        """Return the smallest cell spacing across all axes."""
        return min(self.cell_size)


@dataclass(frozen=True)
class SphereEmitter:
    """Particle emitter sampling points uniformly inside a 3D sphere."""

    center: tuple[float, float, float]
    radius: float
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    material: MaterialConfig = field(default_factory=SnowMaterial)
    particle_diam: float | None = None
    seed: int = 0


@dataclass(frozen=True)
class MeshEmitter:
    """Particle emitter sampling points inside a closed triangle mesh."""

    path: str | Path
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    material: MaterialConfig = field(default_factory=SnowMaterial)
    particle_diam: float | None = None
    seed: int = 0
    max_attempts: int = 1000
    up_axis: Literal["y", "z"] = "y"

    @property
    def resolved_path(self) -> Path:
        """Resolve the mesh path under the configured assets directory."""
        return asset_path(self.path)


type Emitter = SphereEmitter | MeshEmitter


@dataclass(frozen=True)
class MeshObstacle:
    """Static collision mesh obstacle."""

    path: str | Path
    up_axis: Literal["y", "z"] = "y"

    @property
    def resolved_path(self) -> Path:
        """Resolve the obstacle mesh path under the assets directory."""
        return asset_path(self.path)


@dataclass(frozen=True)
class Scene:
    """Complete backend-independent description of a 3D MPM simulation."""

    name: str
    domain: DomainSpec
    emitters: tuple[Emitter, ...]
    obstacles: tuple[MeshObstacle, ...] = ()
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    duration: float = 4.0
    fps: int = 60

    def __post_init__(self) -> None:
        """Validate scene timing parameters."""
        if self.fps <= 0:
            msg = f"Scene fps must be > 0, got {self.fps}"
            raise ValueError(msg)
        if self.duration < 0.0:
            msg = f"Scene duration must be >= 0.0, got {self.duration}"
            raise ValueError(msg)
