"""Unified 3D Material Point Method (MPM) simulator package."""

from mpm.config import Method, PhysicsConfig, SolverConfig
from mpm.materials.snow import SnowMaterial
from mpm.runner import RunResult, RunSpec, run_simulation
from mpm.scene import (
    DomainSpec,
    MeshEmitter,
    MeshObstacle,
    Scene,
    SphereEmitter,
)
from mpm.solvers import get_solver, list_solvers

__all__ = [
    "DomainSpec",
    "MeshEmitter",
    "MeshObstacle",
    "Method",
    "PhysicsConfig",
    "RunResult",
    "RunSpec",
    "Scene",
    "SnowMaterial",
    "SolverConfig",
    "SphereEmitter",
    "get_solver",
    "list_solvers",
    "run_simulation",
]
