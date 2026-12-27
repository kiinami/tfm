"""3D MPM solver plugin registry and built-in backends."""

from mpm.solvers import mlsmpm as _mlsmpm  # noqa: F401
from mpm.solvers.registry import get_solver, list_solvers, register_solver

__all__ = [
    "get_solver",
    "list_solvers",
    "register_solver",
]
