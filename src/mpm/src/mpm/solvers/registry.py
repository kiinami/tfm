"""Registry for 3D MPM solver plugins."""

from typing import TypeVar

from mpm.protocol import Solver

_TSolver = TypeVar("_TSolver", bound=Solver)
_SOLVERS: dict[str, type[Solver]] = {}


def register_solver(cls: type[_TSolver]) -> type[_TSolver]:
    """Register a solver class under its ``name`` attribute."""
    existing = _SOLVERS.get(cls.name)
    if existing is not None and existing is not cls:
        msg = (
            f"Solver {cls.name!r} is already registered to {existing.__name__}"
        )
        raise ValueError(msg)
    _SOLVERS[cls.name] = cls
    return cls


def get_solver(name: str) -> type[Solver]:
    """Return the registered solver class for ``name``."""
    if name not in _SOLVERS:
        available = ", ".join(list_solvers()) or "(none)"
        msg = f"Unknown solver {name!r}; available solvers: {available}"
        raise KeyError(msg)
    return _SOLVERS[name]


def list_solvers() -> list[str]:
    """Return sorted names of all registered solver plugins."""
    return sorted(_SOLVERS)
