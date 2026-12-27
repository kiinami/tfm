"""Shared registry of 3D MPM simulation scenes."""

from collections.abc import Callable

from mpm.scene import Scene
from scenes.diamond import diamond
from scenes.slope import slope
from scenes.snowball_drop import snowball_drop
from scenes.snowball_fight_2 import snowball_fight_2
from scenes.snowball_fight_3 import snowball_fight_3
from scenes.wallthrow import wallthrow

SCENES: dict[str, Callable[[], Scene]] = {
    "diamond": diamond,
    "slope": slope,
    "snowball_drop": snowball_drop,
    "snowball_fight_2": snowball_fight_2,
    "snowball_fight_3": snowball_fight_3,
    "wallthrow": wallthrow,
}


def list_scenes() -> list[str]:
    """Return sorted names of all registered scenes."""
    return sorted(SCENES)


def get_scene(name: str) -> Scene:
    """Build and return the registered scene named ``name``."""
    if name not in SCENES:
        available = ", ".join(list_scenes()) or "(none)"
        msg = f"Unknown scene {name!r}; available scenes: {available}"
        raise KeyError(msg)
    return SCENES[name]()


__all__ = [
    "SCENES",
    "get_scene",
    "list_scenes",
]
