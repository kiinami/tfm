"""Base material identifiers and configuration dataclasses."""

from dataclasses import dataclass
from enum import IntEnum
from typing import ClassVar


class MaterialId(IntEnum):
    """Integer identifier stored per particle to dispatch material models."""

    SNOW = 0


@dataclass(frozen=True)
class MaterialConfig:
    """Base configuration shared by all MPM material models."""

    material_id: ClassVar[MaterialId]
    density: float
