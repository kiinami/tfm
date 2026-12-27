"""Configuration types for the MPM-2013 solver plugin."""

from dataclasses import dataclass
from enum import StrEnum

from mpm.config import SolverConfig


class Transfer(StrEnum):
    """Particle-grid velocity transfer scheme for ``MPM13Solver``."""

    PIC_FLIP = "pic_flip"
    APIC = "apic"


@dataclass(frozen=True)
class MPM13Config(SolverConfig):
    """Solver configuration extending ``SolverConfig`` for MPM-2013."""

    transfer: Transfer = Transfer.APIC
    picflip_alpha: float = 0.95
