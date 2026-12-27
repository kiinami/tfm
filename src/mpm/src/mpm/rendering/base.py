"""Protocol definition for visualization and recording frame sinks."""

from collections.abc import Sequence
from typing import Protocol

import warp as wp

from mpm.protocol import RenderSnapshot
from mpm.scene import Scene


class FrameSink(Protocol):
    """Consumer receiving static scene geometry and per-frame snapshots."""

    def init(self, scene: Scene, obstacle_meshes: Sequence[wp.Mesh]) -> None:
        """Initialize the sink with static domain and obstacle geometry."""
        ...

    def emit(self, t: float, snapshot: RenderSnapshot) -> None:
        """Emit a particle snapshot recorded at simulation time ``t``."""
        ...

    def close(self) -> None:
        """Flush and release any resources held by the sink."""
        ...
