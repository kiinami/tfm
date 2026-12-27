"""No-op frame sink for headless simulation runs."""

from collections.abc import Sequence

import warp as wp

from mpm.protocol import RenderSnapshot
from mpm.scene import Scene


class NullSink:
    """Frame sink that discards all geometry and snapshots."""

    def init(self, scene: Scene, obstacle_meshes: Sequence[wp.Mesh]) -> None:
        """Ignore static scene initialization."""

    def emit(self, t: float, snapshot: RenderSnapshot) -> None:
        """Ignore emitted simulation frame snapshots."""

    def close(self) -> None:
        """No resources to release."""
