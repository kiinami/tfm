"""Rerun SDK frame sink for live viewing and ``.rrd`` recording."""
from collections.abc import Sequence
from ipaddress import IPv4Address
from pathlib import Path

import numpy as np
import rerun as rr
import warp as wp

from mpm.protocol import RenderSnapshot
from mpm.scene import Scene


class RerunSink:
    """Log static geometry and density-modulated particles to Rerun."""

    def __init__(
        self,
        app_id: str = "mpm",
        spawn: bool = True,  # noqa: FBT001, FBT002
        save_path: str | Path | None = None,
        grpc_addr: IPv4Address | None = None,
        grpc_port: int = 9876,
        min_alpha: float = 0.1,
    ) -> None:
        """Configure Rerun viewer/file output and minimum particle opacity."""
        self.app_id = app_id
        self.spawn = spawn
        self.save_path = save_path
        self.grpc_addr = grpc_addr
        self.grpc_port = grpc_port
        self.min_alpha = min_alpha
        self._initialized = False

    def init(self, scene: Scene, obstacle_meshes: Sequence[wp.Mesh]) -> None:
        """Initialize Rerun and log the static domain box and obstacles."""
        if self.save_path is not None:
            save_file = Path(self.save_path)
            save_file.parent.mkdir(parents=True, exist_ok=True)
            rr.init(self.app_id, spawn=False)
            rr.save(str(save_file))
        else:
            rr.init(self.app_id, spawn=self.spawn)

        if self.grpc_addr is not None:
            rr.connect_grpc(
                f"rerun+http://{self.grpc_addr}:{self.grpc_port}/relay"
            )

        self._initialized = True

        min_pos = scene.domain.min_coord
        max_pos = scene.domain.max_coord
        center = [
            0.5 * (lo + hi) for lo, hi in zip(min_pos, max_pos, strict=True)
        ]
        half_sizes = [
            0.5 * (hi - lo) for lo, hi in zip(min_pos, max_pos, strict=True)
        ]

        rr.log(
            "mpm/static/box",
            rr.Boxes3D(
                half_sizes=half_sizes,
                centers=center,
                colors=[128, 128, 128],
            ),
            static=True,
        )

        for i, mesh in enumerate(obstacle_meshes):
            points = mesh.points.numpy()
            indices = mesh.indices.numpy().reshape(-1, 3)
            rr.log(
                f"mpm/static/obstacle_{i}",
                rr.Mesh3D(
                    vertex_positions=points,
                    triangle_indices=indices,
                    vertex_colors=[
                        [64, 83, 109, 255] for _ in range(points.shape[0])
                    ],
                ),
                static=True,
            )

    def emit(self, t: float, snapshot: RenderSnapshot) -> None:
        """Log particle positions with density-modulated white RGBA alpha."""
        rr.set_time("step", timestamp=t)

        ratio = np.clip(
            snapshot.densities / snapshot.reference_densities,
            0.0,
            1.0,
        )
        alpha = self.min_alpha + (1.0 - self.min_alpha) * ratio

        colors = np.full((len(alpha), 4), 255, dtype=np.uint8)
        colors[:, 3] = (alpha * 255.0).astype(np.uint8)

        rr.log(
            "mpm/particles",
            rr.Points3D(positions=snapshot.positions, colors=colors),
        )

    def close(self) -> None:
        """Flush and close the active Rerun recording stream."""
        if self._initialized:
            rr.disconnect()
            self._initialized = False
