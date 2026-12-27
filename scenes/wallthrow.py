"""Snowball thrown against a vertical wall obstacle."""

from mpm.paths import asset_path
from mpm.scene import DomainSpec, MeshObstacle, Scene, SphereEmitter


def wallthrow() -> Scene:
    """Build the snowball wall-throw collision scene."""
    return Scene(
        name="wallthrow",
        domain=DomainSpec(
            min_coord=(-2.0, -2.0, -0.05),
            max_coord=(2.0, 2.0, 4.0),
            dimensions=(200, 200, 305),
        ),
        emitters=(
            SphereEmitter(
                center=(0.0, 0.0, 2.5),
                radius=0.2,
                velocity=(0.0, -3.0, 0.0),
            ),
        ),
        obstacles=(
            MeshObstacle(path=asset_path("models/floor_thick.obj")),
            MeshObstacle(path=asset_path("models/wall_thick.obj")),
        ),
        duration=4.0,
        fps=60,
    )
