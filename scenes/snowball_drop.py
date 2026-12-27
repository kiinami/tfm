"""Single snowball drop scene onto a flat floor."""

from mpm.paths import asset_path
from mpm.scene import DomainSpec, MeshObstacle, Scene, SphereEmitter


def snowball_drop() -> Scene:
    """Build the single snowball drop scene."""
    return Scene(
        name="snowball_drop",
        domain=DomainSpec(
            min_coord=(-1.0, -1.0, 0.0),
            max_coord=(1.0, 1.0, 3.0),
            dimensions=(128, 128, 128),
        ),
        emitters=(
            SphereEmitter(
                center=(0.0, 0.0, 2.7),
                radius=0.2,
                velocity=(0.0, 0.0, -3.0),
            ),
        ),
        obstacles=(MeshObstacle(path=asset_path("models/floor_thick.obj")),),
        duration=4.0,
        fps=60,
    )
