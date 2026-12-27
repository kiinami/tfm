"""Diamond obstacle collision scene."""

from mpm.paths import asset_path
from mpm.scene import DomainSpec, MeshObstacle, Scene, SphereEmitter


def diamond() -> Scene:
    """Build the diamond obstacle snow-drop scene."""
    return Scene(
        name="diamond",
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
        obstacles=(
            MeshObstacle(path=asset_path("models/floor_thick.obj")),
            MeshObstacle(path=asset_path("models/diamond.obj")),
        ),
        duration=4.0,
        fps=60,
    )
