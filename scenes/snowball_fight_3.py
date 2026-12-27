"""Three-snowball angled collision scene."""

from mpm.paths import asset_path
from mpm.scene import DomainSpec, MeshObstacle, Scene, SphereEmitter


def snowball_fight_3() -> Scene:
    """Build the three-snowball collision scene."""
    return Scene(
        name="snowball_fight_3",
        domain=DomainSpec(
            min_coord=(-1.0, 0.0, 0.0),
            max_coord=(1.0, 2.0, 2.0),
            dimensions=(128, 128, 128),
        ),
        emitters=(
            SphereEmitter(
                center=(0.0, 1.7, 1.7),
                radius=0.15,
                velocity=(0.0, -2.0, -2.0),
            ),
            SphereEmitter(
                center=(0.0, 1.7, 0.3),
                radius=0.2,
                velocity=(0.0, -3.0, 3.0),
            ),
            SphereEmitter(
                center=(0.0, 0.37, 1.75),
                radius=0.2,
                velocity=(0.0, 3.0, -2.0),
            ),
        ),
        obstacles=(MeshObstacle(path=asset_path("models/floor_thick.obj")),),
        duration=4.0,
        fps=60,
    )
