"""Snow slope scene with mesh emitter and rolling snowball."""

from mpm.paths import asset_path
from mpm.scene import (
    DomainSpec,
    MeshEmitter,
    MeshObstacle,
    Scene,
    SphereEmitter,
)


def slope() -> Scene:
    """Build the slope scene with snow block mesh and sphere emitter."""
    return Scene(
        name="slope",
        domain=DomainSpec(
            min_coord=(-1.0, -0.6, 0.0),
            max_coord=(1.0, 0.6, 2.0),
            dimensions=(128, 128, 128),
        ),
        emitters=(
            MeshEmitter(path=asset_path("models/slope_snow.obj")),
            SphereEmitter(
                center=(-0.6, 0.0, 1.4),
                radius=0.15,
                velocity=(1.0, 0.0, 0.0),
            ),
        ),
        obstacles=(
            MeshObstacle(path=asset_path("models/floor_thick.obj")),
            MeshObstacle(path=asset_path("models/slope_support.obj")),
        ),
        duration=4.0,
        fps=60,
    )
