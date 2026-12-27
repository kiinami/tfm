import sys

import warp as wp

import mpm2d.renderer as rd
from mpm2d.progress import MPMProgress
from mpm2d.grid import Grid
from mpm2d.particles import Particles, circle_particle_count
from mpm2d.solver import Method, Solver
from mpm2d.utils import box_polygon


def main(method: Method = Method.EXPLICIT):
    max_coord = (2.0, 2.0)
    min_coord = (0.0, 0.0)
    dimensions = (128, 128)

    grid = Grid()
    grid.init(
        min_coord=wp.vec2(*min_coord),
        max_coord=wp.vec2(*max_coord),
        dimensions=wp.vec2ui(
            wp.uint32(dimensions[0]),
            wp.uint32(dimensions[1]),
        ),
    )

    particles = Particles()

    cell_size = tuple(
        (hi - lo) / n
        for hi, lo, n in zip(max_coord, min_coord, dimensions, strict=True)
    )
    particle_diam = cell_size[0] * 0.5
    emitters = [
        {
            "center": wp.vec2(1.7, 1.7),
            "radius": 0.15,
            "velocity": wp.vec2(-2.0, -2.0),
        },
        {
            "center": wp.vec2(1.7, 0.3),
            "radius": 0.2,
            "velocity": wp.vec2(-3.0, 3.0),
        },
        {
            "center": wp.vec2(0.37, 1.75),
            "radius": 0.2,
            "velocity": wp.vec2(3.0, -2.0),
        },
    ]

    total_particles = sum(
        circle_particle_count(e["radius"], particle_diam) for e in emitters
    )
    particles.init(total_particles)

    offset = 0
    for emitter in emitters:
        offset += particles.fill_circle(
            offset=offset,
            center=emitter["center"],
            radius=emitter["radius"],
            particle_diam=particle_diam,
            velocity=emitter["velocity"],
        )

    particles.fill_deformations()

    obstacles = [
        box_polygon((-2.0, -0.1), (2.0, 0.1)),
    ]

    solver = Solver(grid, particles, obstacles, method=method)

    rd.init(grid, obstacles)

    with MPMProgress(duration=4.0, fps=60) as progress:
        while solver.t < progress.duration:
            solver.update()
            progress.set_t(solver.t)
            if progress.should_render:
                rd.render(solver.t, solver.particles)


if __name__ == "__main__":
    main(Method(sys.argv[1]) if len(sys.argv) > 1 else Method.EXPLICIT)
