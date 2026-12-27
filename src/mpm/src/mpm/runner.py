"""Single-run simulation execution helper."""

import time
from dataclasses import dataclass

from mpm.config import SolverConfig
from mpm.progress import MPMProgress
from mpm.rendering.base import FrameSink
from mpm.scene import Scene
from mpm.solvers import get_solver


@dataclass(frozen=True)
class RunSpec:
    """Specification for executing a single scene with a chosen solver."""

    scene: Scene
    solver_name: str = "mlsmpm"
    solver_config: SolverConfig | None = None


@dataclass(frozen=True)
class RunResult:
    """Summary metrics returned after completing a simulation run."""

    solver_name: str
    scene_name: str
    sim_time: float
    wall_time: float
    total_steps: int
    particle_count: int


def run_simulation(
    spec: RunSpec,
    sink: FrameSink,
    show_progress: bool = True,  # noqa: FBT001, FBT002
) -> RunResult:
    """Run ``spec`` to completion, forwarding rendered frames to ``sink``."""
    solver_cls = get_solver(spec.solver_name)
    solver = solver_cls.from_scene(spec.scene, spec.solver_config)
    steps = 0
    try:
        sink.init(spec.scene, solver.obstacles)
        start = time.perf_counter()
        if show_progress:
            with MPMProgress(
                duration=spec.scene.duration,
                fps=spec.scene.fps,
                description=f"{spec.solver_name}:{spec.scene.name}",
            ) as progress:
                while solver.t < spec.scene.duration:
                    solver.step()
                    steps += 1
                    progress.set_t(solver.t)
                    if progress.should_render:
                        sink.emit(solver.t, solver.snapshot())
        else:
            frame_duration = 1.0 / spec.scene.fps
            next_frame_time = 0.0
            while solver.t < spec.scene.duration:
                solver.step()
                steps += 1
                if solver.t >= next_frame_time:
                    sink.emit(solver.t, solver.snapshot())
                    next_frame_time += frame_duration
        wall_time = time.perf_counter() - start
    finally:
        sink.close()

    stats = solver.stats()
    particle_count = int(stats.get("particles", 0))
    return RunResult(
        solver_name=spec.solver_name,
        scene_name=spec.scene.name,
        sim_time=float(solver.t),
        wall_time=wall_time,
        total_steps=steps,
        particle_count=particle_count,
    )
