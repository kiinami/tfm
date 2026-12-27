"""MPM-2013 3D snow solver plugin with APIC/PIC-FLIP and CUDA graphs."""

from typing import ClassVar

import warp as wp

from mpm.components import ActiveGrid, CflTimestep, DenseGrid, MatrixFreeCR
from mpm.config import Method, SimParams, make_sim_params
from mpm.geometry import load_mesh, sample_emitters
from mpm.materials.snow import SnowMaterial
from mpm.protocol import RenderSnapshot
from mpm.scene import Scene
from mpm.solvers.mpm13.config import MPM13Config, Transfer
from mpm.solvers.mpm13.kernels import (
    Weights,
    k_mpm13_advect,
    k_mpm13_calculate_density,
    k_mpm13_calculate_forces,
    k_mpm13_compute_weights,
    k_mpm13_g2p_apic,
    k_mpm13_g2p_picflip,
    k_mpm13_grid_collisions,
    k_mpm13_hessian_action,
    k_mpm13_p2g,
    k_mpm13_particle_collisions,
    k_mpm13_set_initial_volumes,
    k_mpm13_update_deformations,
    k_mpm13_update_grid,
)
from mpm.solvers.mpm13.particles import MPM13Particles
from mpm.solvers.registry import register_solver


@register_solver
class MPM13Solver:
    """Stomakhin et al. (2013) 3D snow MPM solver backend."""

    name: ClassVar[str] = "mpm13"
    config_type: ClassVar[type[MPM13Config]] = MPM13Config

    grid: DenseGrid
    particles: MPM13Particles
    obstacles: list[wp.Mesh]
    t: float

    _steps: int
    _device: str
    _params: SimParams
    _weights: Weights
    _forces: wp.array3d[wp.vec3]
    _active_grid: ActiveGrid
    _timestep: CflTimestep
    _constrained: wp.array[int]
    _first: wp.array[int]
    _implicit: wp.array[int]
    _apic: wp.array[int]
    _implicit_solver: MatrixFreeCR
    _obstacle_ids: wp.array[wp.uint64]
    _graph: wp.Graph

    def __init__(
        self,
        grid: DenseGrid,
        particles: MPM13Particles,
        obstacles: list[wp.Mesh],
        params: SimParams,
        config: MPM13Config,
    ) -> None:
        """Initialize buffers and capture the CUDA graph."""
        device = config.device
        self.grid = grid
        self.particles = particles
        self.obstacles = obstacles
        self.t = 0.0

        self._steps = 0
        self._device = device
        self._params = params
        self._weights = Weights.create(len(particles), device=device)
        self._forces = wp.zeros(
            shape=self.grid.dimensions,
            dtype=wp.vec3,
            device=device,
        )
        self._active_grid = ActiveGrid(grid, device=device)
        self._timestep = CflTimestep(grid.min_size(), params, device=device)
        self._constrained = wp.zeros(
            shape=[grid.flat_dimensions],
            dtype=wp.int32,
            device=device,
        )

        self._first = wp.zeros(1, dtype=int, device=device)
        self._first.fill_(1)
        self._implicit = wp.zeros(1, dtype=int, device=device)
        self.method = config.method
        self._apic = wp.zeros(1, dtype=int, device=device)
        self.transfer = config.transfer

        if self.obstacles:
            self._obstacle_ids = wp.array(
                [obs.id for obs in self.obstacles],
                dtype=wp.uint64,
                device=device,
            )
        else:
            self._obstacle_ids = wp.empty(0, dtype=wp.uint64, device=device)

        self._implicit_solver = MatrixFreeCR(
            grid=self.grid,
            active_grid=self._active_grid,
            constrained=self._constrained,
            beta_dt2=self._timestep.beta_dt2,
            tol=config.cr_tol,
            maxiter=config.cr_maxiter,
            device=device,
            hessian_action=self._hessian_action,
        )

        self._graph = self._capture_graph()

    @classmethod
    def from_scene(
        cls,
        scene: Scene,
        config: MPM13Config | None = None,
    ) -> "MPM13Solver":
        """Build an ``MPM13Solver`` initialized from ``scene``."""
        for idx, emitter in enumerate(scene.emitters):
            if not isinstance(emitter.material, SnowMaterial):
                msg = (
                    f"MPM13Solver supports only SnowMaterial; emitter {idx} "
                    f"uses {type(emitter.material).__name__}"
                )
                raise TypeError(msg)

        cfg = MPM13Config() if config is None else config
        device = cfg.device
        params = make_sim_params(
            scene.physics,
            cfg,
            picflip_alpha=cfg.picflip_alpha,
        )
        sampled = sample_emitters(scene, device=device)
        particles = MPM13Particles.from_sampled(sampled, device=device)
        grid = DenseGrid.from_domain(scene.domain, device=device)
        obstacles = [
            load_mesh(obs.resolved_path, up_axis=obs.up_axis, device=device)
            for obs in scene.obstacles
        ]
        return cls(
            grid=grid,
            particles=particles,
            obstacles=obstacles,
            params=params,
            config=cfg,
        )

    @property
    def method(self) -> Method:
        """Return the active time-integration method."""
        return (
            Method.IMPLICIT if self._implicit.numpy()[0] else Method.EXPLICIT
        )

    @method.setter
    def method(self, method: Method) -> None:
        """Switch time-integration method without recapturing the graph."""
        self._implicit.fill_(int(Method(method) == Method.IMPLICIT))

    @property
    def transfer(self) -> Transfer:
        """Return the active particle-grid velocity transfer scheme."""
        return Transfer.APIC if self._apic.numpy()[0] else Transfer.PIC_FLIP

    @transfer.setter
    def transfer(self, transfer: Transfer) -> None:
        """Switch velocity transfer scheme without recapturing the graph."""
        self._apic.fill_(int(Transfer(transfer) == Transfer.APIC))

    def _hessian_action(
        self,
        v_candidate: wp.array[wp.vec3],
        hx: wp.array[wp.vec3],
    ) -> None:
        wp.launch(
            kernel=k_mpm13_hessian_action,
            dim=len(self.particles),
            inputs=[
                self.grid,
                self._weights,
                self.particles,
                self._active_grid.flags,
                self._active_grid.offsets,
                self._constrained,
                v_candidate,
                hx,
            ],
            device=self._device,
        )

    def _g2p_apic(self) -> None:
        wp.launch(
            kernel=k_mpm13_g2p_apic,
            dim=len(self.particles),
            inputs=[self.particles, self.grid, self._weights],
            device=self._device,
        )

    def _g2p_picflip(self) -> None:
        wp.launch(
            kernel=k_mpm13_g2p_picflip,
            dim=len(self.particles),
            inputs=[self.particles, self.grid, self._weights, self._params],
            device=self._device,
        )

    def _capture_graph(self) -> wp.Graph:
        with wp.ScopedDevice(self._device):
            with wp.ScopedCapture(
                capture_mode=wp.CaptureMode.RELAXED,
            ) as first_capture:
                wp.launch(
                    kernel=k_mpm13_set_initial_volumes,
                    dim=len(self.particles),
                    inputs=[self.particles],
                    device=self._device,
                )
                self._first.fill_(0)

            with wp.ScopedCapture(
                capture_mode=wp.CaptureMode.RELAXED,
            ) as capture:
                self._timestep.record_update(self.particles.velocities)

                wp.launch(
                    kernel=k_mpm13_compute_weights,
                    dim=len(self.particles),
                    inputs=[self.particles, self.grid, self._weights],
                    device=self._device,
                )
                wp.launch(
                    kernel=k_mpm13_p2g,
                    dim=len(self.particles),
                    inputs=[self.particles, self.grid, self._weights],
                    device=self._device,
                )
                wp.launch(
                    kernel=k_mpm13_calculate_density,
                    dim=len(self.particles),
                    inputs=[self.grid, self._weights, self.particles],
                    device=self._device,
                )

                self._active_grid.record_compact(self.grid)

                wp.capture_if(self._first, first_capture.graph)

                wp.launch(
                    kernel=k_mpm13_calculate_forces,
                    dim=len(self.particles),
                    inputs=[
                        self.grid,
                        self._forces,
                        self._weights,
                        self.particles,
                    ],
                    device=self._device,
                )
                wp.launch(
                    kernel=k_mpm13_update_grid,
                    dim=self.grid.flat_dimensions,
                    inputs=[
                        self.grid,
                        self._forces,
                        self._active_grid.nodes,
                        self._active_grid.count,
                        self._timestep.dt,
                        self._params,
                    ],
                    device=self._device,
                )
                wp.launch(
                    kernel=k_mpm13_grid_collisions,
                    dim=self.grid.flat_dimensions,
                    inputs=[
                        self.grid,
                        self._active_grid.nodes,
                        self._active_grid.count,
                        self._obstacle_ids,
                        self._timestep.dt,
                        self._constrained,
                        self._params,
                    ],
                    device=self._device,
                )

                wp.capture_if(
                    self._implicit,
                    self._implicit_solver.record_solve,
                )

                wp.launch(
                    kernel=k_mpm13_update_deformations,
                    dim=len(self.particles),
                    inputs=[
                        self.particles,
                        self.grid,
                        self._weights,
                        self._timestep.dt,
                    ],
                    device=self._device,
                )

                wp.capture_if(
                    self._apic,
                    on_true=self._g2p_apic,
                    on_false=self._g2p_picflip,
                )

                wp.launch(
                    kernel=k_mpm13_particle_collisions,
                    dim=len(self.particles),
                    inputs=[
                        self.particles,
                        self._obstacle_ids,
                        self._timestep.dt,
                        self._params,
                    ],
                    device=self._device,
                )
                wp.launch(
                    kernel=k_mpm13_advect,
                    dim=len(self.particles),
                    inputs=[self.particles, self._timestep.dt],
                    device=self._device,
                )

                self.grid.clear()
                self._forces.zero_()
                self._timestep.record_clear()

        return capture.graph

    def step(self) -> float:
        """Advance the simulation by one step and return its timestep ``dt``."""
        with wp.ScopedDevice(self._device):
            wp.capture_launch(self._graph)
        dt = self._timestep.read_dt()
        self.t += dt
        self._steps += 1
        return dt

    def snapshot(self) -> RenderSnapshot:
        """Return a host-side ``RenderSnapshot`` of the current state."""
        masses = self.particles.masses.numpy()
        volumes = self.particles.volumes.numpy()
        return RenderSnapshot(
            positions=self.particles.positions.numpy(),
            densities=self.particles.densities.numpy(),
            reference_densities=masses / volumes,
        )

    def stats(self) -> dict[str, float | int | str]:
        """Return step count, particle count, and elapsed simulation time."""
        return {
            "steps": float(self._steps),
            "particles": float(len(self.particles)),
            "t": self.t,
        }
