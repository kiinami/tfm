# mpm

Unified 3D Material Point Method (MPM) simulator package built with Python (>= 3.14) and NVIDIA Warp.

## Package Layout

- `src/mpm/scene.py` — Backend-agnostic scene dataclasses (`Scene`, `DomainSpec`, `SphereEmitter`, `MeshEmitter`, `MeshObstacle`).
- `src/mpm/config.py` — `Method` (`explicit` / `implicit`), `PhysicsConfig`, `SolverConfig`, `SimParams`, and `apply_overrides()`.
- `src/mpm/protocol.py` — `Solver` protocol and `RenderSnapshot` container.
- `src/mpm/math.py` — Cubic B-spline weights, `safe_svd3`, polar decomposition, rotation and cofactor differentials.
- `src/mpm/collisions.py` — Grid and particle separating Coulomb friction and domain boundary collision helpers.
- `src/mpm/geometry.py` — Triangle mesh loading (`trimesh` + Y-up to Z-up conversion) and uniform sphere/mesh particle sampling.
- `src/mpm/materials/` — Constitutive material dataclasses and Warp functions (`base.py`, `snow.py`).
- `src/mpm/components/` — Reusable Warp simulation building blocks (`DenseGrid`, `ActiveGrid`, `CflTimestep`, `MatrixFreeCR`).
- `src/mpm/solvers/` — Solver plugin registry (`registry.py`) and built-in backends:
  - `mlsmpm`: Moving Least Squares MPM (`MLSMPMSolver`) with fused P2G/G2P and runtime-switchable explicit/implicit integration.
  - `mpm13`: Stomakhin et al. (2013) MPM (`MPM13Solver`) with selectable `transfer` (`apic` or `pic_flip`) and explicit/implicit integration.
- `src/mpm/rendering/` — Frame sinks (`FrameSink`, `RerunSink`, `NullSink`).
- `src/mpm/runner.py` — Single-run execution loop (`RunSpec`, `RunResult`, `run_simulation()`).
- `src/mpm/cli.py` — CLI entry point (`mpm list`, `mpm run`).
- `src/mpm/progress.py`, `src/mpm/paths.py` — Rich progress display and workspace asset/scene path resolution.

## CLI Usage

Run from the workspace root (or with `MPM_ASSETS_DIR` / `MPM_SCENES_DIR` pointing at `assets/` and `scenes/`):

```bash
# List scenes and registered solvers
uv run mpm list

# Run a scene with a specific solver
uv run mpm run slope --solver mlsmpm
uv run mpm run wallthrow --solver mpm13 --set transfer=pic_flip

# Override parameters (--set may be passed multiple times)
uv run mpm run diamond --solver mlsmpm --set method=implicit --set duration=2.0 --set material.young_modulus=2.0e5

# Save recording without spawning a viewer, or run completely headless
uv run mpm run snowball_fight_3 --solver mlsmpm --save out.rrd
uv run mpm run snowball_fight_3 --solver mlsmpm --set duration=0.01 --headless
```

Supported `--set KEY=VALUE` override targets:
- Scene scalars: `duration`, `fps`
- Solver config fields: `<field>` or `solver.<field>` (e.g., `method=implicit`, `cfl=0.3`, `transfer=apic`)
- Physics config fields: `<field>` or `physics.<field>` (e.g., `coulomb_friction=0.5`, `gravity=0,0,-9.81`)
- Material fields: `material.<field>` (applies across all emitters with that field) or `emitters.<idx>.material.<field>`

## Adding a New Solver Plugin

1. Create a subpackage under `src/mpm/src/mpm/solvers/<name>/` (for example, `config.py`, `particles.py`, `kernels.py`, `solver.py`, `__init__.py`).
2. Subclass `SolverConfig` if your solver needs backend-specific options (optional; otherwise reuse `SolverConfig`).
3. Implement the `Solver` protocol (`mpm.protocol.Solver`):
   - Class attributes `name: ClassVar[str]` and `config_type: ClassVar[type[SolverConfig]]`
   - Instance attributes `t: float` and `obstacles: Sequence[wp.Mesh]`
   - `@classmethod def from_scene(cls, scene: Scene, config: Any) -> Self`
   - `step(self) -> float`, `snapshot(self) -> RenderSnapshot`, `stats(self) -> dict[str, float | int | str]`
4. Decorate your solver class with `@register_solver` from `mpm.solvers.registry`.
5. Import your solver module inside `src/mpm/src/mpm/solvers/__init__.py` so it registers automatically when `mpm.solvers` is imported. It will then appear in `uv run mpm list` and work with `uv run mpm run <scene> --solver <name>`.

## Adding a New Material

1. Add a member to `MaterialId` in `src/mpm/src/mpm/materials/base.py`.
2. Create `src/mpm/src/mpm/materials/<material>.py` defining a frozen dataclass subclassing `MaterialConfig` with `material_id: ClassVar[MaterialId] = MaterialId.<NAME>` and `density: float`.
3. Implement the constitutive `@wp.func` kernels (stress, stress differential for implicit CR if supported, and plasticity projection) in that module and re-export them from `src/mpm/src/mpm/materials/__init__.py`.
4. Wire material dispatch (using `material_id` / material parameters) into the solver kernels and `from_scene()` builders that should support the new material.
