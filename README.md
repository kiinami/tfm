# TFM

Monorepo containing the code for my Master's Thesis in Computer Graphics at URJC.

The objective of the thesis is to implement a custom user-controllable node-based material point method (MPM) simulator in Python using NVIDIA Warp, targeting eventual integration with Houdini.

## Workspace structure

- **[src/mpm](src/mpm/README.md)**: Unified 3D MPM simulator package (`mpm`) built with NVIDIA Warp, featuring shared math/constitutive/grid/collision/implicit components, a solver plugin registry (`mlsmpm` following [^1] and [^3], `mpm13` following [^1] with APIC or PIC/FLIP), Rerun visualization, and the `mpm` CLI.
- **[scenes/](scenes/)**: Shared backend-agnostic 3D scene definitions (`diamond`, `slope`, `snowball_drop`, `snowball_fight_2`, `snowball_fight_3`, `wallthrow`).
- **[src/mpm2d](src/mpm2d/README.md)**: 2D MPM snow simulator (PIC/FLIP, explicit/semi-implicit) mirroring the 2013 formulation in two dimensions, with closed 2D polygon obstacles.
- **[assets/](assets/)**: Shared `.obj` test meshes (`diamond`, `floor`, `wall`, `slope`, etc.) and simulation recordings.
- **[docs/](docs/README.md)**: Thesis documentation, Typst notes covering [^1] and [^2], and BibTeX references.

## Running simulations

This repository is managed as a [`uv`](https://docs.astral.sh/uv/) workspace targeting **Python >= 3.14** and a **CUDA-capable NVIDIA GPU**, using [NVIDIA Warp](https://github.com/NVIDIA/warp) for simulation and [Rerun](https://rerun.io/) for visualization.

### 3D MPM (`mpm` CLI)

Run simulations from the repository root with `uv run mpm`:

```bash
# List available scenes and registered solver plugins (with default config fields)
uv run mpm list

# Run a scene with the MLS-MPM solver (default) or MPM-2013 solver
uv run mpm run slope --solver mlsmpm
uv run mpm run wallthrow --solver mpm13

# Override scene, physics, material, or solver parameters via --set KEY=VALUE
uv run mpm run diamond --solver mlsmpm --set method=implicit --set duration=2.0
uv run mpm run wallthrow --solver mpm13 --set transfer=pic_flip --set method=implicit

# Save a Rerun recording (.rrd) or run headless without spawning a viewer
uv run mpm run snowball_fight_3 --solver mlsmpm --save snowball_fight_3.rrd
uv run mpm run slope --solver mlsmpm --set duration=0.5 --headless
```

Available scenes under `scenes/`: `diamond`, `slope`, `snowball_drop`, `snowball_fight_2`, `snowball_fight_3`, `wallthrow`.

See [src/mpm/README.md](src/mpm/README.md) for package architecture, solver/material extension guides, and override key details.

### 2D MPM (`mpm2d`)

Run 2D scene scripts (`diamond`, `snowball_fight`, `wallthrow`) under `src/mpm2d/tests/mpm2d/`:

```bash
uv run --package mpm2d python src/mpm2d/tests/mpm2d/snowball_fight.py implicit
```

---

[^1]: A. Stomakhin, C. Schroeder, L. Chai, J. Teran, and A. Selle, “A material point method for snow simulation,” ACM Transactions on Graphics, vol. 32, no. 4, pp. 1–10, Jul. 2013, doi: 10.1145/2461912.2461948.

[^2]: C. Jiang, C. Schroeder, J. Teran, A. Stomakhin, and A. Selle, “The material point method for simulating continuum materials,” in ACM SIGGRAPH 2016 Courses, Anaheim, California: Association for Computing Machinery, 2016. doi: 10.1145/2897826.2927348.

[^3]: Y. Hu, Y. Fang, Z. Ge, Z. Qu, Y. Zhu, A. Pradhana, and C. Jiang, “A moving least squares material point method with displacement discontinuity and two-way rigid body coupling,” ACM Transactions on Graphics, vol. 37, no. 4, pp. 1–14, Jul. 2018, doi: 10.1145/3197517.3201293.
