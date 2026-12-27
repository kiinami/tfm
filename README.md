# TFM

Monorepo containing the code for my Master's Thesis in Computer Graphics at URJC.

The objective of the thesis is to implement a custom user-controllable node-based material point method (MPM) simulator in Python using NVIDIA Warp, targeting eventual integration with Houdini.

## Workspace structure

- **[WIP] [src/mlsmpm](src/mlsmpm/)**: 3D Moving Least Squares Material Point Method (MLS-MPM) snow simulator implemented in NVIDIA Warp following [^1] and [^3], with fused P2G/G2P kernels, dynamic sphere and mesh particle sampling, CUDA graph capture, and runtime-switchable explicit or semi-implicit (matrix-free Conjugate Residuals) time integration.
- **[src/mpm13](src/mpm13/README.md)**: 3D MPM snow simulator implemented in NVIDIA Warp following [^1], with runtime-switchable explicit/semi-implicit time integration and selectable APIC or PIC/FLIP transfer schemes.
- **[src/mpm2d](src/mpm2d/README.md)**: 2D MPM snow simulator (PIC/FLIP, explicit/semi-implicit) mirroring `mpm13`, with closed 2D polygon obstacles.
- **[src/core](src/core/)**: Shared utilities across workspace packages (e.g., `core.progress.MPMProgress`).
- **[assets/](assets/)**: Shared `.obj` test meshes (`diamond`, `floor`, `wall`, `slope`, etc.) and simulation recordings.
- **[docs/](docs/README.md)**: Thesis documentation, Typst notes covering [^1] and [^2], and BibTeX references.

## Running simulations

This repository is managed as a [`uv`](https://docs.astral.sh/uv/) workspace targeting **Python >= 3.14** and a **CUDA-capable NVIDIA GPU**, using [NVIDIA Warp](https://github.com/NVIDIA/warp) for simulation and [Rerun](https://rerun.io/) for visualization.

Run scene scripts from the **repository root** so relative mesh paths under `assets/models/` resolve properly. Each scene script accepts an optional integration mode (`explicit` by default, or `implicit`):

```bash
# 3D MLS-MPM
uv run --package mlsmpm python src/mlsmpm/tests/mlsmpm/slope.py explicit
uv run --package mlsmpm python src/mlsmpm/tests/mlsmpm/diamond.py implicit

# 3D MPM (Stomakhin et al. 2013)
uv run --package mpm13 python src/mpm13/tests/mpm13/snowball_fight.py explicit

# 2D MPM
uv run --package mpm2d python src/mpm2d/tests/mpm2d/snowball_fight.py implicit
```

Available scene scripts live under `src/<package>/tests/<package>/`:
- `mlsmpm`: `diamond`, `slope`, `snowball_drop`, `snowball_fight_2`, `snowball_fight_3`, `wallthrow`
- `mpm13`: `diamond`, `snowball_drop`, `snowball_fight`, `wallthrow`
- `mpm2d`: `diamond`, `snowball_fight`, `wallthrow`

---

[^1]: A. Stomakhin, C. Schroeder, L. Chai, J. Teran, and A. Selle, “A material point method for snow simulation,” ACM Transactions on Graphics, vol. 32, no. 4, pp. 1–10, Jul. 2013, doi: 10.1145/2461912.2461948.

[^2]: C. Jiang, C. Schroeder, J. Teran, A. Stomakhin, and A. Selle, “The material point method for simulating continuum materials,” in ACM SIGGRAPH 2016 Courses, Anaheim, California: Association for Computing Machinery, 2016. doi: 10.1145/2897826.2927348.

[^3]: Y. Hu, Y. Fang, Z. Ge, Z. Qu, Y. Zhu, A. Pradhana, and C. Jiang, “A moving least squares material point method with displacement discontinuity and two-way rigid body coupling,” ACM Transactions on Graphics, vol. 37, no. 4, pp. 1–14, Jul. 2018, doi: 10.1145/3197517.3201293.
