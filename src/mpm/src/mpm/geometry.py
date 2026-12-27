"""Shared mesh loading, particle sampling, and emitter initialization."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import trimesh
import warp as wp

from mpm.materials import SnowMaterial
from mpm.scene import MeshEmitter, Scene, SphereEmitter


def load_mesh(
    path: Path | str,
    up_axis: Literal["y", "z"] = "y",
    device: str = "cuda",
) -> wp.Mesh:
    """Load a triangle mesh into Warp, rotating Y-up assets to Z-up."""
    if up_axis not in ("y", "z"):
        msg = f"Unsupported up_axis {up_axis!r}; expected 'y' or 'z'"
        raise ValueError(msg)

    tm = trimesh.load_mesh(path)
    if up_axis == "y":
        rotation = trimesh.transformations.rotation_matrix(
            np.radians(90),
            [1, 0, 0],
        )
        tm.apply_transform(rotation)

    points = np.asarray(tm.vertices, dtype=np.float32)
    indices = np.asarray(tm.faces, dtype=np.int32)
    return wp.Mesh(
        points=wp.array(points, dtype=wp.vec3, device=device),
        indices=wp.array(indices.reshape(-1), dtype=wp.int32, device=device),
    )


def mesh_volume(mesh: wp.Mesh) -> float:
    """Compute the enclosed volume of a closed triangle mesh."""
    points = mesh.points.numpy()
    faces = mesh.indices.numpy().reshape(-1, 3)

    v0 = points[faces[:, 0]]
    v1 = points[faces[:, 1]]
    v2 = points[faces[:, 2]]
    return float(abs(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum()) / 6.0)


def sphere_particle_count(radius: float, particle_diam: float) -> int:
    """Return the target particle count for a sphere emitter."""
    volume = (4.0 / 3.0) * math.pi * (radius**3)
    particle_volume = particle_diam**3
    return int(volume / particle_volume)


def mesh_particle_count(mesh: wp.Mesh, particle_diam: float) -> int:
    """Return the target particle count for a closed mesh emitter."""
    volume = mesh_volume(mesh)
    particle_volume = particle_diam**3
    return max(1, int(round(volume / particle_volume)))


@dataclass
class SampledParticles:
    """Pre-allocated GPU particle buffers sampled from a scene's emitters."""

    positions: wp.array[wp.vec3]
    velocities: wp.array[wp.vec3]
    volumes: wp.array[float]
    masses: wp.array[float]
    material_ids: wp.array[wp.int32]
    mus: wp.array[float]
    lambdas: wp.array[float]
    critical_compressions: wp.array[float]
    critical_stretches: wp.array[float]
    hardening_coefs: wp.array[float]

    def __len__(self) -> int:
        """Return the total number of sampled particles."""
        return len(self.positions)


@wp.kernel
def k_sample_sphere(
    center: wp.vec3,
    radius: float,
    seed: wp.int32,
    positions: wp.array[wp.vec3],
):
    """Uniformly sample particle positions inside a 3D sphere."""
    p = wp.tid()
    state = wp.rand_init(seed, p)

    u = wp.randf(state)
    v = wp.randf(state)
    w = wp.randf(state)

    phi = 2.0 * 3.1415926535 * u
    cos_theta = 2.0 * v - 1.0
    sin_theta = wp.sqrt(1.0 - cos_theta * cos_theta)
    r = radius * wp.pow(w, 1.0 / 3.0)

    offset = wp.vec3(
        r * sin_theta * wp.cos(phi),
        r * sin_theta * wp.sin(phi),
        r * cos_theta,
    )

    positions[p] = center + offset


@wp.kernel
def k_sample_mesh(
    mesh: wp.uint64,
    bbox_min: wp.vec3,
    bbox_max: wp.vec3,
    max_dist: float,
    max_attempts: int,
    seed: wp.int32,
    positions: wp.array[wp.vec3],
):
    """Rejection-sample particle positions inside a closed triangle mesh."""
    idx = wp.tid()
    state = wp.rand_init(seed, idx)
    extent = bbox_max - bbox_min

    pos = bbox_min
    for _attempt in range(max_attempts):
        candidate = wp.vec3(
            bbox_min[0] + wp.randf(state) * extent[0],
            bbox_min[1] + wp.randf(state) * extent[1],
            bbox_min[2] + wp.randf(state) * extent[2],
        )

        pos = candidate

        query = wp.mesh_query_point_sign_winding_number(
            mesh,
            candidate,
            max_dist,
        )
        if query.result and query.sign < 0.0:
            break

    positions[idx] = pos


def sample_emitters(
    scene: Scene,
    device: str = "cuda",
) -> SampledParticles:
    """Sample all scene emitters into single pre-allocated GPU buffers."""
    default_diam = scene.domain.cell_size[0] * 0.5
    plans: list[tuple[SphereEmitter | MeshEmitter, float, int, wp.Mesh | None]]
    plans = []

    for emitter in scene.emitters:
        diam = (
            default_diam
            if emitter.particle_diam is None
            else emitter.particle_diam
        )
        if isinstance(emitter, SphereEmitter):
            count = sphere_particle_count(emitter.radius, diam)
            plans.append((emitter, diam, count, None))
        elif isinstance(emitter, MeshEmitter):
            mesh = load_mesh(
                emitter.resolved_path,
                up_axis=emitter.up_axis,
                device=device,
            )
            count = mesh_particle_count(mesh, diam)
            plans.append((emitter, diam, count, mesh))
        else:
            msg = f"Unsupported emitter type: {type(emitter)!r}"
            raise TypeError(msg)

    total = sum(count for _, _, count, _ in plans)

    positions = wp.empty(total, dtype=wp.vec3, device=device)
    velocities = wp.empty(total, dtype=wp.vec3, device=device)
    volumes = wp.empty(total, dtype=float, device=device)
    masses = wp.empty(total, dtype=float, device=device)
    material_ids = wp.zeros(total, dtype=wp.int32, device=device)
    mus = wp.zeros(total, dtype=float, device=device)
    lambdas = wp.zeros(total, dtype=float, device=device)
    critical_compressions = wp.zeros(total, dtype=float, device=device)
    critical_stretches = wp.zeros(total, dtype=float, device=device)
    hardening_coefs = wp.zeros(total, dtype=float, device=device)

    offset = 0
    for emitter, diam, count, mesh in plans:
        if count <= 0:
            continue
        end = offset + count
        mat = emitter.material

        particle_volume = diam**3
        particle_mass = mat.density * particle_volume

        volumes[offset:end].fill_(particle_volume)
        masses[offset:end].fill_(particle_mass)
        velocities[offset:end].fill_(wp.vec3(*emitter.velocity))
        material_ids[offset:end].fill_(int(mat.material_id))

        if isinstance(mat, SnowMaterial):
            mus[offset:end].fill_(mat.mu)
            lambdas[offset:end].fill_(mat.lmbd)
            critical_compressions[offset:end].fill_(mat.critical_compression)
            critical_stretches[offset:end].fill_(mat.critical_stretch)
            hardening_coefs[offset:end].fill_(mat.hardening_coef)

        if isinstance(emitter, SphereEmitter):
            wp.launch(
                kernel=k_sample_sphere,
                dim=count,
                inputs=[
                    wp.vec3(*emitter.center),
                    emitter.radius,
                    emitter.seed,
                    positions[offset:end],
                ],
                device=device,
            )
        else:
            assert mesh is not None
            points = mesh.points.numpy()
            bbox_min = points.min(axis=0)
            bbox_max = points.max(axis=0)
            max_dist = float(np.linalg.norm(bbox_max - bbox_min))
            wp.launch(
                kernel=k_sample_mesh,
                dim=count,
                inputs=[
                    mesh.id,
                    wp.vec3(bbox_min),
                    wp.vec3(bbox_max),
                    max_dist,
                    emitter.max_attempts,
                    emitter.seed,
                    positions[offset:end],
                ],
                device=device,
            )

        offset = end

    return SampledParticles(
        positions=positions,
        velocities=velocities,
        volumes=volumes,
        masses=masses,
        material_ids=material_ids,
        mus=mus,
        lambdas=lambdas,
        critical_compressions=critical_compressions,
        critical_stretches=critical_stretches,
        hardening_coefs=hardening_coefs,
    )
