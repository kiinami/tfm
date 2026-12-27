# ruff: noqa: N806
"""MLS-MPM Warp kernels using shared snow, collision, and grid helpers."""

import warp as wp

from mpm.collisions import resolve_domain_walls, resolve_mesh_collision
from mpm.components.dense_grid import (
    DenseGrid,
    grid_index_to_coord,
    grid_index_to_flat,
)
from mpm.config import SimParams
from mpm.materials.snow import (
    snow_pk1_differential,
    snow_pk1_stress,
    snow_plasticity_project,
)
from mpm.math import bspline_w
from mpm.solvers.mlsmpm.particles import MLSMPMParticles


@wp.func
def compute_weights(
    position: wp.vec3,
    min_coord: wp.vec3,
    cell_size: wp.vec3,
) -> tuple[wp.vec3i, wp.vec4, wp.vec4, wp.vec4]:
    """Compute base grid index and 1D cubic B-spline weights per axis."""
    inv_dx = 1.0 / cell_size[0]
    inv_dy = 1.0 / cell_size[1]
    inv_dz = 1.0 / cell_size[2]

    rel_x = (position[0] - min_coord[0]) * inv_dx
    rel_y = (position[1] - min_coord[1]) * inv_dy
    rel_z = (position[2] - min_coord[2]) * inv_dz

    base_i = wp.int32(wp.floor(rel_x)) - 1
    base_j = wp.int32(wp.floor(rel_y)) - 1
    base_k = wp.int32(wp.floor(rel_z)) - 1
    base = wp.vec3i(base_i, base_j, base_k)

    fx = rel_x - float(base_i)
    fy = rel_y - float(base_j)
    fz = rel_z - float(base_k)

    wx = wp.vec4(0.0)
    wy = wp.vec4(0.0)
    wz = wp.vec4(0.0)

    for d in range(4):
        wx[d] = bspline_w(fx - float(d))
        wy[d] = bspline_w(fy - float(d))
        wz[d] = bspline_w(fz - float(d))

    return base, wx, wy, wz


@wp.kernel
def k_mlsmpm_p2g_mass_only(particles: MLSMPMParticles, grid: DenseGrid):
    """Scatter particle mass onto the grid for initial volume estimation."""
    p = wp.tid()
    mass = particles.masses[p]
    base, wx, wy, wz = compute_weights(
        particles.positions[p],
        grid.min_coord,
        grid.cell_size,
    )
    for dk in range(4):
        for dj in range(4):
            for di in range(4):
                i = base[0] + di
                j = base[1] + dj
                k = base[2] + dk
                if (
                    0 <= i < grid.masses.shape[0]
                    and 0 <= j < grid.masses.shape[1]
                    and 0 <= k < grid.masses.shape[2]
                ):
                    weight = wx[di] * wy[dj] * wz[dk]
                    wp.atomic_add(grid.masses, i, j, k, weight * mass)


@wp.kernel
def k_mlsmpm_calculate_density(grid: DenseGrid, particles: MLSMPMParticles):
    """Gather particle density from nodal masses."""
    p = wp.tid()

    base, wx, wy, wz = compute_weights(
        particles.positions[p],
        grid.min_coord,
        grid.cell_size,
    )

    cell_vol = grid.cell_size[0] * grid.cell_size[1] * grid.cell_size[2]
    density = float(0.0)
    for dk in range(4):
        for dj in range(4):
            for di in range(4):
                i = base[0] + di
                j = base[1] + dj
                k = base[2] + dk

                if (
                    i < 0
                    or i >= grid.masses.shape[0]
                    or j < 0
                    or j >= grid.masses.shape[1]
                    or k < 0
                    or k >= grid.masses.shape[2]
                ):
                    continue

                weight = wx[di] * wy[dj] * wz[dk]
                density += weight * grid.masses[i, j, k] / cell_vol

    particles.densities[p] = density


@wp.kernel
def k_mlsmpm_set_initial_volumes(particles: MLSMPMParticles):
    """Set rest particle volume from initial mass and gathered density."""
    p = wp.tid()
    particles.volumes[p] = particles.masses[p] / particles.densities[p]


@wp.kernel
def k_mlsmpm_p2g(
    particles: MLSMPMParticles,
    grid: DenseGrid,
    dt_: wp.array[float],
):
    """Fused MLS-MPM particle-to-grid mass, momentum, and force transfer."""
    p = wp.tid()
    dt = dt_[0]

    mass = particles.masses[p]
    velocity = particles.velocities[p]
    position = particles.positions[p]
    B = particles.affine_matrices[p]
    FE = particles.elastic_deformations[p]
    FP = particles.plastic_deformations[p]
    volume_0 = particles.volumes[p]

    pk_stress = snow_pk1_stress(
        FE,
        FP,
        particles.hardening_coefs[p],
        particles.mus[p],
        particles.lambdas[p],
    )
    force = -1.0 * (volume_0 * pk_stress @ wp.transpose(FE))

    D_inv = wp.vec3(
        3.0 / (grid.cell_size[0] * grid.cell_size[0]),
        3.0 / (grid.cell_size[1] * grid.cell_size[1]),
        3.0 / (grid.cell_size[2] * grid.cell_size[2]),
    )
    D_inv_diag = wp.diag(D_inv)
    Q = (mass * B + dt * force) @ D_inv_diag

    base, wx, wy, wz = compute_weights(
        position,
        grid.min_coord,
        grid.cell_size,
    )

    for dk in range(4):
        for dj in range(4):
            for di in range(4):
                i = base[0] + di
                j = base[1] + dj
                k = base[2] + dk

                if (
                    i < 0
                    or i >= grid.masses.shape[0]
                    or j < 0
                    or j >= grid.masses.shape[1]
                    or k < 0
                    or k >= grid.masses.shape[2]
                ):
                    continue

                weight = wx[di] * wy[dj] * wz[dk]
                offset = grid_index_to_coord(grid, i, j, k) - position

                wp.atomic_add(grid.masses, i, j, k, weight * mass)
                wp.atomic_add(
                    grid.velocities,
                    i,
                    j,
                    k,
                    weight * (mass * velocity + Q @ offset),
                )


@wp.kernel
def k_mlsmpm_update_grid(
    grid: DenseGrid,
    active_nodes: wp.array[wp.vec3i],
    active_count: wp.array[int],
    dt_: wp.array[float],
    params: SimParams,
):
    """Apply gravitational acceleration on active grid nodes."""
    active_id = wp.tid()
    if active_id >= active_count[0]:
        return

    dt = dt_[0]
    coord = active_nodes[active_id]
    i, j, k = coord[0], coord[1], coord[2]

    vel = grid.velocities[i, j, k]
    vel += dt * params.gravity
    grid.new_velocities[i, j, k] = vel


@wp.kernel
def k_mlsmpm_grid_collisions(
    grid: DenseGrid,
    active_nodes: wp.array[wp.vec3i],
    active_count: wp.array[int],
    obstacles: wp.array[wp.uint64],
    dt_: wp.array[float],
    constrained: wp.array[int],
    params: SimParams,
):
    """Resolve mesh and domain-wall collisions on active grid nodes."""
    active_id = wp.tid()
    if active_id >= active_count[0]:
        return

    dt = dt_[0]
    coord = active_nodes[active_id]
    i, j, k = coord[0], coord[1], coord[2]

    position = grid_index_to_coord(grid, i, j, k)
    velocity = grid.new_velocities[i, j, k]

    velocity, mesh_hit = resolve_mesh_collision(
        position,
        velocity,
        dt,
        obstacles,
        params.max_collision_dist,
        params.coulomb_friction,
    )
    velocity, wall_hit = resolve_domain_walls(
        coord,
        grid.dimensions,
        velocity,
        params.wall_layers,
    )

    grid.new_velocities[i, j, k] = velocity
    constrained[active_id] = wp.max(mesh_hit, wall_hit)


@wp.kernel
def k_mlsmpm_hessian_action(
    grid: DenseGrid,
    particles: MLSMPMParticles,
    active_flags: wp.array[int],
    active_offsets: wp.array[int],
    constrained: wp.array[int],
    x: wp.array[wp.vec3],
    hx: wp.array[wp.vec3],
):
    """Accumulate the elastic energy Hessian action ``H x`` per particle."""
    p = wp.tid()

    position = particles.positions[p]
    base, wx, wy, wz = compute_weights(
        position,
        grid.min_coord,
        grid.cell_size,
    )

    F_Ep = particles.elastic_deformations[p]
    F_Pp = particles.plastic_deformations[p]
    xi = particles.hardening_coefs[p]
    V_0 = particles.volumes[p]

    D_inverse = wp.vec3(
        3.0 / (grid.cell_size[0] * grid.cell_size[0]),
        3.0 / (grid.cell_size[1] * grid.cell_size[1]),
        3.0 / (grid.cell_size[2] * grid.cell_size[2]),
    )

    A = wp.mat33(0.0)
    for dk in range(4):
        for dj in range(4):
            for di in range(4):
                i = base[0] + di
                j = base[1] + dj
                k = base[2] + dk

                if (
                    i < 0
                    or i >= grid.masses.shape[0]
                    or j < 0
                    or j >= grid.masses.shape[1]
                    or k < 0
                    or k >= grid.masses.shape[2]
                ):
                    continue

                flat_idx = grid_index_to_flat(grid, i, j, k)
                if active_flags[flat_idx] == 0:
                    continue
                active_id = active_offsets[flat_idx]
                if constrained[active_id] == 1:
                    continue

                weight = wx[di] * wy[dj] * wz[dk]
                offset = grid_index_to_coord(grid, i, j, k) - position
                grad_weight = weight * wp.cw_mul(D_inverse, offset)

                A += wp.outer(x[active_id], grad_weight)

    dF = A @ F_Ep
    dP = snow_pk1_differential(
        F_Ep,
        dF,
        F_Pp,
        xi,
        particles.mus[p],
        particles.lambdas[p],
    )
    force = V_0 * dP @ wp.transpose(F_Ep)

    for dk in range(4):
        for dj in range(4):
            for di in range(4):
                i = base[0] + di
                j = base[1] + dj
                k = base[2] + dk

                if (
                    i < 0
                    or i >= grid.masses.shape[0]
                    or j < 0
                    or j >= grid.masses.shape[1]
                    or k < 0
                    or k >= grid.masses.shape[2]
                ):
                    continue

                flat_idx = grid_index_to_flat(grid, i, j, k)
                if active_flags[flat_idx] == 0:
                    continue
                active_id = active_offsets[flat_idx]
                if constrained[active_id] == 1:
                    continue

                weight = wx[di] * wy[dj] * wz[dk]
                offset = grid_index_to_coord(grid, i, j, k) - position
                grad_weight = weight * wp.cw_mul(D_inverse, offset)

                wp.atomic_add(hx, active_id, force @ grad_weight)


@wp.kernel
def k_mlsmpm_g2p(
    particles: MLSMPMParticles,
    grid: DenseGrid,
    obstacles: wp.array[wp.uint64],
    dt_: wp.array[float],
    params: SimParams,
):
    """MLS-MPM grid-to-particle transfer, plasticity, collision, and advect."""
    p = wp.tid()
    dt = dt_[0]
    position = particles.positions[p]

    base, wx, wy, wz = compute_weights(
        position,
        grid.min_coord,
        grid.cell_size,
    )

    velocity = wp.vec3(0.0)
    B = wp.mat33(0.0)

    for dk in range(4):
        for dj in range(4):
            for di in range(4):
                i = base[0] + di
                j = base[1] + dj
                k = base[2] + dk

                if (
                    i < 0
                    or i >= grid.masses.shape[0]
                    or j < 0
                    or j >= grid.masses.shape[1]
                    or k < 0
                    or k >= grid.masses.shape[2]
                ):
                    continue

                weight = wx[di] * wy[dj] * wz[dk]
                node_vel = grid.new_velocities[i, j, k]
                offset = grid_index_to_coord(grid, i, j, k) - position

                velocity += weight * node_vel
                B += weight * wp.outer(node_vel, offset)

    particles.velocities[p] = velocity
    particles.affine_matrices[p] = B

    D_inv = wp.vec3(
        3.0 / (grid.cell_size[0] * grid.cell_size[0]),
        3.0 / (grid.cell_size[1] * grid.cell_size[1]),
        3.0 / (grid.cell_size[2] * grid.cell_size[2]),
    )
    C = B @ wp.diag(D_inv)
    I = wp.identity(3, dtype=wp.float32)

    F_Ep = particles.elastic_deformations[p]
    F_Pp = particles.plastic_deformations[p]
    F_E_tentative = (I + dt * C) @ F_Ep

    F_E_new, F_P_new = snow_plasticity_project(
        F_E_tentative,
        F_Pp,
        particles.critical_compressions[p],
        particles.critical_stretches[p],
    )
    particles.elastic_deformations[p] = F_E_new
    particles.plastic_deformations[p] = F_P_new

    velocity, _hit = resolve_mesh_collision(
        position,
        velocity,
        dt,
        obstacles,
        params.max_collision_dist,
        params.coulomb_friction,
    )

    particles.velocities[p] = velocity
    particles.positions[p] = position + dt * velocity
