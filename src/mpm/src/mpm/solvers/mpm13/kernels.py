# ruff: noqa: N806
"""MPM-2013 Warp kernels using shared snow, collision, and grid helpers."""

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
from mpm.math import bspline_dw, bspline_w
from mpm.solvers.mpm13.particles import MPM13Particles


@wp.struct
class Weights:
    """Precomputed cubic B-spline weights and gradients per particle."""

    base: wp.array[wp.vec3i]
    wx: wp.array[wp.vec4]
    wy: wp.array[wp.vec4]
    wz: wp.array[wp.vec4]
    dwx: wp.array[wp.vec4]
    dwy: wp.array[wp.vec4]
    dwz: wp.array[wp.vec4]

    # @wp.struct leaves classmethod descriptors unbound in Warp 1.17.0.
    @staticmethod
    def create(n: int, device: str = "cuda") -> "Weights":
        """Allocate uninitialized weight buffers for ``n`` particles."""
        weights = Weights()
        weights.base = wp.empty(n, dtype=wp.vec3i, device=device)
        weights.wx = wp.empty(n, dtype=wp.vec4, device=device)
        weights.wy = wp.empty(n, dtype=wp.vec4, device=device)
        weights.wz = wp.empty(n, dtype=wp.vec4, device=device)
        weights.dwx = wp.empty(n, dtype=wp.vec4, device=device)
        weights.dwy = wp.empty(n, dtype=wp.vec4, device=device)
        weights.dwz = wp.empty(n, dtype=wp.vec4, device=device)
        return weights


@wp.kernel
def k_mpm13_compute_weights(
    particles: MPM13Particles,
    grid: DenseGrid,
    weights: Weights,
):
    """Precompute base grid indices and cubic B-spline weights/gradients."""
    p = wp.tid()

    position = particles.positions[p]
    rel_pos = position - grid.min_coord

    base_i = wp.int32(wp.floor(rel_pos[0] / grid.cell_size[0])) - 1
    base_j = wp.int32(wp.floor(rel_pos[1] / grid.cell_size[1])) - 1
    base_k = wp.int32(wp.floor(rel_pos[2] / grid.cell_size[2])) - 1

    weights.base[p] = wp.vec3i(base_i, base_j, base_k)

    wx = wp.vec4(0.0)
    wy = wp.vec4(0.0)
    wz = wp.vec4(0.0)
    dwx = wp.vec4(0.0)
    dwy = wp.vec4(0.0)
    dwz = wp.vec4(0.0)

    for d in range(4):
        node_x = grid.min_coord[0] + float(base_i + d) * grid.cell_size[0]
        node_y = grid.min_coord[1] + float(base_j + d) * grid.cell_size[1]
        node_z = grid.min_coord[2] + float(base_k + d) * grid.cell_size[2]

        dx = (position[0] - node_x) / grid.cell_size[0]
        dy = (position[1] - node_y) / grid.cell_size[1]
        dz = (position[2] - node_z) / grid.cell_size[2]

        wx[d] = bspline_w(dx)
        wy[d] = bspline_w(dy)
        wz[d] = bspline_w(dz)

        dwx[d] = bspline_dw(dx) / grid.cell_size[0]
        dwy[d] = bspline_dw(dy) / grid.cell_size[1]
        dwz[d] = bspline_dw(dz) / grid.cell_size[2]

    weights.wx[p] = wx
    weights.wy[p] = wy
    weights.wz[p] = wz
    weights.dwx[p] = dwx
    weights.dwy[p] = dwy
    weights.dwz[p] = dwz


@wp.kernel
def k_mpm13_p2g(
    particles: MPM13Particles,
    grid: DenseGrid,
    weights: Weights,
):
    """Transfer particle mass and momentum (APIC or PIC/FLIP) to the grid."""
    p = wp.tid()

    mass = particles.masses[p]
    velocity = particles.velocities[p]
    position = particles.positions[p]

    D_inverse = wp.vec3(
        3.0 / (grid.cell_size[0] * grid.cell_size[0]),
        3.0 / (grid.cell_size[1] * grid.cell_size[1]),
        3.0 / (grid.cell_size[2] * grid.cell_size[2]),
    )
    C = particles.affine_matrices[p] @ wp.diag(D_inverse)

    base = weights.base[p]
    wx = weights.wx[p]
    wy = weights.wy[p]
    wz = weights.wz[p]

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
                    weight * mass * (velocity + C @ offset),
                )


@wp.kernel
def k_mpm13_calculate_density(
    grid: DenseGrid,
    weights: Weights,
    particles: MPM13Particles,
):
    """Gather particle density from nodal masses using precomputed weights."""
    p = wp.tid()

    base = weights.base[p]
    wx = weights.wx[p]
    wy = weights.wy[p]
    wz = weights.wz[p]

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
def k_mpm13_set_initial_volumes(particles: MPM13Particles):
    """Set rest particle volume from initial mass and gathered density."""
    p = wp.tid()
    particles.volumes[p] = particles.masses[p] / particles.densities[p]


@wp.kernel
def k_mpm13_calculate_forces(
    grid: DenseGrid,
    forces: wp.array3d[wp.vec3],
    weights: Weights,
    particles: MPM13Particles,
):
    """Scatter internal elastic forces onto grid nodes."""
    p = wp.tid()

    base = weights.base[p]
    wx = weights.wx[p]
    wy = weights.wy[p]
    wz = weights.wz[p]
    dwx = weights.dwx[p]
    dwy = weights.dwy[p]
    dwz = weights.dwz[p]

    F_Ep = particles.elastic_deformations[p]
    F_Pp = particles.plastic_deformations[p]
    V_0 = particles.volumes[p]

    pk_stress = snow_pk1_stress(
        F_Ep,
        F_Pp,
        particles.hardening_coefs[p],
        particles.mus[p],
        particles.lambdas[p],
    )
    force = -1.0 * (V_0 * pk_stress @ wp.transpose(F_Ep))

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

                grad_weight = wp.vec3(
                    dwx[di] * wy[dj] * wz[dk],
                    wx[di] * dwy[dj] * wz[dk],
                    wx[di] * wy[dj] * dwz[dk],
                )

                wp.atomic_add(forces, i, j, k, force @ grad_weight)


@wp.kernel
def k_mpm13_update_grid(
    grid: DenseGrid,
    forces: wp.array3d[wp.vec3],
    active_nodes: wp.array[wp.vec3i],
    active_count: wp.array[int],
    dt_: wp.array[float],
    params: SimParams,
):
    """Integrate gravity and nodal internal forces on active grid nodes."""
    active_id = wp.tid()
    if active_id >= active_count[0]:
        return

    dt = dt_[0]
    coord = active_nodes[active_id]
    i, j, k = coord[0], coord[1], coord[2]

    mass = grid.masses[i, j, k]
    vel = grid.velocities[i, j, k]

    vel += dt * (params.gravity + forces[i, j, k] / mass)
    grid.new_velocities[i, j, k] = vel


@wp.kernel
def k_mpm13_grid_collisions(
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
def k_mpm13_hessian_action(
    grid: DenseGrid,
    weights: Weights,
    particles: MPM13Particles,
    active_flags: wp.array[int],
    active_offsets: wp.array[int],
    constrained: wp.array[int],
    x: wp.array[wp.vec3],
    hx: wp.array[wp.vec3],
):
    """Accumulate the elastic energy Hessian action ``H x`` per particle."""
    p = wp.tid()

    base = weights.base[p]
    wx = weights.wx[p]
    wy = weights.wy[p]
    wz = weights.wz[p]
    dwx = weights.dwx[p]
    dwy = weights.dwy[p]
    dwz = weights.dwz[p]

    F_Ep = particles.elastic_deformations[p]
    F_Pp = particles.plastic_deformations[p]
    xi = particles.hardening_coefs[p]
    V_0 = particles.volumes[p]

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

                grad_weight = wp.vec3(
                    dwx[di] * wy[dj] * wz[dk],
                    wx[di] * dwy[dj] * wz[dk],
                    wx[di] * wy[dj] * dwz[dk],
                )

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

                grad_weight = wp.vec3(
                    dwx[di] * wy[dj] * wz[dk],
                    wx[di] * dwy[dj] * wz[dk],
                    wx[di] * wy[dj] * dwz[dk],
                )

                wp.atomic_add(hx, active_id, force @ grad_weight)


@wp.kernel
def k_mpm13_update_deformations(
    particles: MPM13Particles,
    grid: DenseGrid,
    weights: Weights,
    dt_: wp.array[float],
):
    """Update elastic and plastic deformation gradients with SVD clamping."""
    p = wp.tid()
    dt = dt_[0]

    base = weights.base[p]
    wx = weights.wx[p]
    wy = weights.wy[p]
    wz = weights.wz[p]
    dwx = weights.dwx[p]
    dwy = weights.dwy[p]
    dwz = weights.dwz[p]

    F_Ep = particles.elastic_deformations[p]
    F_Pp = particles.plastic_deformations[p]

    velocity_gradient = wp.mat33(0.0)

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

                grad_weight = wp.vec3(
                    dwx[di] * wy[dj] * wz[dk],
                    wx[di] * dwy[dj] * wz[dk],
                    wx[di] * wy[dj] * dwz[dk],
                )

                new_velocity = grid.new_velocities[i, j, k]
                velocity_gradient += wp.outer(new_velocity, grad_weight)

    I = wp.identity(3, dtype=wp.float32)
    F_E_tentative = (I + dt * velocity_gradient) @ F_Ep

    F_E_new, F_P_new = snow_plasticity_project(
        F_E_tentative,
        F_Pp,
        particles.critical_compressions[p],
        particles.critical_stretches[p],
    )
    particles.elastic_deformations[p] = F_E_new
    particles.plastic_deformations[p] = F_P_new


@wp.kernel
def k_mpm13_g2p_picflip(
    particles: MPM13Particles,
    grid: DenseGrid,
    weights: Weights,
    params: SimParams,
):
    """Transfer grid velocities back to particles using PIC/FLIP blending."""
    p = wp.tid()

    base = weights.base[p]
    wx = weights.wx[p]
    wy = weights.wy[p]
    wz = weights.wz[p]

    v_pic = wp.vec3(0.0)
    v_flip = particles.velocities[p]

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
                node_velocity = grid.velocities[i, j, k]
                node_new_velocity = grid.new_velocities[i, j, k]

                v_pic += node_new_velocity * weight
                v_flip += (node_new_velocity - node_velocity) * weight

    alpha = params.picflip_alpha
    particles.velocities[p] = (1.0 - alpha) * v_pic + alpha * v_flip
    particles.affine_matrices[p] = wp.mat33(0.0)


@wp.kernel
def k_mpm13_g2p_apic(
    particles: MPM13Particles,
    grid: DenseGrid,
    weights: Weights,
):
    """Transfer grid velocities and affine matrices to particles via APIC."""
    p = wp.tid()

    base = weights.base[p]
    wx = weights.wx[p]
    wy = weights.wy[p]
    wz = weights.wz[p]

    position = particles.positions[p]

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
                node_new_velocity = grid.new_velocities[i, j, k]
                offset = grid_index_to_coord(grid, i, j, k) - position

                velocity += weight * node_new_velocity
                B += weight * wp.outer(node_new_velocity, offset)

    particles.velocities[p] = velocity
    particles.affine_matrices[p] = B


@wp.kernel
def k_mpm13_particle_collisions(
    particles: MPM13Particles,
    obstacles: wp.array[wp.uint64],
    dt_: wp.array[float],
    params: SimParams,
):
    """Resolve separating Coulomb friction between particles and obstacles."""
    p = wp.tid()
    dt = dt_[0]

    position = particles.positions[p]
    velocity = particles.velocities[p]

    velocity, _hit = resolve_mesh_collision(
        position,
        velocity,
        dt,
        obstacles,
        params.max_collision_dist,
        params.coulomb_friction,
    )
    particles.velocities[p] = velocity


@wp.kernel
def k_mpm13_advect(particles: MPM13Particles, dt_: wp.array[float]):
    """Advect particle positions using updated particle velocities."""
    p = wp.tid()
    dt = dt_[0]
    particles.positions[p] += dt * particles.velocities[p]
