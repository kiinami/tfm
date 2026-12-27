"""Shared mesh obstacle and domain-wall collision helpers."""

import warp as wp

from mpm.math import EPSILON


@wp.func
def resolve_mesh_collision(
    position: wp.vec3,
    velocity: wp.vec3,
    dt: float,
    obstacles: wp.array[wp.uint64],
    max_dist: float,
    friction: float,
) -> tuple[wp.vec3, wp.int32]:
    """Resolve separating Coulomb friction against static obstacle meshes."""
    hit = wp.int32(0)

    for b in range(obstacles.shape[0]):
        test_position = position + dt * velocity
        obs_id = obstacles[b]

        query = wp.mesh_query_point_sign_normal(
            obs_id,
            test_position,
            max_dist,
            EPSILON,
        )

        if query.result:
            p = wp.mesh_eval_position(obs_id, query.face, query.u, query.v)
            delta = test_position - p
            dist = wp.length(delta) * query.sign

            if dist <= 0.0:
                delta_len = wp.length(delta)

                if delta_len > 1e-6:
                    normal = (delta / delta_len) * query.sign
                else:
                    v0 = wp.mesh_eval_position(obs_id, query.face, 0.0, 0.0)
                    v1 = wp.mesh_eval_position(obs_id, query.face, 1.0, 0.0)
                    v2 = wp.mesh_eval_position(obs_id, query.face, 0.0, 1.0)
                    normal = wp.normalize(wp.cross(v1 - v0, v2 - v0))

                velocity_normal = wp.dot(velocity, normal)
                velocity_tangent = velocity - velocity_normal * normal

                if velocity_normal >= 0.0:
                    continue

                hit = wp.int32(1)
                tangent_len = wp.length(velocity_tangent)
                if tangent_len <= -friction * velocity_normal:
                    velocity = wp.vec3(0.0, 0.0, 0.0)
                else:
                    velocity = (
                        velocity_tangent
                        + friction
                        * velocity_normal
                        * (velocity_tangent / tangent_len)
                    )

    return velocity, hit


@wp.func
def resolve_domain_walls(
    idx: wp.vec3i,
    dimensions: wp.vec3ui,
    velocity: wp.vec3,
    wall_layers: wp.int32,
) -> tuple[wp.vec3, wp.int32]:
    """Apply separating slip boundary conditions on outer domain layers."""
    hit = wp.int32(0)

    for a in range(3):
        if idx[a] < wall_layers and velocity[a] < 0.0:
            velocity[a] = 0.0
            hit = wp.int32(1)
        if idx[a] >= int(dimensions[a]) - wall_layers and velocity[a] > 0.0:
            velocity[a] = 0.0
            hit = wp.int32(1)

    return velocity, hit
