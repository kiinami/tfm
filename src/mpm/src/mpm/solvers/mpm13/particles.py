"""MPM-2013 particle state struct and initialization kernel."""

import warp as wp

from mpm.geometry import SampledParticles


@wp.kernel
def k_mpm13_fill_identity_deformations(
    elastic_deformations: wp.array[wp.mat33],
    plastic_deformations: wp.array[wp.mat33],
):
    """Initialize elastic and plastic deformation gradients to identity."""
    p = wp.tid()
    eye = wp.identity(3, dtype=wp.float32)
    elastic_deformations[p] = eye
    plastic_deformations[p] = eye


@wp.struct
class MPM13Particles:
    """SoA GPU particle buffers for the MPM-2013 snow solver."""

    volumes: wp.array[float]
    masses: wp.array[float]
    densities: wp.array[float]

    critical_compressions: wp.array[float]
    critical_stretches: wp.array[float]
    hardening_coefs: wp.array[float]
    mus: wp.array[float]
    lambdas: wp.array[float]

    positions: wp.array[wp.vec3]
    velocities: wp.array[wp.vec3]
    affine_matrices: wp.array[wp.mat33]
    elastic_deformations: wp.array[wp.mat33]
    plastic_deformations: wp.array[wp.mat33]

    # @wp.struct leaves classmethod descriptors unbound in Warp 1.17.0.
    @staticmethod
    def from_sampled(
        sampled: SampledParticles,
        device: str = "cuda",
    ) -> "MPM13Particles":
        """Build ``MPM13Particles`` from pre-sampled emitter buffers."""
        n = len(sampled)
        particles = MPM13Particles()

        particles.volumes = sampled.volumes
        particles.masses = sampled.masses
        particles.densities = wp.zeros(shape=n, dtype=float, device=device)

        particles.critical_compressions = sampled.critical_compressions
        particles.critical_stretches = sampled.critical_stretches
        particles.hardening_coefs = sampled.hardening_coefs
        particles.mus = sampled.mus
        particles.lambdas = sampled.lambdas

        particles.positions = sampled.positions
        particles.velocities = sampled.velocities
        particles.affine_matrices = wp.zeros(
            shape=n,
            dtype=wp.mat33,
            device=device,
        )
        particles.elastic_deformations = wp.empty(
            shape=n,
            dtype=wp.mat33,
            device=device,
        )
        particles.plastic_deformations = wp.empty(
            shape=n,
            dtype=wp.mat33,
            device=device,
        )

        if n > 0:
            wp.launch(
                kernel=k_mpm13_fill_identity_deformations,
                dim=n,
                inputs=[
                    particles.elastic_deformations,
                    particles.plastic_deformations,
                ],
                device=device,
            )

        return particles

    def __len__(self) -> int:
        """Return the number of particles."""
        if hasattr(self, "volumes") and self.volumes is not None:
            return len(self.volumes)
        return 0
