# ruff: noqa: N803, N806
"""Snow constitutive model (Stomakhin et al. 2013) and Warp kernels."""

from dataclasses import dataclass
from typing import ClassVar

import warp as wp

from mpm.materials.base import MaterialConfig, MaterialId
from mpm.math import (
    cofactor,
    cofactor_differential,
    extract_rotation,
    polar_decompose,
    rotation_differential,
    safe_svd3,
)


@dataclass(frozen=True)
class SnowMaterial(MaterialConfig):
    """Fixed-corotated elastoplastic snow parameters."""

    material_id: ClassVar[MaterialId] = MaterialId.SNOW
    density: float = 200.0
    young_modulus: float = 1.4e5
    poisson_ratio: float = 0.2
    critical_compression: float = 2.5e-2
    critical_stretch: float = 7.5e-3
    hardening_coef: float = 10.0

    @property
    def mu(self) -> float:
        """Return initial shear modulus (second Lamé parameter)."""
        return self.young_modulus / (2.0 * (1.0 + self.poisson_ratio))

    @property
    def lmbd(self) -> float:
        """Return initial first Lamé parameter."""
        nu = self.poisson_ratio
        return self.young_modulus * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))


@wp.func
def snow_lame(
    F_P: wp.mat33,
    hardening_coef: float,
    mu0: float,
    lmbd0: float,
) -> tuple[float, float]:
    """Return hardened Lamé parameters ``(mu, lmbd)`` for snow."""
    Jp = wp.determinant(F_P)
    hardening_mult = wp.exp(hardening_coef * (1.0 - Jp))
    return mu0 * hardening_mult, lmbd0 * hardening_mult


@wp.func
def snow_pk1_stress(
    F_E: wp.mat33,
    F_P: wp.mat33,
    hardening_coef: float,
    mu0: float,
    lmbd0: float,
) -> wp.mat33:
    """Compute the fixed-corotated first Piola-Kirchhoff stress tensor."""
    mu, lmbd = snow_lame(F_P, hardening_coef, mu0, lmbd0)
    R_E = extract_rotation(F_E)
    J_E = wp.determinant(F_E)
    return 2.0 * mu * (F_E - R_E) + lmbd * (J_E - 1.0) * cofactor(F_E)


@wp.func
def snow_pk1_differential(
    F_E: wp.mat33,
    dF: wp.mat33,
    F_P: wp.mat33,
    hardening_coef: float,
    mu0: float,
    lmbd0: float,
) -> wp.mat33:
    """Compute the directional differential ``dP`` of snow PK1 stress."""
    mu, lmbd = snow_lame(F_P, hardening_coef, mu0, lmbd0)
    R, S = polar_decompose(F_E)
    dR = rotation_differential(dF, R, S)

    cof_F = cofactor(F_E)
    dcof_F = cofactor_differential(F_E, dF)

    contraction = 0.0
    for r in range(3):
        for c in range(3):
            contraction += cof_F[r, c] * dF[r, c]

    J = wp.determinant(F_E)

    return (
        2.0 * mu * (dF - dR)
        + lmbd * contraction * cof_F
        + lmbd * (J - 1.0) * dcof_F
    )


@wp.func
def snow_plasticity_project(
    F_E_tentative: wp.mat33,
    F_P: wp.mat33,
    crit_comp: float,
    crit_stretch: float,
) -> tuple[wp.mat33, wp.mat33]:
    """Clamp tentative elastic singular values and update ``(F_E, F_P)``."""
    F = F_E_tentative @ F_P

    U, sigma, V = safe_svd3(F_E_tentative)
    low = 1.0 - crit_comp
    high = 1.0 + crit_stretch
    sigma_clamped = wp.vec3(
        wp.clamp(sigma[0], low, high),
        wp.clamp(sigma[1], low, high),
        wp.clamp(sigma[2], low, high),
    )
    inv_sigma_clamped = wp.vec3(
        1.0 / sigma_clamped[0],
        1.0 / sigma_clamped[1],
        1.0 / sigma_clamped[2],
    )

    F_E_new = U @ wp.diag(sigma_clamped) @ wp.transpose(V)
    F_P_new = V @ wp.diag(inv_sigma_clamped) @ wp.transpose(U) @ F
    return F_E_new, F_P_new
