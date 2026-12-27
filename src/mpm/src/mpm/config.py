"""Simulation configuration, Warp parameter struct, and CLI overrides."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from enum import StrEnum
from typing import (
    TYPE_CHECKING,
    Any,
    TypeVar,
    get_args,
    get_origin,
    get_type_hints,
)

import warp as wp

if TYPE_CHECKING:
    from mpm.scene import Scene


class Method(StrEnum):
    """Time-integration method."""

    EXPLICIT = "explicit"
    IMPLICIT = "implicit"


@dataclass(frozen=True)
class PhysicsConfig:
    """Scene-level physical parameters shared across solver backends."""

    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    coulomb_friction: float = 0.9
    max_collision_dist: float = 0.02
    wall_layers: int = 3


@dataclass(frozen=True)
class SolverConfig:
    """Base solver configuration shared across 3D MPM backends."""

    method: Method = Method.EXPLICIT
    cfl: float = 0.4
    min_dt: float = 1e-6
    max_dt: float = 5e-4
    implicit_beta: float = 0.5
    cr_tol: float = 1e-4
    cr_maxiter: int = 3000
    device: str = "cuda"


@wp.struct
class SimParams:
    """Device-side simulation parameters passed into Warp kernels."""

    gravity: wp.vec3
    coulomb_friction: float
    max_collision_dist: float
    wall_layers: wp.int32
    cfl: float
    min_dt: float
    max_dt: float
    implicit_beta: float
    picflip_alpha: float


def make_sim_params(
    physics: PhysicsConfig,
    solver_cfg: SolverConfig,
    *,
    picflip_alpha: float = 0.95,
) -> SimParams:
    """Populate a Warp ``SimParams`` struct from host config dataclasses."""
    params = SimParams()
    params.gravity = wp.vec3(*physics.gravity)
    params.coulomb_friction = float(physics.coulomb_friction)
    params.max_collision_dist = float(physics.max_collision_dist)
    params.wall_layers = wp.int32(physics.wall_layers)
    params.cfl = float(solver_cfg.cfl)
    params.min_dt = float(solver_cfg.min_dt)
    params.max_dt = float(solver_cfg.max_dt)
    params.implicit_beta = float(solver_cfg.implicit_beta)
    params.picflip_alpha = float(picflip_alpha)
    return params


TConfig = TypeVar("TConfig", bound=SolverConfig)

_TRUE_STRINGS = frozenset({"true", "1", "yes", "on"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "off"})
_SCENE_SCALAR_FIELDS = {"duration": float, "fps": int}


def _dataclass_field_types(obj: Any) -> dict[str, Any]:
    cls = type(obj)
    hints = get_type_hints(cls)
    return {f.name: hints[f.name] for f in fields(cls)}


def _valid_keys(scene: Scene, solver_cfg: SolverConfig) -> list[str]:
    solver_names = [f.name for f in fields(type(solver_cfg))]
    physics_names = [f.name for f in fields(type(scene.physics))]
    keys: list[str] = [
        *solver_names,
        *_SCENE_SCALAR_FIELDS.keys(),
        *physics_names,
        *(f"solver.{name}" for name in solver_names),
        *(f"physics.{name}" for name in physics_names),
    ]
    material_names: set[str] = set()
    for idx, emitter in enumerate(scene.emitters):
        for f in fields(type(emitter.material)):
            material_names.add(f.name)
            keys.append(f"emitters.{idx}.material.{f.name}")
    keys.extend(f"material.{name}" for name in sorted(material_names))
    return keys


def _parse_value(
    key: str,
    raw: str,
    target_type: Any,
    valid_keys: list[str],
) -> Any:
    text = raw.strip()
    if target_type is bool:
        lowered = text.lower()
        if lowered in _TRUE_STRINGS:
            return True
        if lowered in _FALSE_STRINGS:
            return False
        msg = (
            f"Invalid bool value {raw!r} for override {key!r}; "
            f"valid keys: {', '.join(valid_keys)}"
        )
        raise ValueError(msg)

    if isinstance(target_type, type) and issubclass(target_type, StrEnum):
        try:
            return target_type(text)
        except ValueError as exc:
            choices = ", ".join(member.value for member in target_type)
            msg = (
                f"Invalid value {raw!r} for override {key!r} "
                f"(expected one of: {choices}); "
                f"valid keys: {', '.join(valid_keys)}"
            )
            raise ValueError(msg) from exc

    if target_type is int:
        try:
            return int(text)
        except ValueError as exc:
            msg = (
                f"Invalid int value {raw!r} for override {key!r}; "
                f"valid keys: {', '.join(valid_keys)}"
            )
            raise ValueError(msg) from exc

    if target_type is float:
        try:
            return float(text)
        except ValueError as exc:
            msg = (
                f"Invalid float value {raw!r} for override {key!r}; "
                f"valid keys: {', '.join(valid_keys)}"
            )
            raise ValueError(msg) from exc

    if target_type is str:
        return raw

    if get_origin(target_type) is tuple and get_args(target_type) == (
        float,
        float,
        float,
    ):
        parts = [part.strip() for part in text.split(",")]
        if len(parts) != 3:
            msg = (
                f"Invalid 3-tuple value {raw!r} for override {key!r} "
                f"(expected 'x,y,z'); valid keys: {', '.join(valid_keys)}"
            )
            raise ValueError(msg)
        try:
            return (float(parts[0]), float(parts[1]), float(parts[2]))
        except ValueError as exc:
            msg = (
                f"Invalid 3-tuple value {raw!r} for override {key!r} "
                f"(expected numeric 'x,y,z'); "
                f"valid keys: {', '.join(valid_keys)}"
            )
            raise ValueError(msg) from exc

    msg = (
        f"Unsupported override type {target_type!r} for key {key!r}; "
        f"valid keys: {', '.join(valid_keys)}"
    )
    raise ValueError(msg)


def _unknown_key_error(
    key: str,
    valid_keys: list[str],
    detail: str = "",
) -> ValueError:
    prefix = f"Unknown override key {key!r}"
    if detail:
        prefix = f"{prefix} ({detail})"
    return ValueError(f"{prefix}; valid keys: {', '.join(valid_keys)}")


def apply_overrides(
    scene: Scene,
    solver_cfg: TConfig,
    overrides: Mapping[str, str],
) -> tuple[Scene, TConfig]:
    """Return new ``(scene, solver_cfg)`` with string overrides applied."""
    valid_keys = _valid_keys(scene, solver_cfg)
    solver_types = _dataclass_field_types(solver_cfg)
    physics_types = _dataclass_field_types(scene.physics)

    solver_updates: dict[str, Any] = {}
    physics_updates: dict[str, Any] = {}
    scene_updates: dict[str, Any] = {}
    emitters = list(scene.emitters)
    emitters_changed = False

    for key, raw in overrides.items():
        if key.startswith("solver."):
            field_name = key.removeprefix("solver.")
            if field_name not in solver_types:
                raise _unknown_key_error(key, valid_keys)
            solver_updates[field_name] = _parse_value(
                key, raw, solver_types[field_name], valid_keys
            )
        elif key.startswith("physics."):
            field_name = key.removeprefix("physics.")
            if field_name not in physics_types:
                raise _unknown_key_error(key, valid_keys)
            physics_updates[field_name] = _parse_value(
                key, raw, physics_types[field_name], valid_keys
            )
        elif key.startswith("material."):
            field_name = key.removeprefix("material.")
            matched = False
            for idx, emitter in enumerate(emitters):
                mat_types = _dataclass_field_types(emitter.material)
                if field_name in mat_types:
                    parsed = _parse_value(
                        key, raw, mat_types[field_name], valid_keys
                    )
                    emitters[idx] = replace(
                        emitter,
                        material=replace(
                            emitter.material, **{field_name: parsed}
                        ),
                    )
                    matched = True
                    emitters_changed = True
            if not matched:
                raise _unknown_key_error(key, valid_keys)
        elif key.startswith("emitters."):
            parts = key.split(".")
            if len(parts) != 4 or parts[2] != "material":
                raise _unknown_key_error(key, valid_keys)
            try:
                idx = int(parts[1])
            except ValueError as exc:
                raise _unknown_key_error(
                    key, valid_keys, "invalid emitter index"
                ) from exc
            if not emitters:
                raise _unknown_key_error(
                    key,
                    valid_keys,
                    "scene has no emitters",
                )
            if idx < 0 or idx >= len(emitters):
                raise _unknown_key_error(
                    key,
                    valid_keys,
                    f"emitter index {idx} out of range "
                    f"(0..{len(emitters) - 1})",
                )
            field_name = parts[3]
            mat_types = _dataclass_field_types(emitters[idx].material)
            if field_name not in mat_types:
                raise _unknown_key_error(key, valid_keys)
            parsed = _parse_value(key, raw, mat_types[field_name], valid_keys)
            emitters[idx] = replace(
                emitters[idx],
                material=replace(
                    emitters[idx].material, **{field_name: parsed}
                ),
            )
            emitters_changed = True
        elif "." in key:
            raise _unknown_key_error(key, valid_keys)
        elif key in solver_types:
            solver_updates[key] = _parse_value(
                key, raw, solver_types[key], valid_keys
            )
        elif key in _SCENE_SCALAR_FIELDS:
            scene_updates[key] = _parse_value(
                key, raw, _SCENE_SCALAR_FIELDS[key], valid_keys
            )
        elif key in physics_types:
            physics_updates[key] = _parse_value(
                key, raw, physics_types[key], valid_keys
            )
        else:
            raise _unknown_key_error(key, valid_keys)

    if solver_updates:
        solver_cfg = replace(solver_cfg, **solver_updates)
    if physics_updates:
        scene_updates["physics"] = replace(scene.physics, **physics_updates)
    if emitters_changed:
        scene_updates["emitters"] = tuple(emitters)
    if scene_updates:
        scene = replace(scene, **scene_updates)
    return scene, solver_cfg
