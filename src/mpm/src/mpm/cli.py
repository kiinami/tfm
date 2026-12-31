# ruff: noqa: T201
"""Command-line interface for listing and running 3D MPM simulations."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from dataclasses import fields
from ipaddress import IPv4Address
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mpm.config import apply_overrides
from mpm.paths import scenes_dir
from mpm.rendering import FrameSink, NullSink, RerunSink
from mpm.runner import RunSpec, run_simulation
from mpm.solvers import get_solver, list_solvers

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType


def _load_scenes_module() -> ModuleType:
    """Import the repository's top-level ``scenes`` package from any CWD."""
    target_dir = scenes_dir().resolve()
    init_path = target_dir / "__init__.py"
    if not init_path.is_file():
        msg = f"Scenes package not found: {target_dir}"
        raise FileNotFoundError(msg)

    existing = sys.modules.get("scenes")
    existing_file = getattr(existing, "__file__", None)
    if (
        existing is not None
        and isinstance(existing_file, str)
        and Path(existing_file).resolve() == init_path
    ):
        return existing

    spec = importlib.util.spec_from_file_location(
        "scenes",
        init_path,
        submodule_search_locations=[str(target_dir)],
    )
    if spec is None or spec.loader is None:
        msg = f"Could not create module spec for scenes package: {init_path}"
        raise ImportError(msg)

    module = importlib.util.module_from_spec(spec)
    sys.modules["scenes"] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        if existing is None:
            sys.modules.pop("scenes", None)
        else:
            sys.modules["scenes"] = existing
        raise
    return module


def _parse_override_pairs(entries: Sequence[str]) -> dict[str, str]:
    """Parse repeatable ``KEY=VALUE`` CLI override strings into a dict."""
    overrides: dict[str, str] = {}
    for entry in entries:
        if "=" not in entry:
            msg = f"Invalid --set entry {entry!r}; expected KEY=VALUE"
            raise ValueError(msg)
        key, value = entry.split("=", 1)
        key = key.strip()
        if not key:
            msg = f"Invalid --set entry {entry!r}; key cannot be empty"
            raise ValueError(msg)
        overrides[key] = value
    return overrides


def _format_solver_fields(config_type: type[Any]) -> str:
    """Format dataclass field names and default values for display."""
    default_cfg = config_type()
    parts: list[str] = []
    for f in fields(config_type):
        value = getattr(default_cfg, f.name)
        formatted = value.value if hasattr(value, "value") else value
        parts.append(f"{f.name}={formatted}")
    return ", ".join(parts)


def _cmd_list() -> None:
    scenes_mod = _load_scenes_module()
    print("Scenes:")
    for name in scenes_mod.list_scenes():
        print(f"  - {name}")

    print("\nSolvers:")
    for name in list_solvers():
        solver_cls = get_solver(name)
        cfg_fields = _format_solver_fields(solver_cls.config_type)
        print(f"  - {name} ({cfg_fields})")


def _build_sink(save_path: str | None, *, headless: bool, grpc_addr: IPv4Address | None, grpc_port: int = 9876) -> FrameSink:
    if save_path is not None:
        return RerunSink(save_path=save_path, spawn=False)
    if headless:
        return NullSink()
    if grpc_addr is not None:
        return RerunSink(spawn=True, grpc_addr=grpc_addr, grpc_port=grpc_port)
    return RerunSink(spawn=True)


def _cmd_run(args: argparse.Namespace) -> None:
    scenes_mod = _load_scenes_module()
    scene = scenes_mod.get_scene(args.scene)
    solver_cls = get_solver(args.solver)
    default_cfg = solver_cls.config_type()
    overrides = _parse_override_pairs(args.overrides)
    scene, solver_cfg = apply_overrides(scene, default_cfg, overrides)
    grpc_addr: IPv4Address | None = getattr(args, "grpc_addr", None)
    grpc_port: int = getattr(args, "grpc_port", 9876)

    sink = _build_sink(args.save_path, headless=args.headless, grpc_addr=grpc_addr, grpc_port=grpc_port)
    spec = RunSpec(
        scene=scene,
        solver_name=args.solver,
        solver_config=solver_cfg,
    )
    result = run_simulation(spec, sink, show_progress=True)
    print(
        f"Finished {result.solver_name}:{result.scene_name} — "
        f"sim_time={result.sim_time:.4f}s, "
        f"wall_time={result.wall_time:.3f}s, "
        f"steps={result.total_steps}, "
        f"particles={result.particle_count}"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mpm",
        description="Unified 3D Material Point Method (MPM) simulator CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "list",
        help="List available scenes and solver plugins.",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Run a single simulation scene.",
    )
    run_parser.add_argument("scene", help="Name of the scene to run.")
    run_parser.add_argument(
        "--solver",
        default="mlsmpm",
        help="Solver plugin name (default: mlsmpm).",
    )
    run_parser.add_argument(
        "--set",
        dest="overrides",
        metavar="KEY=VALUE",
        action="append",
        default=[],
        help="Override a scene, physics, material, or solver field.",
    )
    run_parser.add_argument(
        "--save",
        dest="save_path",
        metavar="PATH",
        default=None,
        help="Save Rerun recording to an .rrd file instead of spawning.",
    )
    run_parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without a live viewer (uses NullSink unless --save is set).",
    )
    run_parser.add_argument(
        "--grpc-addr",
        type=IPv4Address,
        default=None,
        help="Address of a running Rerun gRPC server to connect to.",
    )
    run_parser.add_argument(
        "--grpc-port",
        type=int,
        default=9876,
        help="Port of a running Rerun gRPC server to connect to.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for the ``mpm`` command-line interface."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            _cmd_list()
        elif args.command == "run":
            _cmd_run(args)
    except (KeyError, ValueError, FileNotFoundError, TypeError) as exc:
        detail = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"error: {detail}", file=sys.stderr)
        raise SystemExit(1) from exc
