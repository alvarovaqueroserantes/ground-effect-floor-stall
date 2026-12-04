"""XLB 0.3.1 lid-driven cavity on the GPU inside WSL2, iterated to a steady-state residual criterion.

Runs in the isolated WSL venv, not the main env, one backend per process (``xlb.init`` sets global defaults). The cavity
follows the structure of XLB's 2D cavity example: D2Q9, BGK, FP32/FP32, equilibrium lid on the top row (edges removed)
and halfway bounce-back on the other walls.

Convergence uses the residual of the native Warp solver (``spikes/cfd_smoke/cfd_smoke/lbm_warp.py``):
``max(|u^n - u^(n-K)|) / (u_lid K)`` over all nodes and both components, below ``--tolerance`` for
``--consecutive-checks`` checks after ``--min-steps``. A wall-clock cap stops the run and marks it not converged.

Echoes from inside the stepper:

- JAX backend: the stepper's pull implementation and its collision operator are wrapped on the instance, and
  ``jax.debug.callback`` reports the runtime ``omega`` and ``timestep`` that the compiled step receives, for the first
  ``--echo-steps`` steps;
- Warp backend: ``warp.launch`` is wrapped and records the ``omega`` and ``timestep`` inputs passed to the stepper
  kernel for the first ``--echo-steps`` launches;
- both: the lid velocity and density stored in the boundary-condition objects the stepper applies, and the Reynolds
  number implied by the echoed ``omega``.

The JAX echo adds a host callback to every step, so ``--echo-steps 0`` (no wrapping) is used for throughput runs.

Writes one JSON result and, with ``--fields-out``, the final ``rho``, ``ux`` and ``uy`` fields (float64, ``.npz``).

Usage: python xlb_cavity_smoke.py --backend {jax,warp} --out result.json [--fields-out fields.npz] [--help]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from importlib import metadata
from typing import Any

PACKAGES = (
    "xlb",
    "jax",
    "jaxlib",
    "jax-cuda12-plugin",
    "jax-cuda12-pjrt",
    "warp-lang",
    "numpy",
    "nvidia-cuda-runtime-cu12",
)
ENV_KEYS = ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_FLAGS", "NVIDIA_TF32_OVERRIDE")


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def package_info() -> dict[str, Any]:
    info: dict[str, Any] = {}
    for name in PACKAGES:
        try:
            meta = metadata.metadata(name)
        except metadata.PackageNotFoundError:
            info[name] = None
            continue
        classifiers = [c for c in meta.get_all("Classifier") or [] if c.startswith("License")]
        info[name] = {
            "version": meta["Version"],
            "license": meta.get("License-Expression") or meta.get("License"),
            "license_classifiers": classifiers,
        }
    return info


def dotted(version: Any) -> str | None:
    return None if version is None else ".".join(str(v) for v in version)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("jax", "warp"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--fields-out", default=None)
    parser.add_argument("--n", type=int, default=129)
    parser.add_argument("--u-lid", type=float, default=0.05)
    parser.add_argument("--reynolds", type=float, default=100.0)
    parser.add_argument("--tolerance", type=float, default=2e-9)
    parser.add_argument("--check-interval", type=int, default=2000)
    parser.add_argument("--consecutive-checks", type=int, default=3)
    parser.add_argument("--min-steps", type=int, default=10_000)
    parser.add_argument("--max-steps", type=int, default=2_000_000)
    parser.add_argument("--max-wall-s", type=float, default=600.0)
    parser.add_argument("--echo-steps", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result: dict[str, Any] = {
        "backend": args.backend,
        "started_utc": utc_now(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "env": {k: os.environ.get(k) for k in ENV_KEYS},
        "arguments": vars(args),
        "packages": package_info(),
        "phases": {},
        "errors": [],
    }

    def fail(phase: str, exc: BaseException) -> None:
        result["errors"].append({"phase": phase, "error": repr(exc), "traceback": traceback.format_exc()})

    try:
        t0 = time.perf_counter()
        import jax
        import jax.numpy as jnp

        devices = jax.devices()
        result["jax"] = {
            "import_s": time.perf_counter() - t0,
            "devices": [str(d) for d in devices],
            "platforms": sorted({d.platform for d in devices}),
            "gpu_visible": any(d.platform == "gpu" for d in devices),
        }
    except Exception as exc:
        fail("jax_import", exc)

    try:
        t0 = time.perf_counter()
        import warp as wp

        wp.init()
        cuda = wp.get_cuda_devices()
        result["warp"] = {
            "init_s": time.perf_counter() - t0,
            "version": wp.config.version,
            "cuda_devices": [{"alias": d.alias, "name": d.name, "arch": d.arch} for d in cuda],
            "gpu_visible": len(cuda) > 0,
            "cuda_toolkit": dotted(wp.get_cuda_toolkit_version()),
            "cuda_driver": dotted(wp.get_cuda_driver_version()),
        }
    except Exception as exc:
        fail("warp_init", exc)

    echoes: list[dict[str, Any]] = []
    try:
        import numpy as np
        import warp as wp
        import xlb
        from xlb.compute_backend import ComputeBackend
        from xlb.grid import grid_factory
        from xlb.operator.boundary_condition import EquilibriumBC, HalfwayBounceBackBC
        from xlb.operator.stepper import IncompressibleNavierStokesStepper
        from xlb.precision_policy import PrecisionPolicy

        backend = ComputeBackend.JAX if args.backend == "jax" else ComputeBackend.WARP
        precision = PrecisionPolicy.FP32FP32
        t0 = time.perf_counter()
        velocity_set = xlb.velocity_set.D2Q9(precision_policy=precision, compute_backend=backend)
        xlb.init(velocity_set=velocity_set, default_backend=backend, default_precision_policy=precision)
        shape = (args.n, args.n)
        grid = grid_factory(shape, compute_backend=backend)
        box = grid.bounding_box_indices()
        box_no_edge = grid.bounding_box_indices(remove_edges=True)
        lid = box_no_edge["top"]
        walls = [box["bottom"][i] + box["left"][i] + box["right"][i] for i in range(velocity_set.d)]
        walls = np.unique(np.array(walls), axis=-1).tolist()
        bcs = [HalfwayBounceBackBC(indices=walls), EquilibriumBC(rho=1.0, u=(args.u_lid, 0.0), indices=lid)]
        stepper = IncompressibleNavierStokesStepper(grid=grid, boundary_conditions=bcs, collision_type="BGK")
        clength = args.n - 1
        nu = args.u_lid * clength / args.reynolds
        omega = 1.0 / (3.0 * nu + 0.5)

        if backend == ComputeBackend.JAX and args.echo_steps > 0:
            original_pull = type(stepper).jax_implementation_pull
            original_collision = stepper.collision

            def record(kind: str) -> Callable[[Any, Any], None]:
                def callback(value: Any, timestep: Any) -> None:
                    if len(echoes) < 4 * args.echo_steps:
                        echoes.append({"where": kind, "omega": float(value), "timestep": int(timestep)})

                return callback

            def echoed_pull(  # noqa: PLR0917 (signature of the wrapped XLB method)
                f_0: Any, f_1: Any, bc_mask: Any, missing_mask: Any, omega_in: Any, timestep: Any
            ) -> Any:
                jax.lax.cond(
                    timestep < args.echo_steps,
                    lambda: jax.debug.callback(record("jax_implementation_pull"), omega_in, timestep),
                    lambda: None,
                )
                return original_pull(stepper, f_0, f_1, bc_mask, missing_mask, omega_in, timestep)

            class EchoCollision:
                """Delegates to the stepper's collision operator after echoing the omega it receives."""

                def __call__(self, f: Any, feq: Any, rho: Any, u: Any, omega_in: Any) -> Any:
                    jax.debug.callback(record("collision_operator"), omega_in, jnp.int32(-1))
                    return original_collision(f, feq, rho, u, omega_in)

            stepper.jax_implementation_pull = echoed_pull
            stepper.collision = EchoCollision()
        elif backend == ComputeBackend.WARP and args.echo_steps > 0:
            original_launch = wp.launch

            def echoed_launch(kernel: Any, *launch_args: Any, **launch_kwargs: Any) -> Any:
                inputs = launch_kwargs.get("inputs")
                if kernel is stepper.warp_kernel and inputs is not None and len(echoes) < args.echo_steps:
                    echoes.append(
                        {"where": "warp_launch_inputs", "omega": float(inputs[4]), "timestep": int(inputs[5])}
                    )
                return original_launch(kernel, *launch_args, **launch_kwargs)

            wp.launch = echoed_launch

        f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
        lid_objects = [
            {"type": type(bc).__name__, "u": list(getattr(bc, "u", []) or []), "rho": getattr(bc, "rho", None)}
            for bc in stepper.boundary_conditions
        ]
        result["case"] = {
            "n": args.n,
            "reynolds": args.reynolds,
            "u_lid": args.u_lid,
            "characteristic_length_nodes": clength,
            "nu": nu,
            "omega": omega,
            "collision": "BGK",
            "precision_policy": "FP32FP32",
            "boundary_conditions": "HalfwayBounceBackBC walls, EquilibriumBC lid (top row without edges)",
            "residual_definition": "max(|u^n - u^(n-K)|) / (u_lid K), K = check_interval, all nodes, both components",
            "tolerance": args.tolerance,
            "check_interval": args.check_interval,
            "consecutive_checks": args.consecutive_checks,
            "min_steps": args.min_steps,
            "max_wall_s": args.max_wall_s,
        }
        result["boundary_conditions_in_stepper"] = lid_objects
        result["phases"]["setup_s"] = time.perf_counter() - t0

        def sync() -> None:
            if backend == ComputeBackend.WARP:
                wp.synchronize()
            else:
                float(jnp.sum(f_0[0]))

        c = np.asarray(velocity_set._c, dtype=np.float64) if hasattr(velocity_set, "_c") else np.asarray(velocity_set.c)

        def host_moments() -> tuple[Any, Any, Any]:
            f_host = f_0.numpy()[:, :, :, 0] if backend == ComputeBackend.WARP else np.asarray(f_0)
            f64 = f_host.astype(np.float64)
            rho = f64.sum(axis=0)
            return rho, np.tensordot(c[0], f64, axes=(0, 0)) / rho, np.tensordot(c[1], f64, axes=(0, 0)) / rho

        step = 0
        stepping_s = 0.0
        host_s = 0.0
        checks: list[dict[str, Any]] = []
        prev: tuple[Any, Any] | None = None
        below = 0
        stop_reason = "max_steps"
        converged = False
        loop_start = time.perf_counter()
        first_chunk_s = None
        while step < args.max_steps:
            if time.perf_counter() - loop_start > args.max_wall_s:
                stop_reason = "max_wall_s"
                break
            sync()
            t_chunk = time.perf_counter()
            for _ in range(args.check_interval):
                f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, omega, step)
                f_0, f_1 = f_1, f_0
                step += 1
            sync()
            chunk_s = time.perf_counter() - t_chunk
            if first_chunk_s is None:
                first_chunk_s = chunk_s  # includes JIT compilation and kernel build
            else:
                stepping_s += chunk_s
            t_host = time.perf_counter()
            rho, ux, uy = host_moments()
            if prev is None:
                residual = float("inf")
            else:
                change = max(float(np.max(np.abs(ux - prev[0]))), float(np.max(np.abs(uy - prev[1]))))
                residual = change / (args.u_lid * args.check_interval)
            prev = (ux, uy)
            column = ux[(args.n - 1) // 2, :] / args.u_lid
            checks.append(
                {
                    "step": step,
                    "residual": residual if np.isfinite(residual) else None,
                    "centreline_u_min_over_u_lid_nodes": float(column.min()),
                    "centreline_argmin_node": int(column.argmin()),
                    "elapsed_s": time.perf_counter() - loop_start,
                }
            )
            host_s += time.perf_counter() - t_host
            if not np.isfinite(ux).all():
                stop_reason = "non_finite"
                break
            below = below + 1 if residual < args.tolerance else 0
            if step >= args.min_steps and below >= args.consecutive_checks:
                converged = True
                stop_reason = "residual_below_tolerance"
                break
        cells = args.n * args.n
        timed_steps = step - args.check_interval
        result["phases"].update(
            {
                "first_chunk_incl_jit_s": first_chunk_s,
                "timed_steps": timed_steps,
                "stepping_s": stepping_s,
                "host_check_s": host_s,
                "mlups": cells * timed_steps / stepping_s / 1e6 if stepping_s > 0 else None,
                "total_steps": step,
                "loop_wall_s": time.perf_counter() - loop_start,
            }
        )
        result["convergence"] = {
            "converged": converged,
            "stop_reason": stop_reason,
            "final_residual": checks[-1]["residual"] if checks else None,
            "checks": checks,
        }

        rho, ux, uy = host_moments()
        column = ux[(args.n - 1) // 2, :] / args.u_lid
        speed = np.hypot(ux, uy) / args.u_lid
        boundary_speed = {
            "row_y_max": float(speed[:, -1].mean()),
            "row_y_min": float(speed[:, 0].mean()),
            "column_x_min": float(speed[0, :].mean()),
            "column_x_max": float(speed[-1, :].mean()),
        }
        echoed_omega = [e["omega"] for e in echoes]
        result["echo"] = {
            "enabled": args.echo_steps > 0,
            "entries": echoes,
            "omega_requested": omega,
            "omega_echoed_distinct": sorted(set(echoed_omega)),
            "reynolds_from_echoed_omega": [
                args.u_lid * clength / ((1.0 / w - 0.5) / 3.0) for w in sorted(set(echoed_omega))
            ],
            "lid_u_in_stepper": [bc["u"] for bc in lid_objects if bc["type"] == "EquilibriumBC"],
            "lid_row_mean_ux_over_u_lid": float(ux[1:-1, -1].mean() / args.u_lid),
        }
        result["fields"] = {
            "finite": bool(np.isfinite(ux).all() and np.isfinite(rho).all()),
            "mass_total": float(rho.sum()),
            "rho_min": float(rho.min()),
            "rho_max": float(rho.max()),
            "centreline_u_min_over_u_lid_nodes": float(column.min()),
            "centreline_argmin_node": int(column.argmin()),
            "field_axes": "array index order (x, y) as returned by the XLB grid; ux[(n - 1) // 2, :] is the centreline",
            "mean_speed_over_u_lid_on_boundary_lines": boundary_speed,
            "ux_over_u_lid_min": float(ux.min()) / args.u_lid,
            "ux_over_u_lid_max": float(ux.max()) / args.u_lid,
            "uy_over_u_lid_min": float(uy.min()) / args.u_lid,
            "uy_over_u_lid_max": float(uy.max()) / args.u_lid,
            "rho_argmin": [int(v) for v in np.unravel_index(int(rho.argmin()), rho.shape)],
            "rho_argmax": [int(v) for v in np.unravel_index(int(rho.argmax()), rho.shape)],
        }
        if args.fields_out:
            np.savez_compressed(args.fields_out, rho=rho, ux=ux, uy=uy)
            result["fields_file"] = args.fields_out
    except Exception as exc:
        fail("xlb_cavity", exc)

    result["finished_utc"] = utc_now()
    result["succeeded"] = not result["errors"] and bool(result.get("fields", {}).get("finite"))
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    summary = {k: result.get(k) for k in ("backend", "succeeded", "phases", "fields")}
    summary["convergence"] = {k: v for k, v in (result.get("convergence") or {}).items() if k != "checks"}
    print(json.dumps(summary, indent=2))
    for error in result["errors"]:
        print(error["traceback"], file=sys.stderr)
    return 0 if result["succeeded"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
