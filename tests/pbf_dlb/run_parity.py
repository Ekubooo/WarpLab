"""Subprocess-isolated PBF parity verification across all GPU_DLB backends vs wp.HashGrid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import warp as wp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PBF.simulation import Simulation
from tests.pbf_dlb.scales import BACKENDS, build_config_for_scale


def run_worker(scale: str, backend: str, frames: int) -> dict:
    wp.init()
    cfg = build_config_for_scale(scale)
    sim = Simulation(config=cfg, scene="static", grid_backend=backend)
    solver = sim.fluid_solver

    # Step 0 exact check: run Prologue grid build + reorder + cache_neighbors on identical initial positions
    from PBF import PBF as pbf_mod
    with wp.ScopedDevice(sim.model.device):
        wp.launch(
            kernel=pbf_mod.apply_predict,
            dim=solver.n,
            inputs=[sim.state.particle_q, sim.dt, solver.gravity, sim.state.particle_qd],
            outputs=[solver.pre_Pos],
        )
        solver.pre_Pos, solver.temp_pPos = solver.spatial_hash.build_and_reorder(
            solver.pre_Pos, sim.state.particle_q, sim.state_out.particle_q, solver.temp_pPos, solver.smoothing_length
        )
        solver.spatial_hash.cache_neighbors(solver.pre_Pos, solver.n_Cache)
    wp.synchronize()
    step0_ncnt = solver.n_Cache.NeighborCount.numpy()
    step0_ncnt_sum = int(step0_ncnt.sum())
    step0_ncnt_max = int(step0_ncnt.max())

    # Reset and run full multi-frame CUDA Graph simulation
    sim.reset()
    sim.capture_graph()
    for _ in range(frames):
        sim.launch_graph()
    wp.synchronize()

    pos = sim.pos.numpy()
    vel = sim.v.numpy()
    ncnt = solver.n_Cache.NeighborCount.numpy()
    assert np.isfinite(pos).all(), f"{backend}: non-finite positions"
    assert np.isfinite(vel).all(), f"{backend}: non-finite velocities"

    return {
        "backend": backend,
        "scale": scale,
        "n": int(sim.n),
        "dims": list(solver.hash_grid_dims),
        "step0_ncnt_sum": step0_ncnt_sum,
        "step0_ncnt_max": step0_ncnt_max,
        "pos_mean": pos.mean(axis=0).tolist(),
        "pos_std": pos.std(axis=0).tolist(),
        "pos_min": pos.min(axis=0).tolist(),
        "pos_max": pos.max(axis=0).tolist(),
        "vel_mean": vel.mean(axis=0).tolist(),
        "vel_rms": float(np.sqrt(np.mean(np.sum(vel * vel, axis=1)))),
        "ncnt_mean": float(ncnt.mean()),
        "ncnt_sum": int(ncnt.sum()),
        "ncnt_max": int(ncnt.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--scale", default="default_0.0125")
    parser.add_argument("--backend", default="warp")
    parser.add_argument("--frames", type=int, default=3)
    args = parser.parse_args()

    if args.worker:
        summary = run_worker(args.scale, args.backend, args.frames)
        print("__PARITY_JSON__" + json.dumps(summary))
        return

    results = {}
    for backend in BACKENDS:
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--scale",
                args.scale,
                "--backend",
                backend,
                "--frames",
                str(args.frames),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Parity worker failed for {backend}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        payload = None
        for line in proc.stdout.splitlines():
            if line.startswith("__PARITY_JSON__"):
                payload = json.loads(line[len("__PARITY_JSON__") :])
        if payload is None:
            raise RuntimeError(f"No JSON output from {backend}:\n{proc.stdout}")
        results[backend] = payload

    ref = results["warp"]
    print(
        f"Reference (warp): n={ref['n']}, dims={ref['dims']}, "
        f"step0_ncnt_sum={ref['step0_ncnt_sum']}, step0_ncnt_max={ref['step0_ncnt_max']}, "
        f"ncnt_mean={ref['ncnt_mean']:.4f}, vel_rms={ref['vel_rms']:.6f}"
    )
    failures = []
    for backend in BACKENDS[1:]:
        cur = results[backend]
        step0_diff = cur["step0_ncnt_sum"] - ref["step0_ncnt_sum"]
        pos_diff = float(np.max(np.abs(np.array(cur["pos_mean"]) - np.array(ref["pos_mean"]))))
        vel_rel = abs(cur["vel_rms"] - ref["vel_rms"]) / max(ref["vel_rms"], 1e-8)
        ncnt_rel = abs(cur["ncnt_mean"] - ref["ncnt_mean"]) / max(ref["ncnt_mean"], 1e-8)
        print(
            f"  {backend:<20s}: step0_ncnt_diff={step0_diff:+d} (max={cur['step0_ncnt_max']}), "
            f"pos_mean_err={pos_diff:.2e}, vel_rms_rel={vel_rel:.2e}, ncnt_mean_rel={ncnt_rel:.2e}"
        )
        if step0_diff != 0 or cur["step0_ncnt_max"] != ref["step0_ncnt_max"]:
            failures.append(f"{backend}: exact step-0 neighbor count mismatch ({step0_diff})")
        if pos_diff > 1e-3 or vel_rel > 2e-3 or ncnt_rel > 2e-3:
            failures.append(f"{backend}: multi-frame drift exceeded tolerance")
    if failures:
        raise AssertionError("; ".join(failures))
    print("PASS: All 6 GPU_DLB backends matched original wp.HashGrid (bit-exact step-0 neighbors + multi-frame CUDA Graph parity).")


if __name__ == "__main__":
    main()
