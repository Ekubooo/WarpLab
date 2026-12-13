"""Single-process PBF runner for Nsight Systems (`nsys profile --capture-range=cudaProfilerApi`).

Runs warm-up outside the CUDA profiler range so `nsys` captures only steady-state
PBF substeps (CUDA Graph captured + launched), excluding Python startup and JIT compile.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import sys

import numpy as np
import warp as wp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PBF.simulation import Simulation
from tests.pbf_dlb.scales import build_config_for_scale


def _get_cuda_profiler_funcs():
    nvcuda = ctypes.WinDLL("nvcuda.dll")
    start_fn = nvcuda.cuProfilerStart
    start_fn.restype = ctypes.c_int
    stop_fn = nvcuda.cuProfilerStop
    stop_fn.restype = ctypes.c_int
    return start_fn, stop_fn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--warmup-frames", type=int, default=2)
    parser.add_argument("--profile-frames", type=int, default=10)
    parser.add_argument("--meta-out", type=Path, default=None)
    parser.add_argument("--use-graph", action="store_true", default=True)
    parser.add_argument("--no-graph", dest="use_graph", action="store_false")
    args = parser.parse_args()

    wp.init()
    cfg = build_config_for_scale(args.scale)
    sim = Simulation(config=cfg, scene="static", grid_backend=args.backend)

    if args.use_graph:
        sim.capture_graph()
        step_fn = sim.launch_graph
    else:
        step_fn = sim.step

    # Warm-up (excluded from nsys capture range)
    for _ in range(args.warmup_frames):
        step_fn()
    wp.synchronize()

    ev_start = wp.Event(enable_timing=True)
    ev_end = wp.Event(enable_timing=True)
    frame_times_ms = []

    cu_prof_start, cu_prof_stop = _get_cuda_profiler_funcs()
    cu_prof_start()
    for _ in range(args.profile_frames):
        wp.record_event(ev_start)
        step_fn()
        wp.record_event(ev_end)
        wp.synchronize_event(ev_end)
        frame_times_ms.append(float(wp.get_event_elapsed_time(ev_start, ev_end)))
    wp.synchronize()
    cu_prof_stop()

    substeps_per_frame = int(sim.substep)
    total_substeps = args.profile_frames * substeps_per_frame
    median_frame_ms = float(np.median(frame_times_ms))
    mean_frame_ms = float(np.mean(frame_times_ms))

    payload = {
        "scale": args.scale,
        "backend": args.backend,
        "particle_radius": float(cfg.particle_radius),
        "num_particles": int(sim.n),
        "hash_grid_dims": list(sim.fluid_solver.hash_grid_dims),
        "num_cells": int(np.prod(sim.fluid_solver.hash_grid_dims)),
        "substeps_per_frame": substeps_per_frame,
        "profile_frames": args.profile_frames,
        "total_substeps": total_substeps,
        "use_graph": bool(args.use_graph),
        "frame_median_ms": median_frame_ms,
        "frame_mean_ms": mean_frame_ms,
        "substep_median_ms": median_frame_ms / substeps_per_frame,
        "substep_mean_ms": mean_frame_ms / substeps_per_frame,
        "frame_times_ms": frame_times_ms,
    }
    if args.meta_out is not None:
        args.meta_out.parent.mkdir(parents=True, exist_ok=True)
        args.meta_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("__PROFILE_JSON__" + json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
