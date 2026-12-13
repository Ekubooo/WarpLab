"""Orchestrate Nsight Systems (`nsys`) profiling across all 4 scales and all backends.

For each (scale, backend) pair:
  1. Runs `nsys profile --trace=cuda --capture-range=cudaProfilerApi` on `run_single_profile.py`
     (in non-graph mode by default for per-kernel attribution, or `--use-graph` if requested;
      note: CUDA Graphs also trace individual GPU kernels in nsys!).
  2. Extracts exact per-kernel GPU timings via `nsys stats --report cuda_gpu_kern_sum --format csv`
     and `cuda_gpu_mem_time_sum` (for memset overhead in `wp.HashGrid` / `builtin_scan`).
  3. Aggregates per-substep GPU time for:
       - Grid Build & Sort (all cell/count/scan/radix/scatter/offset kernels + grid memsets)
       - Particle Reorder (`by_cache_reordering*`)
       - Neighbor Cache (`cache_neighbors*`)
       - Total PBF Substep GPU time
  4. Writes structured JSON summary to `profiles/pbf_dlb/nsys_results.json`.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.pbf_dlb.scales import BACKENDS, DEFAULT_PROFILE_DIR, SCALES

SINGLE_RUNNER = Path(__file__).resolve().parent / "run_single_profile.py"


def _classify_kernel(name: str) -> str:
    low = name.lower()
    # Grid build & sort kernels (official wp.HashGrid + CUB Radix/Scan + all 4 GPU_DLB paths)
    sort_tokens = (
        "compute_cell_indices",
        "compute_cell_offsets",
        "deviceradixsort",
        "radixsort",
        "onesweep",
        "devicescan",
        "clear_grid_buffers",
        "compute_cell_and_count",
        "dlb_exclusive_scan",
        "scatter_sorted_points",
        "update_desc_v11",
        "_clear_u32_state_kernel",
        "_compute_cells_and_count_",
        "_dlb_scan_single_kernel",
        "_dlb_scan_warp_kernel",
        "_tile_dlb_exclusive_scan_kernel",
        "_scatter_sorted_points_kernel",
        "scaninitkernel",
        "scan_kernel",
        "device_scan",
        "cub::",
        "thrust::",
    )
    if any(tok in low for tok in sort_tokens):
        return "sort_grid"
    if "by_cache_reordering" in low:
        return "reorder"
    if "cache_neighbors" in low:
        return "cache_neighbors"
    return "solver_other"


def _parse_nsys_csv(stdout: str) -> list[dict]:
    lines = stdout.splitlines()
    header_idx = None
    for i, line in enumerate(lines):
        if "Total Time (ns)" in line and "," in line:
            header_idx = i
            break
    if header_idx is None:
        return []
    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    return list(reader)


def _extract_nsys_stats(rep_path: Path, total_substeps: int) -> dict:
    kern_proc = subprocess.run(
        ["nsys", "stats", "--force-export=true", "--report", "cuda_gpu_kern_sum", "--format", "csv", str(rep_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if kern_proc.returncode != 0:
        raise RuntimeError(f"nsys stats cuda_gpu_kern_sum failed for {rep_path}:\n{kern_proc.stderr}")

    mem_proc = subprocess.run(
        ["nsys", "stats", "--report", "cuda_gpu_mem_time_sum", "--format", "csv", str(rep_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    kern_rows = _parse_nsys_csv(kern_proc.stdout)
    mem_rows = _parse_nsys_csv(mem_proc.stdout) if mem_proc.returncode == 0 else []

    buckets_ns = {
        "sort_grid": 0.0,
        "reorder": 0.0,
        "cache_neighbors": 0.0,
        "solver_other": 0.0,
    }
    sort_kernels = []
    all_kernels_ns = 0.0

    for row in kern_rows:
        name = row.get("Name", "")
        total_ns = float(row.get("Total Time (ns)", 0) or 0)
        instances = int(row.get("Instances", 0) or 0)
        cat = _classify_kernel(name)
        buckets_ns[cat] += total_ns
        all_kernels_ns += total_ns
        if cat == "sort_grid":
            sort_kernels.append(
                {
                    "name": name,
                    "instances": instances,
                    "total_ms": total_ns / 1e6,
                    "per_substep_us": (total_ns / total_substeps) / 1e3,
                }
            )

    memset_ns = 0.0
    memcpy_d2d_ns = 0.0
    for row in mem_rows:
        op = row.get("Operation", "")
        total_ns = float(row.get("Total Time (ns)", 0) or 0)
        if "memset" in op.lower():
            memset_ns += total_ns
        elif "device-to-device" in op.lower():
            memcpy_d2d_ns += total_ns

    # Grid memset + D2D copies inside grid.build (wp.HashGrid memsets cell_starts/ends,
    # builtin_scan zeroes counts & copies cell_starts->cell_ends) belong to sort_grid build cost.
    sort_total_ns = buckets_ns["sort_grid"] + memset_ns + memcpy_d2d_ns
    total_gpu_ns = all_kernels_ns + memset_ns + memcpy_d2d_ns

    return {
        "sort_kernels_only_us": (buckets_ns["sort_grid"] / total_substeps) / 1e3,
        "sort_memops_us": ((memset_ns + memcpy_d2d_ns) / total_substeps) / 1e3,
        "sort_grid_total_us": (sort_total_ns / total_substeps) / 1e3,
        "reorder_us": (buckets_ns["reorder"] / total_substeps) / 1e3,
        "cache_neighbors_us": (buckets_ns["cache_neighbors"] / total_substeps) / 1e3,
        "solver_other_us": (buckets_ns["solver_other"] / total_substeps) / 1e3,
        "total_gpu_substep_us": (total_gpu_ns / total_substeps) / 1e3,
        "sort_kernel_breakdown": sort_kernels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", nargs="+", default=list(SCALES.keys()))
    parser.add_argument("--backends", nargs="+", default=list(BACKENDS))
    parser.add_argument("--warmup-frames", type=int, default=2)
    parser.add_argument("--profile-frames", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PROFILE_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_results = []

    for scale in args.scales:
        print(f"\n==================== Scale: {scale} ({SCALES[scale]['label']}) ====================")
        for backend in args.backends:
            rep_base = args.out_dir / f"{scale}__{backend}"
            rep_file = args.out_dir / f"{scale}__{backend}.nsys-rep"
            meta_file = args.out_dir / f"{scale}__{backend}.meta.json"
            if meta_file.exists():
                meta_file.unlink()

            cmd = [
                "nsys",
                "profile",
                "--force-overwrite=true",
                "--trace=cuda",
                "--cuda-graph-trace=node",
                "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop",
                "-o",
                str(rep_base),
                sys.executable,
                str(SINGLE_RUNNER),
                "--scale",
                scale,
                "--backend",
                backend,
                "--warmup-frames",
                str(args.warmup_frames),
                "--profile-frames",
                str(args.profile_frames),
                "--meta-out",
                str(meta_file),
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"nsys profile failed for ({scale}, {backend}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )

            if not meta_file.exists():
                raise RuntimeError(f"Missing meta JSON {meta_file} for ({scale}, {backend}):\n{proc.stdout}\n{proc.stderr}")
            payload = json.loads(meta_file.read_text(encoding="utf-8"))

            nsys_stats = _extract_nsys_stats(rep_file, payload["total_substeps"])
            entry = {**payload, "nsys": nsys_stats, "nsys_rep": str(rep_file.relative_to(REPO_ROOT))}
            all_results.append(entry)

            print(
                f"  {backend:<20s} | n={payload['num_particles']:>7d} | cells={payload['num_cells']:>7d} | "
                f"sort_grid={nsys_stats['sort_grid_total_us']:7.1f} us "
                f"(kern={nsys_stats['sort_kernels_only_us']:6.1f} + mem={nsys_stats['sort_memops_us']:5.1f}) | "
                f"reorder={nsys_stats['reorder_us']:6.1f} us | "
                f"nb_cache={nsys_stats['cache_neighbors_us']:7.1f} us | "
                f"substep_ev={payload['substep_median_ms']*1000:8.1f} us"
            )

    summary_path = args.out_dir / "nsys_results.json"
    summary_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved structured nsys summary to {summary_path}")


if __name__ == "__main__":
    main()
