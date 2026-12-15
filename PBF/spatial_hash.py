"""Spatial hash lifecycle, particle cache reordering, and neighbor caching for PBF.

Owns spatial hash backend selection and device resources independently of PBF
physics kernels and scene scheduling. Switching backends only requires changing
`SPATIAL_HASH_BACKEND` below or passing `grid_backend=...` to `Simulation`/`PBF`.
"""

from __future__ import annotations

from pathlib import Path
import sys

import warp as wp

if __package__:
    from . import pbf_helper as fn
else:
    from PBF import pbf_helper as fn

wp.set_module_options({"enable_backward": False})


# =============================================================================
# 1. Backend selection
# =============================================================================

# Default spatial hash backend for PBF. Supported values:
#   "warp"               - Official wp.HashGrid (CUB 32-bit Radix Sort)
#   "cuda_dll_warp"      - Path 1: Standalone CUDA C++ DLL (warp-parallel DLB)
#   "cuda_dll_single"    - Path 1: Standalone CUDA C++ DLL (single-thread DLB)
#   "func_native_warp"   - Path 2: @wp.func_native CUDA (warp-parallel DLB)
#   "func_native_single" - Path 2: @wp.func_native CUDA (single-thread DLB)
#   "tile_dlb"           - Path 3: Pure Warp DSL Tile DLB
#   "builtin_scan"       - Path 4: Pure Warp DSL + wp.utils.array_scan (CUB DLB)

#SPATIAL_HASH_BACKEND = "warp"
SPATIAL_HASH_BACKEND = "builtin_scan"

NATIVE_ABI_BACKENDS = ("warp", "cuda_dll_warp", "cuda_dll_single")
CUSTOM_GRID_BACKENDS = ("func_native_warp", "func_native_single", "tile_dlb", "builtin_scan")
VALID_BACKENDS = NATIVE_ABI_BACKENDS + CUSTOM_GRID_BACKENDS


def _import_gpu_dlb():
    submodule_root = str(Path(__file__).resolve().parents[1] / "GPU_DLB")
    if submodule_root not in sys.path:
        sys.path.insert(0, submodule_root)
    import gpu_dlb
    return gpu_dlb


_gpu_dlb = _import_gpu_dlb()
_CustomHashGridData = _gpu_dlb.CustomHashGridData
_custom_hash_grid_index_coord = _gpu_dlb.custom_hash_grid_index_coord


# =============================================================================
# 2. Device helpers and kernels
# =============================================================================

@wp.func_native("return query.cell_index - 1;")
def sorted_index(query: wp.HashGridQuery) -> int:
    """Read the sorted slot immediately after a successful hash_grid_query_next.

    Warp increments its internal cell_index when yielding the input point index.
    Used by official wp.HashGrid and Path 1 (native ABI) backends.
    """
    ...


@wp.kernel
def by_cache_reordering(
    pos: wp.array(dtype=wp.vec3),
    pre_Pos: wp.array(dtype=wp.vec3),
    pos_temp: wp.array(dtype=wp.vec3),
    pPos_temp: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    ori_index = wp.hash_grid_point_id(GRID_id, tid)
    pos_temp[tid] = pos[ori_index]
    pPos_temp[tid] = pre_Pos[ori_index]


@wp.kernel
def by_cache_reordering_custom(
    pos: wp.array(dtype=wp.vec3),
    pre_Pos: wp.array(dtype=wp.vec3),
    point_ids: wp.array(dtype=wp.int32),
    pos_temp: wp.array(dtype=wp.vec3),
    pPos_temp: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    ori_index = point_ids[tid]
    pos_temp[tid] = pos[ori_index]
    pPos_temp[tid] = pre_Pos[ori_index]


@wp.kernel
def cache_neighbors(
    pos: wp.array(dtype=wp.vec3),
    NCache: fn.NeighborCache,
):
    i = wp.tid()
    currPos = pos[i]
    fluid_count = wp.int(0)
    cap = NCache.CacheBuffer.shape[0]
    R2 = fn.Smoothing_Radius * fn.Smoothing_Radius
    query = wp.hash_grid_query(GRID_id, currPos, fn.Smoothing_Radius)
    loop_index = int(0)

    while wp.hash_grid_query_next(query, loop_index):
        j = sorted_index(query)
        if wp.length_sq(currPos - pos[j]) < R2:
            if fluid_count < cap:
                NCache.CacheBuffer[fluid_count, i] = j
            fluid_count += 1

    NCache.NeighborCount[i] = wp.min(fluid_count, cap)


@wp.kernel
def cache_neighbors_custom(
    pos: wp.array(dtype=wp.vec3),
    grid: _CustomHashGridData,
    NCache: fn.NeighborCache,
):
    i = wp.tid()
    currPos = pos[i]
    fluid_count = wp.int(0)
    cap = NCache.CacheBuffer.shape[0]
    R = fn.Smoothing_Radius
    R2 = R * R
    inv_w = grid.cell_width_inv

    x_start = int(wp.floor((currPos[0] - R) * inv_w))
    y_start = int(wp.floor((currPos[1] - R) * inv_w))
    z_start = int(wp.floor((currPos[2] - R) * inv_w))

    x_end = wp.min(int(wp.floor((currPos[0] + R) * inv_w)), x_start + grid.dim_x - 1)
    y_end = wp.min(int(wp.floor((currPos[1] + R) * inv_w)), y_start + grid.dim_y - 1)
    z_end = wp.min(int(wp.floor((currPos[2] + R) * inv_w)), z_start + grid.dim_z - 1)

    for gz in range(z_start, z_end + 1):
        for gy in range(y_start, y_end + 1):
            for gx in range(x_start, x_end + 1):
                cell = _custom_hash_grid_index_coord(grid.dim_x, grid.dim_y, grid.dim_z, gx, gy, gz)
                start = grid.cell_starts[cell]
                end = grid.cell_ends[cell]
                for slot in range(start, end):
                    if wp.length_sq(currPos - pos[slot]) < R2:
                        if fluid_count < cap:
                            NCache.CacheBuffer[fluid_count, i] = slot
                        fluid_count += 1

    NCache.NeighborCount[i] = wp.min(fluid_count, cap)


# =============================================================================
# 3. Unified SpatialHash facade
# =============================================================================

class SpatialHash:
    """Uniform spatial hash facade hiding backend differences from PBF."""

    def __init__(self, dims, smoothing_radius, *, backend=None, device=None):
        chosen = SPATIAL_HASH_BACKEND if backend is None else backend
        if chosen not in VALID_BACKENDS:
            raise ValueError(f"Unsupported spatial hash backend {chosen!r}; expected one of {VALID_BACKENDS}")

        self.dims = tuple(int(d) for d in dims)
        self.smoothing_radius = float(smoothing_radius)
        self.backend = chosen
        self.uses_custom_grid = chosen in CUSTOM_GRID_BACKENDS
        self.device = wp.get_device(device)

        global GRID_id
        with wp.ScopedDevice(self.device):
            if chosen == "warp":
                self.grid = wp.HashGrid(*self.dims)
                GRID_id = wp.constant(wp.uint64(self.grid.id))
            elif chosen in ("cuda_dll_warp", "cuda_dll_single"):
                self.grid = _gpu_dlb.create_hash_grid(*self.dims, backend=chosen, device=self.device)
                GRID_id = wp.constant(wp.uint64(self.grid.id))
            else:
                self.grid = _gpu_dlb.create_hash_grid(*self.dims, backend=chosen, device=self.device)
                GRID_id = wp.constant(wp.uint64(0))

    def reserve(self, num_points: int) -> None:
        self.grid.reserve(int(num_points))

    def warmup(self, device, num_points: int) -> None:
        """Pre-compile active spatial hash modules and reserve buffers before graph capture."""
        wp.load_module(module=__name__, device=device)
        if self.uses_custom_grid:
            wp.load_module(module="gpu_dlb.hash_grid_base", device=device)
            if self.backend in ("func_native_warp", "func_native_single"):
                wp.load_module(module="gpu_dlb.path2_func_native", device=device)
            elif self.backend == "tile_dlb":
                wp.load_module(module="gpu_dlb.path3_tile_dlb", device=device)
        self.reserve(num_points)

    def build(self, pre_pos, radius=None) -> None:
        self.grid.build(pre_pos, self.smoothing_radius if radius is None else float(radius))

    def reorder(self, pre_pos, pos_in, pos_out, temp_pre_pos):
        """Gather particle positions into grid-sorted cache order and return swapped (pre_pos, temp)."""
        n = pre_pos.shape[0]
        if self.uses_custom_grid:
            wp.launch(
                kernel=by_cache_reordering_custom,
                dim=n,
                inputs=[pos_in, pre_pos, self.grid.point_ids],
                outputs=[pos_out, temp_pre_pos],
            )
        else:
            wp.launch(
                kernel=by_cache_reordering,
                dim=n,
                inputs=[pos_in, pre_pos],
                outputs=[pos_out, temp_pre_pos],
            )
        return temp_pre_pos, pre_pos

    def build_and_reorder(self, pre_pos, pos_in, pos_out, temp_pre_pos, radius=None):
        """Build the spatial hash on `pre_pos` and reorder particle buffers in one call."""
        self.build(pre_pos, radius=radius)
        return self.reorder(pre_pos, pos_in, pos_out, temp_pre_pos)

    def cache_neighbors(self, pre_pos, neighbor_cache) -> None:
        """Populate `neighbor_cache` with sorted-order neighbor indices."""
        n = pre_pos.shape[0]
        if self.uses_custom_grid:
            wp.launch(
                kernel=cache_neighbors_custom,
                dim=n,
                inputs=[pre_pos, self.grid.data],
                outputs=[neighbor_cache],
            )
        else:
            wp.launch(
                kernel=cache_neighbors,
                dim=n,
                inputs=[pre_pos],
                outputs=[neighbor_cache],
            )
