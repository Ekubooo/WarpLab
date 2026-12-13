"""Scale definitions and backend catalog for PBF + GPU_DLB profiling.

Scales are controlled purely by adjusting `particle_radius` on top of
`PBF/config/default_para.json` (1.5m x 1.5m x 1.5m fluid block):
  - default_0.0125 : r = 0.0125 ->  59^3 =   205,379 particles (project default)
  - r_0.01         : r = 0.0100 ->  74^3 =   405,224 particles
  - n_500k         : r = 0.0093 ->  80^3 =   512,000 particles (~500k)
  - n_1000k        : r = 0.0074 -> 100^3 = 1,000,000 particles (1M)
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PBF.config_io import CONFIG_DIR, DEFAULT_CONFIG_NAME, load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE_DIR = REPO_ROOT / "profiles" / "pbf_dlb"

SCALES = {
    "default_0.0125": {
        "label": "默认半径 0.0125 (~20.5万粒子)",
        "particle_radius": 0.0125,
    },
    "r_0.01": {
        "label": "半径 0.01 (~40.5万粒子)",
        "particle_radius": 0.01,
    },
    "n_500k": {
        "label": "约 50 万粒子 (r=0.0093, 51.2万)",
        "particle_radius": 0.0093,
    },
    "n_1000k": {
        "label": "约 100 万粒子 (r=0.0074, 100.0万)",
        "particle_radius": 0.0074,
    },
}

BACKENDS = (
    "warp",
    "cuda_dll_warp",
    "cuda_dll_single",
    "func_native_warp",
    "func_native_single",
    "tile_dlb",
    "builtin_scan",
)


def build_config_for_scale(scale_name: str):
    if scale_name not in SCALES:
        raise ValueError(f"Unknown scale {scale_name!r}; expected one of {tuple(SCALES)}")
    base = load_config(CONFIG_DIR / DEFAULT_CONFIG_NAME)
    return replace(base, particle_radius=SCALES[scale_name]["particle_radius"])
