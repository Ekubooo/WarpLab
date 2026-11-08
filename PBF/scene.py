"""Published stairs geometry and an explicit list of free rigid instances."""

from dataclasses import dataclass
import json
from pathlib import Path

import newton
import numpy as np
import warp as wp

from . import boundary_model
from .scene_data import BOX_SIZE, SPHERE_RADIUS, SPHERE_SUBDIVISIONS


ASSET_DIR = Path(__file__).resolve().parent / "Assets"


@dataclass(frozen=True)
class RigidInstance:
    name: str
    asset: str
    density: float
    center: tuple[float, float, float]


RIGIDS = (
    RigidInstance("box_a", "box", 500., (2.10, 1.15, .55)),
    RigidInstance("box_b", "box", 1200., (2.45, 1.50, .55)),
    RigidInstance("sphere", "sphere", 750., (2.45, 1.15, 1.02)),
)


@dataclass
class StairsAssets:
    root: Path
    static_boxes: np.ndarray
    bunny_hulls: tuple


def resolve_rigids(scene, rigids=None):
    """Resolve a preset once; an explicit empty sequence disables all rigids."""
    if scene not in ("static", "stairs-rigids"):
        raise ValueError(f"Unknown PBF scene: {scene}")
    selected = tuple(rigids) if rigids is not None else (RIGIDS if scene == "stairs-rigids" else ())
    for instance in selected:
        if instance.asset not in ("box", "sphere"):
            raise ValueError(f"Unsupported rigid asset: {instance.asset}")
    return selected


def load_rigid_assets(asset_dir=None, *, rigids=RIGIDS):
    """Check selected attachments and read collision data only when needed."""
    rigids = resolve_rigids("stairs-rigids", rigids)
    root = ASSET_DIR if asset_dir is None else Path(asset_dir)
    if not rigids:
        return StairsAssets(root, np.empty((0, 2, 3), dtype=np.float32), ())
    geometry = dict(box=dict(kind="box", size=[BOX_SIZE] * 3),
                    sphere=dict(kind="sphere", radius=SPHERE_RADIUS, subdivisions=SPHERE_SUBDIVISIONS))
    recipes = [("boundary/stairs_scene", dict(kind="stairs", version=1))]
    recipes.extend((f"rigid/stairs_{kind}", geometry[kind]) for kind in dict.fromkeys(r.asset for r in rigids))
    # Check the complete set before a volume-map cache can be updated.
    paths = [root / (name + suffix) for name, _ in recipes for suffix in (".obj", ".nvdb", ".json")]
    collision_path = root / "boundary/stairs_scene.collision.npz"
    for path in (*paths, collision_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing published stairs-rigids asset: {path}. "
                                    "Prepare assets offline with Sim_Ready; see Sim_Ready/README.md.")
    metadata = {}
    for name, geometry in recipes:
        data = json.loads((root / (name + ".json")).read_text(encoding="utf-8"))
        if data["version"] != 1 or data["geometry"] != geometry or data["local_frame"] != "asset":
            raise ValueError(f"Published geometry or coordinate frame does not match {name}")
        metadata[name] = data
    boxes = np.asarray(metadata["boundary/stairs_scene"]["static_boxes"], dtype=np.float32)
    if boxes.shape != (24, 2, 3):
        raise ValueError("Published stairs collision must contain 24 aligned boxes")
    with np.load(collision_path, allow_pickle=False) as saved:
        count = int(saved["count"])
        if not 1 <= count <= 32:
            raise ValueError("Invalid published bunny convex-piece count")
        hulls = tuple((saved[f"vertices_{i}"].copy(), saved[f"faces_{i}"].copy()) for i in range(count))
    return StairsAssets(root, boxes, hulls)


def add_rigid_scene(builder, assets, *, rigids=RIGIDS):
    """Create world collision, then ordered bodies with shape-derived inertia."""
    rigids = resolve_rigids("stairs-rigids", rigids)
    if not rigids:
        return []
    static_cfg = builder.ShapeConfig(density=0., mu=.5, restitution=0.)
    for i, (center, half) in enumerate(assets.static_boxes):
        builder.add_shape_box(-1, xform=wp.transform(center, wp.quat_identity()),
            hx=half[0], hy=half[1], hz=half[2], cfg=static_cfg, label=f"stairs_solid_{i}")
    for i, (vertices, faces) in enumerate(assets.bunny_hulls):
        mesh = newton.Mesh(np.asarray(vertices, dtype=np.float32),
            np.asarray(faces, dtype=np.int32).reshape(-1), compute_inertia=False)
        builder.add_shape_convex_hull(-1, mesh=mesh, cfg=static_cfg, label=f"static_bunny_{i}")

    body_ids = []
    for instance in rigids:
        body = builder.add_body(xform=wp.transform(instance.center, wp.quat_identity()), label=instance.name)
        cfg = builder.ShapeConfig(density=instance.density, mu=.5, restitution=0.)
        if instance.asset == "box":
            builder.add_shape_box(body, hx=BOX_SIZE / 2, hy=BOX_SIZE / 2, hz=BOX_SIZE / 2,
                cfg=cfg, label=instance.name)
        else:
            builder.add_shape_sphere(body, radius=SPHERE_RADIUS, cfg=cfg, label=instance.name)
        body_ids.append(body)
    return body_ids


def load_rigid_boundaries(assets, support_radius, device, *, rigids=RIGIDS):
    """Prepare the static path and ordered rigid paths for the shared loader."""
    rigids = resolve_rigids("stairs-rigids", rigids)
    return boundary_model.load_boundaries(
        assets.root / "boundary/stairs_scene.nvdb",
        [assets.root / f"rigid/stairs_{instance.asset}.nvdb" for instance in rigids],
        boundary_model.BoundaryLoadOptions(support_radius, device=device),
    )


def load_render_meshes(boundaries):
    """Published meshes in instance order; repeated assets share host geometry."""
    return [boundaries.mesh_data(instance.asset_id) for instance in boundaries.instances]
