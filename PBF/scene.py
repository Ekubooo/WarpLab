"""Published stairs geometry and an explicit list of free rigid instances."""

from dataclasses import dataclass, field
import json
from pathlib import Path

import newton
import numpy as np
import warp as wp

from . import boundary_model
from .scene_data import RIGID_ASSETS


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
    RigidInstance("spot", "spot", 750., (2.85, 1.15, 1.15)),
)


@dataclass
class StairsAssets:
    root: Path
    static_boxes: np.ndarray
    bunny_hulls: tuple
    rigid_hulls: dict = field(default_factory=dict)


def resolve_rigids(scene, rigids=None):
    """Resolve a preset once; an explicit empty sequence disables all rigids."""
    if scene not in ("static", "stairs-rigids"):
        raise ValueError(f"Unknown PBF scene: {scene}")
    selected = tuple(rigids) if rigids is not None else (RIGIDS if scene == "stairs-rigids" else ())
    for instance in selected:
        if instance.asset not in RIGID_ASSETS:
            raise ValueError(f"Unsupported rigid asset: {instance.asset}")
    return selected


def load_rigid_assets(asset_dir=None, *, rigids=RIGIDS):
    """Check selected attachments and read collision data only when needed."""
    rigids = resolve_rigids("stairs-rigids", rigids)
    root = ASSET_DIR if asset_dir is None else Path(asset_dir)
    if not rigids:
        return StairsAssets(root, np.empty((0, 2, 3), dtype=np.float32), ())
    recipes = [("boundary/stairs_scene", dict(kind="stairs", version=1))]
    selected = tuple(dict.fromkeys(r.asset for r in rigids))
    recipes.extend((f"rigid/stairs_{key}", RIGID_ASSETS[key]) for key in selected)
    # Check the complete set before a volume-map cache can be updated.
    paths = [root / (name + suffix) for name, _ in recipes for suffix in (".obj", ".nvdb", ".json")]
    collision_path = root / "boundary/stairs_scene.collision.npz"
    mesh_keys = [key for key in selected if RIGID_ASSETS[key]["kind"] == "mesh"]
    collision_paths = [root / f"rigid/stairs_{key}.collision.npz" for key in mesh_keys]
    for path in (*paths, collision_path, *collision_paths):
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
    hulls = _load_collision_hulls(collision_path, metadata["boundary/stairs_scene"])
    rigid_hulls = {key: _load_collision_hulls(root / f"rigid/stairs_{key}.collision.npz",
                                            metadata[f"rigid/stairs_{key}"]) for key in mesh_keys}
    return StairsAssets(root, boxes, hulls, rigid_hulls)


def _load_collision_hulls(path, metadata):
    """Read a published convex attachment without importing offline producers."""
    from Sim_Ready.asset_io import file_digest

    if file_digest(path) != metadata["collision_sha256"]:
        raise ValueError(f"Collision digest differs: {path}")
    with np.load(path, allow_pickle=False) as saved:
        count = int(saved["count"])
        if not 1 <= count <= 32:
            raise ValueError(f"Invalid published convex-piece count: {path}")
        hulls = tuple((saved[f"vertices_{i}"].copy(), saved[f"faces_{i}"].copy()) for i in range(count))
    for vertices, faces in hulls:
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not 4 <= len(vertices) <= 64
                or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
                or not len(faces) or not np.issubdtype(faces.dtype, np.integer)
                or faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError(f"Invalid published convex geometry: {path}")
    return hulls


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

    # Share collision geometry, while Newton owns independent body mass and state.
    meshes = {key: tuple(newton.Mesh(np.asarray(vertices, dtype=np.float32),
                                    np.asarray(faces, dtype=np.int32).reshape(-1))
                         for vertices, faces in hulls)
              for key, hulls in assets.rigid_hulls.items()}
    body_ids = []
    for instance in rigids:
        body = builder.add_body(xform=wp.transform(instance.center, wp.quat_identity()), label=instance.name)
        cfg = builder.ShapeConfig(density=instance.density, mu=.5, restitution=0.)
        geometry = RIGID_ASSETS[instance.asset]
        if geometry["kind"] == "box":
            half = np.asarray(geometry["size"]) / 2
            builder.add_shape_box(body, hx=half[0], hy=half[1], hz=half[2],
                cfg=cfg, label=instance.name)
        elif geometry["kind"] == "sphere":
            builder.add_shape_sphere(body, radius=geometry["radius"], cfg=cfg, label=instance.name)
        elif geometry["kind"] == "mesh":
            for index, mesh in enumerate(meshes[instance.asset]):
                builder.add_shape_convex_hull(body, mesh=mesh, cfg=cfg,
                                             label=f"{instance.name}_hull_{index}")
        else:
            raise ValueError(f"Unsupported rigid geometry: {geometry['kind']}")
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
