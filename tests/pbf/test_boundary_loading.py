"""Explicit boundary selection, preflight and shared-asset instance ordering."""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PBF import boundary_model as boundary, scene


ROOT = Path(__file__).resolve().parents[2]


class BoundaryLoadingTests(unittest.TestCase):
    def test_empty_single_and_repeated_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            static, box, sphere = [root / name for name in ("room.nvdb", "box.nvdb", "sphere.nvdb")]
            for path in (static, box, sphere):
                path.touch()
                path.with_suffix(".obj").touch()
            device = SimpleNamespace(is_cuda=True)
            for dynamic, ids in (([], [0]), ([box], [0, 1]),
                                 ([sphere, box, root / "unused/../sphere.nvdb"], [0, 1, 2, 1])):
                with self.subTest(dynamic=dynamic), \
                        patch.object(boundary.wp, "get_device", return_value=device), \
                        patch.object(boundary, "_load_boundary_volumes", return_value=(object(), object())) as load, \
                        patch.object(boundary, "BoundarySystem") as system, \
                        patch.object(Path, "iterdir", side_effect=AssertionError("Directory discovery is forbidden")):
                    result = boundary.load_boundaries(static, dynamic, boundary.BoundaryLoadOptions(.05))
                    self.assertIs(result, system.return_value)
                    assets, instances, selected_device = system.call_args.args
                    self.assertIs(selected_device, device)
                    self.assertEqual(load.call_count, len(set(ids)))
                    self.assertEqual([item.asset_id for item in instances], ids)
                    self.assertEqual([item.rigid_id for item in instances], list(range(-1, len(dynamic))))
                    self.assertEqual([item.sdf_path for item in assets],
                                     list(dict.fromkeys(path.resolve() for path in (static, *dynamic))))

    def test_missing_selected_attachment_fails_before_volume_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            static, dynamic = [Path(directory) / name for name in ("room.nvdb", "box.nvdb")]
            static.touch()
            static.with_suffix(".obj").touch()
            for missing in (".obj", ".nvdb"):
                for suffix in (".obj", ".nvdb"):
                    path = dynamic.with_suffix(suffix)
                    if suffix == missing:
                        path.unlink(missing_ok=True)
                    else:
                        path.touch()
                with self.subTest(missing=missing), \
                        patch.object(boundary, "_load_boundary_volumes") as load:
                    with self.assertRaises(FileNotFoundError):
                        boundary.load_boundaries(static, [dynamic], boundary.BoundaryLoadOptions(.05))
                    load.assert_not_called()

    def test_presets_explicit_empty_and_sequence_snapshot(self):
        self.assertEqual(scene.resolve_rigids("static"), ())
        self.assertEqual(scene.resolve_rigids("stairs-rigids"), scene.RIGIDS)
        self.assertEqual(scene.resolve_rigids("stairs-rigids", []), ())
        source = [scene.RIGIDS[2], scene.RIGIDS[0]]
        selected = scene.resolve_rigids("static", source)
        source.clear()
        self.assertEqual(selected, (scene.RIGIDS[2], scene.RIGIDS[0]))
        with self.assertRaisesRegex(ValueError, "Unsupported rigid asset"):
            scene.load_rigid_assets(rigids=[replace(scene.RIGIDS[0], asset="unknown")])

    def test_scene_checks_only_selected_rigid_attachments(self):
        import shutil

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("boundary/stairs_scene", "rigid/stairs_box"):
                for suffix in (".obj", ".nvdb", ".json"):
                    destination = root / (name + suffix)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(scene.ASSET_DIR / (name + suffix), destination)
            collision = "boundary/stairs_scene.collision.npz"
            shutil.copy2(scene.ASSET_DIR / collision, root / collision)
            # No sphere files exist, but a box-only request is complete.
            scene.load_rigid_assets(root, rigids=[scene.RIGIDS[0]])
            with self.assertRaises(FileNotFoundError):
                scene.load_rigid_assets(root, rigids=[scene.RIGIDS[2]])

    def test_solver_binds_the_static_instance_asset(self):
        from PBF import PBF as kernels

        static = SimpleNamespace(sdf=SimpleNamespace(id=17), volume_map=SimpleNamespace(id=23))
        boundaries = SimpleNamespace(assets=[object(), static], device_data=object(), rigid_count=0,
                                     instances=[boundary.BoundaryInstance(1)])
        solver = SimpleNamespace(model=SimpleNamespace(body_count=0, device="cuda:0"))
        with patch.multiple(kernels, SDF_id=None, VMAP_id=None, Rigid_Count=None, create=True), \
                patch.object(kernels.wp, "zeros"), \
                patch.object(boundary, "BoundaryCouplingData", return_value=SimpleNamespace()):
            kernels.PBF._init_boundaries(solver, boundaries)
            self.assertIs(solver.static_sdf, static.sdf)
            self.assertIs(solver.volume_map, static.volume_map)
            for instances in ([], [boundary.BoundaryInstance(1)] * 2):
                boundaries.instances = instances
                with self.assertRaisesRegex(ValueError, "exactly one static"):
                    kernels.PBF._init_boundaries(solver, boundaries)

    def test_instance_counts_step_graph_and_reset_in_isolated_processes(self):
        for count in (0, 1, 4, "spot", "spot-pair", "default"):
            with self.subTest(count=count):
                result = subprocess.run(
                    [sys.executable, "-B", "-m", "tests.pbf.boundary_loading_case", str(count)],
                    cwd=ROOT, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
