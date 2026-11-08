"""Mesh instances share geometry, not mass properties or body state."""

from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import newton
import numpy as np

from PBF import scene


class SpotAssetTests(unittest.TestCase):
    def test_compound_bodies_share_meshes_with_independent_mass(self):
        first = scene.RIGIDS[3]
        rigids = (first, replace(first, name="spot_b", density=1500., center=(2., 1.8, 1.15)))
        with patch.object(scene, "_load_collision_hulls", wraps=scene._load_collision_hulls) as load:
            assets = scene.load_rigid_assets(rigids=rigids)
            self.assertEqual(load.call_count, 2)  # static plus one unique Spot
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
        bodies = scene.add_rigid_scene(builder, assets, rigids=rigids)
        count = len(assets.rigid_hulls["spot"])
        self.assertGreater(count, 1)
        shape_sets = [[i for i, body in enumerate(builder.shape_body) if body == b] for b in bodies]
        self.assertEqual([len(s) for s in shape_sets], [count, count])
        for a, b in zip(*shape_sets):
            self.assertIs(builder.shape_source[a], builder.shape_source[b])
        model = builder.finalize(device="cpu")
        mass, inertia, com = model.body_mass.numpy(), model.body_inertia.numpy(), model.body_com.numpy()
        self.assertTrue(np.all(mass > 0) and np.all(np.linalg.eigvalsh(inertia) > 0))
        np.testing.assert_allclose(mass[1], 2 * mass[0], rtol=1e-6)
        np.testing.assert_allclose(inertia[1], 2 * inertia[0], rtol=1e-6)
        np.testing.assert_allclose(com[0], com[1])
        self.assertGreater(np.linalg.norm(com[0]), .01)
        np.testing.assert_allclose(model.body_q.numpy()[:, :3], [r.center for r in rigids])

    def test_missing_spot_attachment_is_selected_only_and_preflighted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "Assets"
            shutil.copytree(scene.ASSET_DIR, root)
            (root / "rigid/stairs_spot.collision.npz").unlink()
            scene.load_rigid_assets(root, rigids=scene.RIGIDS[:3])
            from PBF import boundary_model
            from PBF.simulation import Simulation
            with patch.object(scene, "ASSET_DIR", root), \
                    patch.object(boundary_model, "_load_boundary_volumes") as load:
                with self.assertRaises(FileNotFoundError):
                    Simulation(scene="stairs-rigids")
                load.assert_not_called()

    def test_spot_contact_alignment_and_feedback(self):
        result = subprocess.run([sys.executable, "-B", "-m", "tests.pbf.spot_physics_case"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
