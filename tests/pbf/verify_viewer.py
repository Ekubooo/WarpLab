"""Run the actual billboard frontend, scripted controls and USD output."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image
import warp as wp
from pyglet.window import key

from PBF import app
from PBF.renderers import opengl
from PBF.renderers.usd import PBFUsdRenderer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Use a hidden real OpenGL context")
    parser.add_argument("--scene", choices=("static", "stairs-rigids"), default="static")
    parser.add_argument("--eager", action="store_true", help="Run without Graph")
    parser.add_argument("--output", type=Path, default=Path("outputs/pbf-newton/viewer"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    simulation, initial = None, None
    create = app.create_pbf_simulation

    def create_simulation(*a, **kw):
        nonlocal simulation, initial
        simulation = create(*a, **kw)
        initial = simulation.pos.numpy(), simulation.v.numpy(), (
            simulation.state.body_q.numpy() if simulation.is_coupled else None)
        return simulation

    class VerifyRenderer(opengl.PBFRenderer):
        def __init__(self, *a, **kw):
            super().__init__(*a, headless=args.headless, **kw)
            self.frame = 0

        def end_frame(self):
            super().end_frame()
            self.frame += 1
            frame = self.frame
            assert self.gl.glGetError() == self.gl.GL_NO_ERROR
            if frame == 1:
                assert simulation.n == 195525 and simulation.sim_time == 0.
                np.testing.assert_array_equal(simulation.pos.numpy(), initial[0])
                np.testing.assert_array_equal(simulation.v.numpy(), initial[1])
                if simulation.is_coupled:
                    np.testing.assert_array_equal(simulation.state.body_q.numpy(), initial[2])
            if frame in (1, 60, 121):
                pixels = wp.empty((self.screen_height, self.screen_width, 3), dtype=wp.uint8)
                assert self.get_pixels(pixels, split_up_tiles=False, use_uint8=True)
                Image.fromarray(pixels.numpy()).save(args.output / f"frame-{frame}.png")
                print(f"Rendered frame {frame}, time={simulation.sim_time}", flush=True)
            if frame == 60 and simulation.is_coupled:
                moved = simulation.state.body_q.numpy() != initial[2]
                assert moved.any(axis=1).all(), "Every selected rigid must move"
            keys = {60: key.G, 75: key.Q, 90: key.E, 105: key.X, 120: key.R, 124: key.P}
            if frame in keys:
                self._key_press_callback(keys[frame], 0)
            if frame in (60, 75, 90):
                expected = {60: (0., 9.81, 0.), 75: (-9.81, 0., 0.), 90: (9.81, 0., 0.)}[frame]
                np.testing.assert_allclose(tuple(simulation.gravity), expected, atol=1e-6)
                np.testing.assert_allclose(simulation.model.gravity.numpy()[-1], expected, atol=1e-6)
                # Holding a key must not repeatedly toggle a simulation command.
                self._key_press_callback(keys[frame], 0)
                np.testing.assert_allclose(tuple(simulation.gravity), expected, atol=1e-6)
                self._release_key(keys[frame], 0)
            if frame == 76:
                self._key_press_callback(key.Q, 0)
                np.testing.assert_allclose(tuple(simulation.gravity), (0., -9.81, 0.), atol=1e-6)
                self._release_keys()  # Focus loss permits the next press again.
                self._key_press_callback(key.Q, 0)
                np.testing.assert_allclose(tuple(simulation.gravity), (-9.81, 0., 0.), atol=1e-6)
                self._release_key(key.Q, 0)
            if frame == 105:
                assert simulation.frame_dt == simulation.config.frame_dt / 2
            if frame == 121:
                assert self.paused and simulation.sim_time == 0.
                np.testing.assert_array_equal(simulation.pos.numpy(), initial[0])
                np.testing.assert_array_equal(simulation.v.numpy(), initial[1])
                if simulation.is_coupled:
                    np.testing.assert_array_equal(simulation.state.body_q.numpy(), initial[2])
                    np.testing.assert_array_equal(simulation.solver.boundary_forces.numpy(), 0.)
            if frame == 122:
                self.paused = False
            if frame == 125:
                grid = self.draw_grid
                self._key_press_callback(key.P, 0)
                assert self.draw_grid != grid
                self._key_press_callback(key.P, 0)
                assert self.draw_grid == grid
                self._key_press_callback(key.SPACE, 0)
                assert self.paused
                self._key_press_callback(key.SPACE, 0)
                assert not self.paused
            if frame == 150:
                self._key_press_callback(key.ESCAPE, 0)
                assert not self.is_running()

    argv = [sys.argv[0], "--num-frames", "150", "--scene", args.scene]
    if not args.eager:
        argv.append("--cuda-graph")
    with patch.object(opengl, "PBFRenderer", VerifyRenderer), \
            patch.object(app, "create_pbf_simulation", create_simulation), patch.object(sys, "argv", argv):
        app.main()
    simulation.reset()
    assert simulation.renderer is None
    simulation.set_renderer(PBFUsdRenderer(str(args.output / "static.usd")))
    times = []
    for _ in range(10):
        times.append(round(simulation.sim_time * simulation.renderer.fps))
        simulation.render()
        simulation.step()
    simulation.close()
    simulation.close()
    from pxr import Usd
    stage = Usd.Stage.Open(str(args.output / "static.usd"))
    particles = [p for p in stage.Traverse() if p.GetTypeName() == "PointInstancer"]
    assert len(particles) == 1
    samples = particles[0].GetAttribute("positions").GetTimeSamples()
    assert samples == sorted(set(times))
    assert len(particles[0].GetAttribute("positions").Get(samples[0])) == simulation.n
    if simulation.is_coupled:
        meshes = [p for p in stage.Traverse() if p.GetTypeName() == "Mesh"]
        assert len(meshes) == 1 + simulation.model.body_count, [(str(p.GetPath()), p.GetTypeName()) for p in stage.Traverse()]
        assert all(any(a.GetTimeSamples() for a in mesh.GetAttributes()) for mesh in meshes)
    result = dict(particles=simulation.n, frames=150, first_frame_unadvanced=True,
                  scene=args.scene, bodies=simulation.model.body_count,
                  paused_reset=True, controls="G/Q/E/X/R/P", gl_errors=0,
                  graph=not args.eager, repeat_and_focus=True, escape=True,
                  usd_render_calls=10, usd_time_samples=samples)
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS: billboard, first frame, controls, paused reset and USD", flush=True)


if __name__ == "__main__":
    from PBF import scene
    with tempfile.TemporaryDirectory() as directory:
        assets = Path(directory) / "Assets"
        shutil.copytree(scene.ASSET_DIR, assets)
        with patch.object(scene, "ASSET_DIR", assets):
            main()
