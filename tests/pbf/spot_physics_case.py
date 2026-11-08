"""Actual Spot SDF/compound contacts and eccentric-COM pressure, in isolation."""

from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch

import numpy as np
import trimesh
import warp as wp

from PBF import PBF as kernels, scene
from PBF.coupling import add_boundary_forces
from PBF.pbf_helper import PBFConfig
from PBF.simulation import Simulation


@wp.kernel(enable_backward=False)
def sample_sdf(volume: wp.uint64, points: wp.array(dtype=wp.vec3), values: wp.array(dtype=float)):
    i = wp.tid()
    values[i] = wp.volume_sample_f(volume, wp.volume_world_to_index(volume, points[i]), wp.Volume.LINEAR)


def samples(volume, points):
    points = wp.array(points, dtype=wp.vec3)
    values = wp.empty(len(points), dtype=float)
    wp.launch(sample_sdf, len(points), inputs=[volume.id, points], outputs=[values])
    return values.numpy()


def main():
    with tempfile.TemporaryDirectory() as directory, wp.ScopedDevice("cuda:0"):
        root = Path(directory) / "Assets"
        shutil.copytree(scene.ASSET_DIR, root)
        config = replace(PBFConfig(), gravity=(0., 0., 0.),
                         block_start=(2.8, 1.1, 1.1), block_end=(2.9, 1.2, 1.2))
        with patch.object(scene, "ASSET_DIR", root):
            sim = Simulation(config=config, rigids=(scene.RIGIDS[3],))
        boundary = sim.BoundarySys
        fluid, rigid = sim.fluid_solver, sim.solver.rigid
        mesh = trimesh.load(root / "rigid/stairs_spot.obj", force="mesh", process=False)
        vertices, faces = boundary.mesh_data(boundary.instances[1].asset_id)
        np.testing.assert_array_equal(vertices, mesh.vertices)
        np.testing.assert_array_equal(faces, mesh.faces)
        assert np.abs(samples(boundary.assets[1].sdf, vertices)).max() < .012

        # Default placement: the complete surface and every collision hull are
        # outside the container solid, and all four rigid AABBs are disjoint.
        assets = scene.load_rigid_assets(root)
        spot = scene.RIGIDS[3]
        points = np.concatenate([vertices, *(v for v, _ in assets.rigid_hulls["spot"])])
        clearance = samples(boundary.assets[0].sdf, points + spot.center)
        assert clearance.min() > 0., clearance.min()
        bounds = []
        for instance in scene.RIGIDS:
            obj = trimesh.load(root / f"rigid/stairs_{instance.asset}.obj", force="mesh", process=False)
            bounds.append(obj.bounds + instance.center)
        for i, a in enumerate(bounds):
            for b in bounds[i + 1:]:
                assert np.any((a[1] < b[0]) | (b[1] < a[0])), (a, b)

        # Sample real fluid-side surface points. A rotation must rotate the
        # pressure gradient, while SDF and rendering stay in the body-origin frame.
        indices = np.linspace(0, len(mesh.faces) - 1, sim.n, dtype=int)
        local = mesh.triangles_center[indices] + .015 * mesh.face_normals[indices]
        gradients = []
        poses = (wp.transform(spot.center, wp.quat_identity()),
                 wp.transform((2.1, 2., .8), wp.quat_from_axis_angle(wp.vec3(0., 1., 0.), .7)))
        for pose in poses:
            sim.state.body_q.assign([tuple(pose)])
            boundary.sync_body_poses(sim.state)
            np.testing.assert_allclose(boundary.device_data.transforms.numpy()[1], tuple(pose))
            expected_com = wp.transform_point(pose, wp.vec3(*sim.model.body_com.numpy()[0]))
            np.testing.assert_allclose(boundary.device_data.world_com.numpy()[0], expected_com, atol=1e-7)
            fluid.pre_Pos.assign([tuple(wp.transform_point(pose, wp.vec3(*p))) for p in local])
            wp.launch(kernels.volume_query, sim.n, inputs=[fluid.pre_Pos, fluid.boundary_data],
                      outputs=[fluid.volume_Rho, fluid.volume_Grad])
            gradients.append(fluid.volume_Grad.numpy())
        expected = [tuple(wp.transform_vector(poses[1], wp.vec3(*g))) for g in gradients[0]]
        np.testing.assert_allclose(gradients[1], expected, rtol=2e-3, atol=.002)
        assert np.linalg.norm(gradients[0]) > 0.

        sim.reset()
        fluid.pre_Pos.assign(local + spot.center)
        # A small impulse keeps the one-step, initial-inertia comparison in the
        # linear regime (the backend reports velocity after pose integration).
        fluid.lambda_Opt.fill_(-.000002)
        fluid.n_Cache.NeighborCount.zero_()
        wp.launch(kernels.volume_query, sim.n, inputs=[fluid.pre_Pos, fluid.boundary_data],
                  outputs=[fluid.volume_Rho, fluid.volume_Grad])
        wp.launch(kernels.calc_deltaPos, sim.n,
                  inputs=[fluid.pre_Pos, fluid.lambda_Opt, fluid.n_Cache, fluid.volume_Grad],
                  outputs=[fluid.delta_Pos])
        wp.launch(kernels.calc_boundaryForce, sim.n,
                  inputs=[fluid.pre_Pos, fluid.lambda_Opt, sim.dt, fluid.boundary_data])
        force = fluid.boundary_forces.numpy()[0]
        particle_mass = sim.model.particle_mass.numpy()[0]
        np.testing.assert_allclose(force[:3] * sim.dt,
            -particle_mass * fluid.delta_Pos.numpy().sum(axis=0) / sim.dt, rtol=2e-4, atol=1e-5)
        assert np.linalg.norm(force[:3]) > 0. and np.linalg.norm(force[3:]) > 0.
        wp.launch(add_boundary_forces, 1, inputs=[fluid.boundary_forces], outputs=[sim.state.body_f])
        rigid.step(sim.state, sim.state_out, sim.control, None, sim.dt)
        velocity = sim.state_out.body_qd.numpy()[0]
        np.testing.assert_allclose(velocity[:3], force[:3] * sim.dt / sim.model.body_mass.numpy()[0],
                                   rtol=3e-3, atol=2e-6)
        np.testing.assert_allclose(velocity[3:], np.linalg.solve(sim.model.body_inertia.numpy()[0], force[3:]) * sim.dt,
                                   rtol=3e-3, atol=2e-6)

        # Drop only the compound rigid, without fluid, to isolate static contact.
        sim.reset()
        sim.gravity = wp.vec3(0., -9.81, 0.)
        states, index = sim.states, 0
        peak_contacts, minimum_distance = 0, 0.
        from mujoco_warp._src.types import OverflowType
        capacity_mask = int(OverflowType.ALL & ~(OverflowType.ITERATIONS | OverflowType.LS_ITERATIONS))
        for _ in range(450):
            states[index].clear_forces()
            rigid.step(states[index], states[1 - index], sim.control, None, sim.dt)
            index = 1 - index
            count = int(rigid.mjw_data.nacon.numpy()[0])
            peak_contacts = max(peak_contacts, count)
            assert not int(np.bitwise_or.reduce(rigid.mjw_data.overflow.numpy())) & capacity_mask
            if count:
                minimum_distance = min(minimum_distance, float(rigid.mjw_data.contact.dist.numpy()[:count].min()))
                assert minimum_distance > -.02
        assert peak_contacts > 0 and np.isfinite(states[index].body_q.numpy()).all()
        assert np.linalg.norm(states[index].body_qd.numpy()[0, :3]) < .2
        report = dict(initial_clearance=float(clearance.min()), nonzero_com=sim.model.body_com.numpy().tolist(),
                      mass=sim.model.body_mass.numpy().tolist(), hulls=len(assets.rigid_hulls["spot"]),
                      pressure_force=force.tolist(), peak_contacts=peak_contacts,
                      minimum_contact_distance=minimum_distance, alignment_and_feedback=True)
        output = Path("outputs/pbf-newton/spot/physics.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        sim.close()


if __name__ == "__main__":
    main()
