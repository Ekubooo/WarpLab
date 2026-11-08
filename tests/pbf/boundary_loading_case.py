"""One fixed PBF configuration per process, using private selected assets only."""

from dataclasses import replace
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import warp as wp

from PBF import boundary_model, scene
from PBF.pbf_helper import PBFConfig
from PBF.simulation import create_pbf_simulation
from .coupled_lifecycle_case import compare_result, state_values


def main():
    case = sys.argv[1]
    candidates = (scene.RIGIDS[2], *scene.RIGIDS[:2],
                  replace(scene.RIGIDS[0], name="box_c", center=(1.8, 1.5, .8)))
    if case == "spot":
        rigids = (scene.RIGIDS[3],)
    elif case == "spot-pair":
        rigids = (scene.RIGIDS[3], replace(scene.RIGIDS[3], name="spot_b", center=(2.1, 1.5, 1.15)))
    elif case == "default":
        rigids = scene.RIGIDS
    else:
        rigids = candidates[:int(case)]
    count = len(rigids)
    config = replace(PBFConfig(), block_start=(2., 1.1, .5), block_end=(2.3, 1.4, .8))
    with tempfile.TemporaryDirectory() as directory, wp.ScopedDevice("cuda:0"):
        root = Path(directory)
        names = ["boundary/stairs_scene"]
        names.extend(f"rigid/stairs_{kind}" for kind in dict.fromkeys(item.asset for item in rigids))
        for name in names:
            # Pure fluid must work without JSON/collision or any rigid directory.
            for suffix in ((".obj", ".nvdb", ".json") if rigids else (".obj", ".nvdb")):
                destination = root / (name + suffix)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(scene.ASSET_DIR / (name + suffix), destination)
            collision = scene.ASSET_DIR / (name + ".collision.npz")
            if rigids and collision.is_file():
                shutil.copy2(collision, root / (name + ".collision.npz"))
        with patch.object(scene, "ASSET_DIR", root), \
                patch.object(boundary_model, "_load_boundary_volumes",
                             wraps=boundary_model._load_boundary_volumes) as load:
            sim = create_pbf_simulation(config=config,
                scene="static" if rigids else "stairs-rigids", rigids=rigids)
            assert load.call_count == len(names)
        assert sim.rigids == rigids
        assert sim.model.body_count == count == sim.BoundarySys.rigid_count
        assert sim.is_coupled == bool(count)
        assert len(sim.BoundarySys.assets) == len(names)
        if rigids:
            data = sim.BoundarySys.device_data
            np.testing.assert_array_equal(data.body_ids.numpy(), np.arange(count))
            np.testing.assert_allclose(sim.state.body_q.numpy()[:, :3], [r.center for r in rigids])
            for instance, rigid in zip(sim.BoundarySys.instances[1:], rigids):
                assert sim.BoundarySys.assets[instance.asset_id].sdf_path.stem == f"stairs_{rigid.asset}"
            np.testing.assert_allclose(data.transforms.numpy()[data.rigid_instance_ids.numpy()],
                                       sim.state.body_q.numpy()[data.body_ids.numpy()])
        sim.reset()
        initial = sim.pos.numpy().copy(), sim.v.numpy().copy()
        pointers = [(state.particle_q.ptr, state.particle_qd.ptr) for state in sim.states]
        sim.step()
        assert not np.array_equal(sim.pos.numpy(), initial[0])
        expected = state_values(sim) if rigids else (sim.pos.numpy().copy(), sim.v.numpy().copy())
        sim.reset()
        sim.launch_graph()
        if rigids:
            compare_result(sim, expected)
        else:
            np.testing.assert_array_equal(sim.pos.numpy(), expected[0])
            np.testing.assert_array_equal(sim.v.numpy(), expected[1])
        assert sim.sim_time == sim.frame_dt
        sim.reset()
        for state in sim.states:
            np.testing.assert_array_equal(state.particle_q.numpy(), initial[0])
            np.testing.assert_array_equal(state.particle_qd.numpy(), initial[1])
            if rigids:
                np.testing.assert_array_equal(state.body_q.numpy(), sim.model.body_q.numpy())
        np.testing.assert_array_equal(sim.fluid_solver.boundary_forces.numpy(), 0.)
        assert pointers == [(state.particle_q.ptr, state.particle_qd.ptr) for state in sim.states]
        sim.launch_graph()
        assert np.isfinite(sim.pos.numpy()).all() and np.isfinite(sim.v.numpy()).all()
        sim.close()
        print(f"PASS: {count} rigids, selected assets, mapping, eager/Graph and reset")


if __name__ == "__main__":
    main()
