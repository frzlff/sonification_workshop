"""
Regression tests for spring_mass_parity.processing_model, the Python port
of SonoBox's mass-interaction physics engine. See that module's docstring
for the source citations behind each behavior asserted here.
"""
import numpy as np
import pytest

from spring_mass_parity.processing_model import (
    System, build_system, simulate, parse_mass_name, impulse_train, traversal,
)


def _demo_config(dx=6, dy=6, dz=1, interaction_type="SECOND", friction=0.08):
    return {
        "model": "3D",
        "global_friction": friction,
        "geometry": {
            "numLayers": 1, "numNodesPerLayer": [dy], "distance": 3.2,
            "dx": dx, "dy": dy, "dz": dz, "interactionType": interaction_type,
        },
        "parameters": {"K": [1.4, 1.4, 5.0], "M": [96.15, 96.15, 96.15], "C": [0.01, 1, 0.5]},
        "sonification_set_up": {
            "drivers": [f"m_{dx // 2}_{j}_0" for j in range(dy)],
            "listeners": [f"m_1_{dy - 1}_0", f"m_{dx - 2}_{dy - 1}_0"],
        },
    }


def test_parse_mass_name():
    assert parse_mass_name("m_1_5_0") == (1, 5, 0)


def test_parse_mass_name_rejects_malformed():
    # "m_1_10" from the repo's checked-in template.json: 3 parts, not 4.
    # In SonoBox's "3D" mode this exact name would crash the real app
    # (PhyModel.addInOut's null-mass branch calls m.getName() on null).
    with pytest.raises(ValueError):
        parse_mass_name("m_1_10")


def test_build_system_rejects_out_of_range_node():
    cfg = _demo_config(dx=6, dy=6)
    cfg["sonification_set_up"]["listeners"].append("m_1_99_0")  # j=99 >> dy=6
    with pytest.raises(ValueError):
        build_system(cfg)


def test_grid_shape_from_numNodesPerLayer():
    cfg = _demo_config(dx=4, dy=10, dz=1)
    sys = build_system(cfg)
    assert sys.dims == (4, 10, 1)
    assert sys.pos0.shape == (40, 3)


def test_only_parameter_index_zero_is_used():
    # ModelUtils.pde:204 -- model.setParams(nodeM[0], nodeK[0], nodeC[0]).
    # Elements [1] and [2] must have zero effect on the built System.
    cfg_a = _demo_config()
    cfg_b = _demo_config()
    cfg_b["parameters"]["K"][1:] = [999.0, 999.0]
    cfg_b["parameters"]["M"][1:] = [999.0, 999.0]
    cfg_b["parameters"]["C"][1:] = [999.0, 999.0]

    sys_a, sys_b = build_system(cfg_a), build_system(cfg_b)
    np.testing.assert_array_equal(sys_a.springs_K, sys_b.springs_K)
    np.testing.assert_array_equal(sys_a.springs_C, sys_b.springs_C)
    np.testing.assert_array_equal(sys_a.inv_mass, sys_b.inv_mass)


def test_corners_are_always_fixed_regardless_of_bounds_field():
    # bounds/applyBoundaryConditions is dead code (no call site in
    # processing_sonobox/); generate() fixes corners unconditionally. So
    # build_system must fix corners even with no "bounds" key at all.
    cfg = _demo_config()
    assert "bounds" not in cfg
    sys = build_system(cfg)
    dimX, dimY, dimZ = sys.dims
    corner_positions = {(0, 0, 0), (dimX - 1, 0, 0), (0, dimY - 1, 0), (dimX - 1, dimY - 1, 0)}
    fixed_positions = {tuple(sys.pos0[idx] / sys.spacing) for idx in np.where(sys.ground)[0]}
    assert fixed_positions == corner_positions


def test_fixed_corners_never_move():
    # A ground node's listener readout can only depend on its own (constant)
    # position -- never on forces applied elsewhere. So driving the system
    # much harder must leave a corner-listener's output completely
    # unchanged, while it must visibly change a free-node listener's output
    # (otherwise this test would be vacuous).
    cfg = _demo_config()
    cfg["sonification_set_up"]["listeners"] = ["m_0_0_0", f"m_1_{cfg['geometry']['dy'] - 1}_0"]
    sys = build_system(cfg)
    assert sys.ground[sys.listeners[0]]
    assert not sys.ground[sys.listeners[1]]

    exc_small = impulse_train(sys.drivers, len(sys.pos0), f_e_steps=50, amp=1.0, axis=1)
    exc_big = impulse_train(sys.drivers, len(sys.pos0), f_e_steps=50, amp=1e5, axis=1)

    out_small = simulate(sys, exc_small, n_steps=2000)
    out_big = simulate(sys, exc_big, n_steps=2000)

    assert np.isfinite(out_small).all() and np.isfinite(out_big).all()
    np.testing.assert_array_equal(out_small[:, 0], out_big[:, 0])       # ground: unaffected
    assert not np.allclose(out_small[:, 1], out_big[:, 1])              # free node: affected


def test_spring_topology_second_interaction_on_2x2_grid():
    # Hand-derived on a 2x2x1 grid: FIRST gives 4 axial springs (every edge
    # of the unit square); SECOND adds exactly 1 forward diagonal
    # ((0,0,0)-(1,1,0)) -- the mirror diagonal is never generated, since
    # miPhysics's SECOND offsets are forward-only ((+1,+1,0), not
    # (+1,-1,0)). Total: 5 springs, one of length spacing*sqrt(2).
    cfg = _demo_config(dx=2, dy=2, dz=1, interaction_type="SECOND")
    cfg["sonification_set_up"]["drivers"] = ["m_0_0_0"]
    cfg["sonification_set_up"]["listeners"] = ["m_1_1_0"]
    sys = build_system(cfg)
    assert len(sys.springs_i) == 5
    diag = sys.springs_L0[np.isclose(sys.springs_L0, sys.spacing * np.sqrt(2))]
    assert len(diag) == 1
    axial = sys.springs_L0[np.isclose(sys.springs_L0, sys.spacing)]
    assert len(axial) == 4


def test_recursion_and_observer_readout_match_hand_derivation():
    # Two free-standing nodes, no springs, zero friction: node 0 is a free
    # mass driven by a constant force, node 1 is fixed (unused). Hand-derive
    # the first two samples straight from Mass3D.compute() and
    # Observer3D.compute() and check simulate() reproduces them exactly.
    #
    # invMass = 0.5, force = (4,0,0) added every step (after interactions,
    # so it's consumed at the *next* step -- one-sample driver latency).
    #
    # step 0: mass update is a no-op (frc starts at 0); driver then adds
    #   frc[0] = (4,0,0) for next step. Observer: raw=(0,0,0), ramp=1e-4 ->
    #   out_pos = (raw - 0 + 0.95*0) * 1e-4 = (0,0,0) -> summed = 0.
    # step 1: mass update consumes frc=(4,0,0): new_pos = 0*2 - 0*1 +
    #   (4,0,0)*0.5 = (2,0,0). Observer: raw=(2,0,0), ramp=2e-4 ->
    #   out_pos = ((2,0,0) - (0,0,0) + 0.95*(0,0,0)) * 2e-4 = (4e-4,0,0)
    #   -> summed = 4e-4.
    sys = System(
        dims=(1, 1, 2), spacing=1.0,
        pos0=np.zeros((2, 3)), inv_mass=np.array([0.5, 0.5]),
        ground=np.array([False, True]),
        springs_i=np.array([], dtype=int), springs_j=np.array([], dtype=int),
        springs_L0=np.array([]), springs_K=np.array([]), springs_C=np.array([]), friction=0.0,
        drivers=np.array([0]), listeners=np.array([0]),
        node_index={},
    )
    exc = impulse_train(sys.drivers, 2, f_e_steps=1, amp=4.0, axis=0, width=1)
    out = simulate(sys, exc, n_steps=2)
    assert np.isclose(out[0, 0], 0.0)
    assert np.isclose(out[1, 0], 4e-4)


def test_traversal_excitation_visits_each_driver():
    drivers = np.array([0, 1, 2])
    exc = traversal(drivers, N=3, dwell=10, amp=1.0, axis=1, width=1)
    hits = [np.nonzero(exc(s, drivers, 3)[:, 1])[0] for s in range(30)]
    hit_nodes = {int(h[0]) for h in hits if len(h)}
    assert hit_nodes == {0, 1, 2}
