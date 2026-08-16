"""
Tests for scripts/run_uniform_grid_sonobox.py's two pure pieces — the config
it hands SonoBox and the sweep excitation it replays. Neither needs a
subprocess or a display.

The config assertions matter because SonoBox validates nothing: a config
whose driver/listener names point outside its own declared grid (the fault
in the checked-in template.json, see processing_model.py's module docstring)
crashes the real app with a NullPointerException at boot. Building a System
from the same JSON with diff_spring_mass.processing_model.build_system —
the Python mirror of SonoBox's own topology generation — catches exactly
that, offline.
"""
import numpy as np
import pytest

from diff_spring_mass.processing_model import build_system

from run_uniform_grid_sonobox import sweep_excitation, uniform_cube_config


class TestUniformCubeConfig:
    def test_declares_a_cubic_grid_with_consistent_node_counts(self):
        config = uniform_cube_config(n=6)

        geometry = config["geometry"]
        assert (geometry["dx"], geometry["dy"], geometry["dz"]) == (6, 6, 6)
        # SonoBox derives its Y dimension from sum(numNodesPerLayer), not dy
        # (ModelUtils.pde:createModelFromConfig) — they must agree.
        assert sum(geometry["numNodesPerLayer"]) == geometry["dy"]

    def test_parameters_are_uniform_scalars(self):
        config = uniform_cube_config(n=4, mass=50.0, stiffness=2.0, damping=0.02)

        assert config["parameters"] == {"K": [2.0], "M": [50.0], "C": [0.02]}

    def test_drivers_are_the_centre_column_top_to_bottom(self):
        config = uniform_cube_config(n=4)

        assert config["sonification_set_up"]["drivers"] == [
            "m_2_0_2", "m_2_1_2", "m_2_2_2", "m_2_3_2",
        ]

    def test_builds_a_valid_system_with_uniform_per_node_and_per_spring_values(self):
        system = build_system(uniform_cube_config(n=5, mass=50.0, stiffness=2.0, damping=0.02))

        assert system.dims == (5, 5, 5)
        assert len(system.pos0) == 5 ** 3
        assert system.ground.sum() == 8  # the cube's corners
        np.testing.assert_allclose(np.unique(system.inv_mass), [1 / 50.0])
        np.testing.assert_allclose(np.unique(system.springs_K), [2.0])
        np.testing.assert_allclose(np.unique(system.springs_C), [0.02])

    def test_drivers_and_listeners_resolve_to_real_nodes(self):
        """A name outside the declared grid would crash SonoBox at boot."""
        system = build_system(uniform_cube_config(n=5))

        assert len(system.drivers) == 5
        assert len(system.listeners) == 2
        assert all(0 <= idx < len(system.pos0) for idx in [*system.drivers, *system.listeners])
        # Drivers walk the y axis: consecutive indices differ by dimZ, given
        # build_system's flat index i*dimY*dimZ + j*dimZ + k.
        assert np.all(np.diff(system.drivers) == 5)


class TestSweepExcitation:
    def test_excites_exactly_one_driver_per_tick_in_top_to_bottom_order(self):
        excitation = sweep_excitation(num_drivers=4, force=2.0, tick_rate_hz=10.0, dwell_s=0.2)

        assert excitation.shape == (8, 4)  # 4 nodes x 2 ticks each
        assert np.all((excitation != 0).sum(axis=1) == 1)
        assert np.all(excitation[excitation != 0] == 2.0)
        np.testing.assert_array_equal(excitation.argmax(axis=1), [0, 0, 1, 1, 2, 2, 3, 3])

    def test_tail_appends_silent_ticks_after_the_sweep(self):
        excitation = sweep_excitation(num_drivers=3, force=1.0, tick_rate_hz=10.0, dwell_s=0.1, tail_s=0.5)

        assert excitation.shape == (3 + 5, 3)
        assert not excitation[3:].any()

    def test_dwell_shorter_than_one_tick_still_visits_every_node_once(self):
        excitation = sweep_excitation(num_drivers=3, force=1.0, tick_rate_hz=10.0, dwell_s=0.0)

        assert excitation.shape == (3, 3)
        np.testing.assert_array_equal(excitation.argmax(axis=1), [0, 1, 2])
