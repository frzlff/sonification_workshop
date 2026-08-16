"""
Unit tests for scripts/export_real_config.py's pure, data-independent
logic: `_spring_params`, which mirrors OSCTransport.set_sonification_params's
per-node mass / per-spring stiffness+damping combination rule
(transport/osc_transport.py) without sending any OSC, and `grid_dims`.

This is the half of the export that can be checked as a pure function of
array inputs, and the half most worth checking: the combination rule here
and the one in osc_transport.py have to stay identical, or a model fitted
against the exported values reproduces something SonoBox never played.

`extract_real_system`/`extract_excitation` themselves are NOT unit-tested
here -- they inherently require a real OCT sequence folder (they wrap
VariableRateIOCTSonifier's real segmentation/tracking pipeline via
_setup_session, not a pure function of array inputs), so there's no
synthetic fixture that exercises them meaningfully. They're validated by
running them against real injection_000 data and comparing the result to
that session's real recording.wav (mel-spectrogram + RMS) -- see the
session notes, not the automated test suite, per the "no real-data
integration tests" preference.
"""
import numpy as np
import pytest

from export_real_config import _spring_params, grid_dims


def _fixture():
    # 3x3 grid (H=num_nodes_y=W=num_nodes_x=3). Node (1,1) is class 2 (a
    # "target class"); everything else is class 0.
    classes = np.array([
        [0, 0, 0],
        [0, 2, 0],
        [0, 0, 0],
    ])
    masses = np.ones((3, 3))
    stiffnesses = np.full((3, 3), 4.0)
    damping = np.full((3, 3), 0.1)
    return masses, stiffnesses, damping, classes


def _spring_kc(pairs, K, C, a, b):
    idx = pairs.index((a, b))
    return K[idx], C[idx]


def test_boundary_nodes_get_4x_mass_scaling():
    masses, stiffnesses, damping, classes = _fixture()
    node_mass, pairs, K, C = _spring_params(masses, stiffnesses, damping, classes, dimX=3, dimY=3)
    # flat index = i*dimY + j (build_system's convention)
    corner = 0 * 3 + 0    # (i=0,j=0): boundary
    interior = 1 * 3 + 1  # (i=1,j=1): interior
    assert node_mass[corner] == pytest.approx(1.0 * 4 + 1e-2)
    assert node_mass[interior] == pytest.approx(1.0 + 1e-2)


def test_same_class_spring_uses_plain_geometric_arithmetic_means():
    masses, stiffnesses, damping, classes = _fixture()
    _, pairs, K, C = _spring_params(masses, stiffnesses, damping, classes, dimX=3, dimY=3)
    # (i=0,j=0) -> (i=1,j=0): both class 0, axial (not diagonal)
    a, b = 0 * 3 + 0, 1 * 3 + 0
    k, c = _spring_kc(pairs, K, C, a, b)
    assert k == pytest.approx(4.0)   # sqrt(4*4)
    assert c == pytest.approx(0.1)   # 0.5*(0.1+0.1)


def test_cross_class_spring_weakens_stiffness_and_strengthens_damping():
    masses, stiffnesses, damping, classes = _fixture()
    _, pairs, K, C = _spring_params(masses, stiffnesses, damping, classes, dimX=3, dimY=3)
    # (i=1,j=1) [class 2] -> (i=1,j=2) [class 0], axial: crosses classes
    a, b = 1 * 3 + 1, 1 * 3 + 2
    k, c = _spring_kc(pairs, K, C, a, b)
    assert k == pytest.approx(4.0 * 0.5)     # weaken_links halves stiffness
    assert c == pytest.approx(max(0.1, 0.1) * 1.2)


def test_diagonal_spring_zeroed_unless_source_class_is_target_class():
    masses, stiffnesses, damping, classes = _fixture()
    _, pairs, K, C = _spring_params(masses, stiffnesses, damping, classes, dimX=3, dimY=3)

    # (i=0,j=0) [class 0, not a target class] -> (i=1,j=1) [class 2], diagonal:
    # zeroed regardless of the cross-class weaken step that ran first.
    a, b = 0 * 3 + 0, 1 * 3 + 1
    k, c = _spring_kc(pairs, K, C, a, b)
    assert k == 0.0 and c == 0.0

    # (i=1,j=1) [class 2, a target class] -> (i=2,j=2) [class 0], diagonal:
    # NOT zeroed, since the source node's class (2) is in target_classes.
    a, b = 1 * 3 + 1, 2 * 3 + 2
    k, c = _spring_kc(pairs, K, C, a, b)
    assert k == pytest.approx(4.0 * 0.5)
    assert c == pytest.approx(0.1 * 1.2)


def test_remove_diags_false_keeps_diagonal_springs_everywhere():
    masses, stiffnesses, damping, classes = _fixture()
    _, pairs, K, C = _spring_params(
        masses, stiffnesses, damping, classes, dimX=3, dimY=3, remove_diags=False)
    a, b = 0 * 3 + 0, 1 * 3 + 1
    k, c = _spring_kc(pairs, K, C, a, b)
    assert k != 0.0



def test_grid_dims_uses_num_nodes_per_layer_not_dy():
    """SonoBox derives dimY from sum(numNodesPerLayer) (ModelUtils.pde:183,202)
    and ignores geometry.dy, so the export has to index by the same one."""
    config = {"geometry": {"dx": 5, "dy": 999, "numNodesPerLayer": [20, 40]}}

    assert grid_dims(config) == (5, 60)
