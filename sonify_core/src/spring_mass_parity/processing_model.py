"""
processing_model.py
====================
Python reimplementation of SonoBox's mass-interaction physics engine, built
by reading source -- not by guessing from the JSON schema. Two source trees
were used:

  * processing_sonobox/ (this repo)               -- the SonoBox sketch
  * /home/hannes/sketchbook/libraries/miPhysics/   -- the underlying engine
    library SonoBox is built on (James Leonard's mass-interaction / CORDIS-
    ANIMA physics engine for Processing)

Every behavior below was traced to a specific line, not assumed. The
surprising facts (a first read of the JSON schema suggests something
different) are worth keeping in mind if this ever needs re-verifying against
a newer SonoBox:

  * K/M/C in the config are 3-element arrays, but SonoBox's runtime only
    ever reads element [0] (ModelUtils.pde:204,
    `model.setParams(nodeM[0], nodeK[0], nodeC[0])`, feeding
    `phy3DModel.setParams`, which stores a SCALAR used for every mass/spring
    `generate()` creates). `contributing_pixels` / `stiffnessArray` /
    `acoustic_scaling_factor` are parsed into `Phy3DConfig` but the
    functions that would apply them (`subsetsCreation3D`,
    `tissuePhysicalPropertiesInit` in ModelUtils.pde) have no call site
    anywhere in the app. They're dead. Don't wire per-node material classes
    into this parity engine on their account -- see
    `speculative_region_from_stiffness_array` below for that idea kept
    separate and clearly unverified.
  * Corner nodes are fixed *unconditionally* inside `phy3DModel.generate()`
    (the `i==0||i==dimX-1) && (j==0||j==dimY-1) && (k==0||k==dimZ-1)` check
    that switches a node between `Ground3D` and `Mass3D`). The `bounds` /
    `Bound` enum machinery the JSON also carries (`FIXED_CORNERS` etc) is
    ALSO dead: `Phy3DModel.applyBoundaryConditions()` exists but is never
    called anywhere in processing_sonobox/.
  * The integrator is not semi-implicit Euler with an explicit velocity
    state. `Mass3D.compute()` (miPhysics) is the classic CORDIS-ANIMA
    two-history-position recursion, with no explicit `dt` anywhere in the
    arithmetic:

        x[n+1] = x[n]*(2 - fric/M) - x[n-1]*(1 - fric/M) + F[n]/M

    One call to this recursion = one sample, at whatever
    `phys.setSimRate(...)` was configured to (44100, AudioHandler.pde) --
    but that rate never appears inside the recursion itself; it's purely an
    external "how many of these per second of audio" fact, not a
    physical-units dt. K, M, C are already tuned as per-step recursion
    coefficients.
  * Listener output is not raw position. `Observer3D` is always constructed
    with `filterType.HIGH_PASS` (hardcoded in `phy3DModel.addListeners`,
    not configurable from the JSON) -- a one-pole high-pass (coefficient
    0.95) plus a slow linear ramp-in (0.0001/step, ~10,000 steps to reach
    full gain). `listenerAxis` defaults to `ALL` (AudioHandler.pde), i.e.
    the SUM of the filtered x+y+z components, not a magnitude/norm.
  * A malformed or out-of-range driver/listener node name crashes the real
    app: `PhyModel.addInOut`'s null-mass branch calls `m.getName()` on the
    very `m` it just checked was null -- a guaranteed NullPointerException.
    This repo's checked-in
    `sonify_core/src/sonification_configs/template.json` has both problems
    ("m_1_10" doesn't parse as "m_i_j_k"; several driver/listener indices
    exceed its own `numNodesPerLayer`) and would crash SonoBox if loaded in
    "3D" mode as-is. It's a stale fixture -- real sessions regenerate
    drivers/listeners at runtime
    (`sonify_core/src/pipeline/init.py:sound_model_config_init`). This
    module raises loudly on the same conditions rather than trying to make
    stale data "work".

Requires: numpy
"""
import json
from dataclasses import dataclass
import numpy as np

# Observer3D (miPhysics), hardcoded, not configurable from JSON.
HIGH_PASS_COEF = 0.95
RAMP_STEP = 0.0001

# InteractionConstants (miPhysics). Offsets are forward-only; grid indices
# where an offset makes a component nonzero contribute 1 to the "num axes
# involved" count used for the spring's rest length (Phy3DModel.addInteractions).
OFFSETS_FIRST = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
OFFSETS_SECOND = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0], [1, 1, 1]])
OFFSETS_CHECKERBOARD_EVEN = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
OFFSETS_DILATED2 = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 2]])


def parse_mass_name(name):
    """'m_i_j_k' -> (i, j, k). Raises on anything else.

    MassIDAdapter only reformats 1D/2D-style short names; in "3D" mode (the
    only mode this repo's template.json ever sets) names pass through
    verbatim. A name that isn't "m_i_j_k" fails Mass lookup and crashes the
    real app (see module docstring) -- so this raises instead of guessing.
    """
    parts = name.split("_")
    if len(parts) != 4 or parts[0] != "m":
        raise ValueError(
            f"{name!r} is not a valid mass name (expected 'm_i_j_k'). In "
            f"SonoBox's '3D' mode this name would fail Mass lookup and "
            f"crash the app with a NullPointerException "
            f"(PhyModel.addInOut's null-mass branch)."
        )
    return int(parts[1]), int(parts[2]), int(parts[3])


def load_config(path):
    with open(path) as f:
        return json.load(f)


@dataclass
class System:
    dims: tuple              # (dimX, dimY, dimZ)
    spacing: float
    pos0: np.ndarray         # (N, 3) rest positions
    inv_mass: np.ndarray     # (N,) 1/M per node (uniform M[0] on free nodes)
    ground: np.ndarray       # (N,) bool -- True = fixed corner, never moves
    springs_i: np.ndarray    # (S,) endpoint node index
    springs_j: np.ndarray    # (S,)
    springs_L0: np.ndarray   # (S,) rest length
    springs_K: np.ndarray    # (S,) per-spring stiffness (uniform parameters.K[0] by
                              #      default from build_system; real sessions overwrite
                              #      per-spring via live OSC /sprD -- see real_config.py)
    springs_C: np.ndarray    # (S,) per-spring damping   (uniform parameters.C[0] by default)
    friction: float          # global medium friction (global_friction)
    drivers: np.ndarray      # (D,) node indices
    listeners: np.ndarray    # (L,) node indices
    node_index: dict         # "m_i_j_k" -> flat node index


def _node_name(i, j, k):
    return f"m_{i}_{j}_{k}"


def _valid(i, j, k, dimX, dimY, dimZ):
    return 0 <= i < dimX and 0 <= j < dimY and 0 <= k < dimZ


def _is_boundary(i, j, k, dimX, dimY, dimZ):
    return i == 0 or j == 0 or k == 0 or i == dimX - 1 or j == dimY - 1 or k == dimZ - 1


def _apply_offsets_at(i, j, k, dimX, dimY, dimZ, offsets, pairs, lens):
    """Mirrors phy3DModel.applyOffsetsAt / addIfValid / addInteractions:
    the spring's rest length is (# of axes the offset moves along) *
    spacing, scaled by mult = max(offset components) -- NOT the raw offset
    vector's own norm (dilated offsets like (2,0,0) still only move 1 axis,
    but scale distance by mult=2)."""
    for d in offsets:
        i2, j2, k2 = i + int(d[0]), j + int(d[1]), k + int(d[2])
        if not _valid(i2, j2, k2, dimX, dimY, dimZ):
            continue
        # Matches addIfValid's fx/fy/fz flags (phy3DModel.java): plain int
        # 0/1 counts, not booleans -- numpy bool_ + bool_ saturates
        # (logical OR) rather than upcasting to int in this numpy version,
        # which would silently count a 2-axis diagonal as 1 axis.
        fx = 1 if i2 != i else 0
        fy = 1 if j2 != j else 0
        fz = 1 if k2 != k else 0
        n_axes = fx + fy + fz
        mult = max(int(d[0]), int(d[1]), int(d[2]))
        pairs.append(((i, j, k), (i2, j2, k2)))
        lens.append(mult * np.sqrt(n_axes))


def _offset_grid_springs(dimX, dimY, dimZ, *offset_sets):
    pairs, lens = [], []
    for i in range(dimX):
        for j in range(dimY):
            for k in range(dimZ):
                for offsets in offset_sets:
                    _apply_offsets_at(i, j, k, dimX, dimY, dimZ, offsets, pairs, lens)
    return pairs, lens


def _checkerboard_springs(dimX, dimY, dimZ):
    pairs, lens = [], []
    for i in range(dimX):
        for j in range(dimY):
            for k in range(dimZ):
                if _is_boundary(i, j, k, dimX, dimY, dimZ):
                    _apply_offsets_at(i, j, k, dimX, dimY, dimZ, OFFSETS_FIRST, pairs, lens)
                if (i + j + k) % 2 == 0:
                    _apply_offsets_at(i, j, k, dimX, dimY, dimZ, OFFSETS_CHECKERBOARD_EVEN, pairs, lens)
    return pairs, lens


def _dilated2_springs(dimX, dimY, dimZ):
    pairs, lens = [], []
    for i in range(dimX):
        for j in range(dimY):
            for k in range(dimZ):
                _apply_offsets_at(i, j, k, dimX, dimY, dimZ, OFFSETS_DILATED2, pairs, lens)
                if _is_boundary(i, j, k, dimX, dimY, dimZ):
                    _apply_offsets_at(i, j, k, dimX, dimY, dimZ, OFFSETS_FIRST, pairs, lens)
    return pairs, lens


def _clique_springs(dimX, dimY, dimZ):
    """Mirrors Phy3DTopologyBuilder.generateCliques: full connectivity
    within each 2x2x2 block, plus one edge linking each block to its
    neighbours."""
    pairs, lens = [], []
    cliqueX, cliqueY, cliqueZ = (dimX + 1) // 2, (dimY + 1) // 2, (dimZ + 1) // 2

    def add_edge(n1, n2):
        # All plain Python ints here (never numpy), so bool + bool correctly
        # upcasts to int -- unlike numpy.bool_, which saturates (see
        # _apply_offsets_at). No cast needed.
        dx, dy, dz = n2[0] - n1[0], n2[1] - n1[1], n2[2] - n1[2]
        mult = max(abs(dx), abs(dy), abs(dz))
        n_axes = (dx != 0) + (dy != 0) + (dz != 0)
        pairs.append((n1, n2))
        lens.append(mult * np.sqrt(n_axes))

    for cx in range(cliqueX):
        for cy in range(cliqueY):
            for cz in range(cliqueZ):
                nodes = []
                for dx in range(2):
                    for dy in range(2):
                        for dz in range(2 if dimZ > 1 else 1):
                            i, j, k = cx * 2 + dx, cy * 2 + dy, cz * 2 + dz
                            if i < dimX and j < dimY and k < dimZ:
                                nodes.append((i, j, k))
                for a in range(len(nodes)):
                    for b in range(a + 1, len(nodes)):
                        add_edge(nodes[a], nodes[b])

    for cx in range(cliqueX):
        for cy in range(cliqueY):
            for cz in range(cliqueZ):
                if cx + 1 < cliqueX:
                    i1, i2 = min((cx + 1) * 2 - 1, dimX - 1), min((cx + 1) * 2, dimX - 1)
                    j, k = min(cy * 2, dimY - 1), min(cz * 2, dimZ - 1)
                    add_edge((i1, j, k), (i2, j, k))
                if cy + 1 < cliqueY:
                    j1, j2 = min((cy + 1) * 2 - 1, dimY - 1), min((cy + 1) * 2, dimY - 1)
                    i, k = min(cx * 2, dimX - 1), min(cz * 2, dimZ - 1)
                    add_edge((i, j1, k), (i, j2, k))
                if dimZ > 1 and cz + 1 < cliqueZ:
                    k1, k2 = min((cz + 1) * 2 - 1, dimZ - 1), min((cz + 1) * 2, dimZ - 1)
                    i, j = min(cx * 2, dimX - 1), min(cy * 2, dimY - 1)
                    add_edge((i, j, k1), (i, j, k2))
    return pairs, lens


def _generate_springs(dimX, dimY, dimZ, interaction_type):
    it = interaction_type.upper()
    if it == "FIRST":
        pairs, lens = _offset_grid_springs(dimX, dimY, dimZ, OFFSETS_FIRST)
    elif it == "SECOND":
        pairs, lens = _offset_grid_springs(dimX, dimY, dimZ, OFFSETS_FIRST, OFFSETS_SECOND)
    elif it == "CHECKERED":
        pairs, lens = _checkerboard_springs(dimX, dimY, dimZ)
    elif it == "DILATED2":
        pairs, lens = _dilated2_springs(dimX, dimY, dimZ)
    elif it in ("CLIQUE_2X2", "CLIQUE"):
        pairs, lens = _clique_springs(dimX, dimY, dimZ)
    else:
        raise ValueError(f"Unknown interactionType {interaction_type!r}")
    return pairs, lens


def build_system(config):
    geo = config["geometry"]
    dimX, dimZ = int(geo["dx"]), int(geo["dz"])
    dimY = int(np.sum(geo["numNodesPerLayer"]))  # ModelUtils.pde:183,202
    spacing = float(geo["distance"])
    N = dimX * dimY * dimZ

    flat = np.arange(N).reshape(dimX, dimY, dimZ)
    node_index = {}
    ii, jj, kk = np.meshgrid(np.arange(dimX), np.arange(dimY), np.arange(dimZ), indexing="ij")
    pos0 = np.stack([ii, jj, kk], axis=-1).reshape(-1, 3).astype(float) * spacing

    ground = np.zeros(N, bool)
    for i in {0, dimX - 1}:
        for j in {0, dimY - 1}:
            for k in {0, dimZ - 1}:
                ground[flat[i, j, k]] = True
                node_index[_node_name(i, j, k)] = int(flat[i, j, k])
    for i in range(dimX):
        for j in range(dimY):
            for k in range(dimZ):
                node_index[_node_name(i, j, k)] = int(flat[i, j, k])

    M = float(config["parameters"]["M"][0])   # ModelUtils.pde:204 -- only [0] is read
    K = float(config["parameters"]["K"][0])
    Z = float(config["parameters"]["C"][0])
    inv_mass = np.full(N, 1.0 / M)

    pairs, lens = _generate_springs(dimX, dimY, dimZ, geo["interactionType"])
    springs_i = np.array([flat[a] for a, b in pairs], dtype=int)
    springs_j = np.array([flat[b] for a, b in pairs], dtype=int)
    springs_L0 = np.array(lens) * spacing
    springs_K = np.full(len(springs_i), K)
    springs_C = np.full(len(springs_i), Z)

    def resolve(names):
        out = []
        for n in names:
            i, j, k = parse_mass_name(n)
            if not _valid(i, j, k, dimX, dimY, dimZ):
                raise ValueError(
                    f"{n!r} -> ({i},{j},{k}) is out of range for the "
                    f"{dimX}x{dimY}x{dimZ} grid. SonoBox would crash "
                    f"resolving this name the same way an unparseable name "
                    f"does (see module docstring)."
                )
            out.append(int(flat[i, j, k]))
        return np.array(out, dtype=int)

    drivers = resolve(config["sonification_set_up"]["drivers"])
    listeners = resolve(config["sonification_set_up"]["listeners"])
    friction = float(config.get("global_friction", 0.0))

    return System(
        dims=(dimX, dimY, dimZ), spacing=spacing, pos0=pos0, inv_mass=inv_mass,
        ground=ground, springs_i=springs_i, springs_j=springs_j, springs_L0=springs_L0,
        springs_K=springs_K, springs_C=springs_C, friction=friction,
        drivers=drivers, listeners=listeners, node_index=node_index,
    )


def speculative_region_from_stiffness_array(config):
    """NOT used by build_system/simulate, and NOT wired into any live
    SonoBox behavior -- contributing_pixels/stiffnessArray are parsed into
    Phy3DConfig but never applied by anything in processing_sonobox/ (see
    module docstring). Kept here only as a starting point in case a future
    Processing-side change wires these back in, or for cross-referencing
    against the synthesis track's material-region idea. Returns a per-node
    class id array (default class 0), independent of `build_system`.
    """
    geo = config["geometry"]
    dimX, dimZ = int(geo["dx"]), int(geo["dz"])
    dimY = int(np.sum(geo["numNodesPerLayer"]))
    N = dimX * dimY * dimZ
    node_class = np.zeros(N, dtype=int)
    su = config["sonification_set_up"]
    flat = np.arange(N).reshape(dimX, dimY, dimZ)
    for pixel, cls in zip(su["contributing_pixels"], su["stiffnessArray"]):
        j = int(pixel)
        if 0 <= j < dimY:
            node_class[flat[:, j, :].ravel()] = cls
    return node_class


def simulate(sys: System, excitation, n_steps, listener_axis="ALL"):
    """Run `n_steps` of the mass-interaction recursion and return the
    listener readout, shaped (n_steps, len(sys.listeners)).

    `excitation(step, drivers, N)` -> (N, 3) force array, ADDED to the force
    accumulator after springs are computed for that step (matching
    PhyModel.compute()'s InOut-after-Interaction ordering) -- so a force
    injected at step s first affects position at step s+1, exactly as in
    the real engine (one-sample driver latency).
    """
    N = sys.pos0.shape[0]
    pos = sys.pos0.copy()
    posR = sys.pos0.copy()          # zero initial velocity (Mass3D default)
    frc = np.zeros((N, 3))
    free = ~sys.ground
    inv_mass_free = sys.inv_mass[free]
    fric = sys.friction

    prev_dist = np.linalg.norm(pos[sys.springs_i] - pos[sys.springs_j], axis=1)

    L = len(sys.listeners)
    out_pos = np.zeros((L, 3))
    out_prev_raw = np.zeros((L, 3))
    ramp = 0.0
    out = np.zeros((n_steps, L))

    axis_idx = {"X": 0, "Y": 1, "Z": 2}

    for s in range(n_steps):
        # --- Mass3D.compute(): position-Verlet-with-friction recursion ---
        old_pos = pos[free].copy()
        old_posR = posR[free]
        coef = (inv_mass_free * fric)[:, None]
        new_pos = old_pos * (2 - coef) - old_posR * (1 - coef) + frc[free] * inv_mass_free[:, None]
        posR[free] = old_pos
        pos[free] = new_pos
        frc[:] = 0.0

        # --- Interaction.compute() (SpringDamper3D) ---
        d = pos[sys.springs_i] - pos[sys.springs_j]
        dist = np.linalg.norm(d, axis=1)
        dist_safe = np.where(dist < 1e-12, 1e-12, dist)
        lnk_frc = -(dist - sys.springs_L0) * sys.springs_K - (dist - prev_dist) * sys.springs_C
        unit = d / dist_safe[:, None]
        force = lnk_frc[:, None] * unit
        np.add.at(frc, sys.springs_i, force)
        np.add.at(frc, sys.springs_j, -force)
        prev_dist = dist

        # --- InOut.compute(): drivers (force), then Observer3D (readout) ---
        frc += excitation(s, sys.drivers, N)

        ramp = min(1.0, ramp + RAMP_STEP)
        raw = pos[sys.listeners]
        out_pos = (raw - out_prev_raw + HIGH_PASS_COEF * out_pos) * ramp
        out_prev_raw = raw

        if listener_axis == "ALL":
            out[s] = out_pos.sum(axis=1)
        else:
            out[s] = out_pos[:, axis_idx[listener_axis]]

    return out


def impulse_train(drivers, N, f_e_steps=200, amp=1.0, axis=1, width=1):
    """Strike every driver simultaneously every `f_e_steps` steps."""
    def exc(s, drv, n):
        F = np.zeros((n, 3))
        if s % f_e_steps < width:
            F[drv, axis] = amp
        return F
    return exc


def traversal(drivers, N, dwell=150, amp=1.0, axis=1, width=1):
    """Excite drivers one at a time in sequence (a moving strike)."""
    order = list(drivers)
    def exc(s, drv, n):
        F = np.zeros((n, 3))
        which = (s // dwell) % len(order)
        if s % dwell < width:
            F[order[which], axis] = amp
        return F
    return exc
