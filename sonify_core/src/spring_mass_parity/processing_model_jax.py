"""
processing_model_jax.py
========================
JAX port of processing_model.py's simulate() -- the identical CORDIS-ANIMA
recursion, restructured as one continuous jax.lax.scan so it's
differentiable (jax.grad through it) and JIT-compilable. Topology setup
(grid, spring generation, node/driver/listener resolution) stays numpy --
that's one-time, non-differentiable setup work; only the per-sample
physics recursion moves to JAX.

Per-node mass (`inv_mass`) and per-spring stiffness/damping (`springs_K`,
`springs_C`) are ordinary function arguments here, not baked into a
dataclass -- that's what lets a training loop (spring_mass_synthesis/
fit_real_topology.py) differentiate the whole simulation with respect to
them without this module knowing anything about fitting, losses, or
optimizers.

Excitation is passed as a dense (n_steps, D) per-step-per-driver scalar
array (D = number of drivers), applied along one axis (default Y=1,
matching every real excitation path -- A-scan, ILM/RPE, and
impulse_train/traversal in processing_model.py all only ever drive Y).
For the real ~1.94M-sample/44s session this is ~930MB at float64 for 60
drivers -- large but tractable; `events_to_dense_excitation` builds it
from real_config.extract_excitation's sparse event list via one scatter,
not a python loop.

Gradient checkpointing (`jax.checkpoint`) is applied per-chunk within the
one continuous scan -- a backward-pass memory technique only. Position
state carries continuously sample-to-sample across the whole session
regardless of chunking; there's one model, one simulation, one output
waveform.

Requires: jax
"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

HIGH_PASS_COEF = 0.95
RAMP_STEP = 0.0001

_AXIS_IDX = {"X": 0, "Y": 1, "Z": 2}


def events_to_dense_excitation(events, n_steps, n_drivers):
    """Convert real_config.extract_excitation's sparse
    [(sample_index, force_per_driver), ...] event list (each event a
    single-sample impulse, per SonoBox's real applyFrc-per-OSC-tick
    behavior -- see real_config.py's module docstring) into the dense
    (n_steps, n_drivers) array simulate_jax expects. One scatter, not a
    python loop, so this stays cheap even for ~1600+ real events."""
    if not events:
        return jnp.zeros((n_steps, n_drivers))
    sample_idx = np.array([s for s, _ in events], dtype=np.int64)
    forces = np.stack([f for _, f in events]).astype(np.float64)
    in_range = sample_idx < n_steps
    dense = np.zeros((n_steps, n_drivers))
    dense[sample_idx[in_range]] = forces[in_range]
    return jnp.asarray(dense)


def simulate_jax(inv_mass, springs_K, springs_C, *, pos0, ground, springs_i, springs_j,
                  springs_L0, friction, drivers, listeners, excitation_forces,
                  axis="Y", listener_axis="ALL", chunk_size=4096):
    """Same physics/ordering as processing_model.simulate(). `inv_mass`
    (N,), `springs_K`/`springs_C` (S,) are the differentiable arguments;
    everything else is static topology. excitation_forces: (n_steps,
    len(drivers)) scalar force per driver per step, applied along `axis`.

    Returns (n_steps, len(listeners)) listener readout -- n_steps is
    rounded UP to a multiple of chunk_size internally (padded with zero
    excitation, i.e. free decay) and the output is truncated back down, so
    the returned array always has exactly len(excitation_forces) rows.
    """
    N = pos0.shape[0]
    D = len(drivers)
    n_steps = excitation_forces.shape[0]
    axis_i = _AXIS_IDX[axis]

    ground_mask = jnp.asarray(ground)[:, None]
    pos0 = jnp.asarray(pos0)
    springs_i = jnp.asarray(springs_i)
    springs_j = jnp.asarray(springs_j)
    springs_L0 = jnp.asarray(springs_L0)
    drivers = jnp.asarray(drivers)
    listeners = jnp.asarray(listeners)
    inv_mass = inv_mass[:, None]  # (N,1) for broadcasting against (N,3)

    n_chunks = -(-n_steps // chunk_size)  # ceil div
    padded_steps = n_chunks * chunk_size
    pad = padded_steps - n_steps
    if pad:
        excitation_forces = jnp.pad(excitation_forces, ((0, pad), (0, 0)))

    prev_dist0 = jnp.linalg.norm(pos0[springs_i] - pos0[springs_j], axis=1)
    L = listeners.shape[0]

    init_carry = (
        pos0, pos0,                         # pos, posR (zero initial velocity)
        jnp.zeros((N, 3)),                  # frc
        prev_dist0,                         # prev_dist
        jnp.zeros((L, 3)), jnp.zeros((L, 3)),  # out_pos, out_prev_raw
        jnp.array(0.0),                     # ramp
    )

    def step_fn(carry, ext_force_row):
        pos, posR, frc, prev_dist, out_pos, out_prev_raw, ramp = carry

        # --- Mass3D.compute(): position-Verlet-with-friction recursion,
        # computed for every node, ground nodes then restored unchanged
        # (matches Ground3D.compute(), which only resets force). ---
        coef = inv_mass * friction
        new_pos_all = pos * (2 - coef) - posR * (1 - coef) + frc * inv_mass
        new_pos = jnp.where(ground_mask, pos, new_pos_all)
        new_posR = jnp.where(ground_mask, posR, pos)
        frc = jnp.zeros((N, 3))

        # --- Interaction.compute() (SpringDamper3D) ---
        d = new_pos[springs_i] - new_pos[springs_j]
        dist = jnp.linalg.norm(d, axis=1)
        dist_safe = jnp.where(dist < 1e-12, 1e-12, dist)
        lnk_frc = -(dist - springs_L0) * springs_K - (dist - prev_dist) * springs_C
        unit = d / dist_safe[:, None]
        force = lnk_frc[:, None] * unit
        frc = frc.at[springs_i].add(force)
        frc = frc.at[springs_j].add(-force)
        prev_dist = dist

        # --- InOut.compute(): drivers (force), then Observer3D (readout) ---
        frc = frc.at[drivers, axis_i].add(ext_force_row)

        ramp = jnp.minimum(1.0, ramp + RAMP_STEP)
        raw = new_pos[listeners]
        out_pos = (raw - out_prev_raw + HIGH_PASS_COEF * out_pos) * ramp
        out_prev_raw = raw

        listener_out = out_pos.sum(axis=1) if listener_axis == "ALL" else out_pos[:, _AXIS_IDX[listener_axis]]
        new_carry = (new_pos, new_posR, frc, prev_dist, out_pos, out_prev_raw, ramp)
        return new_carry, listener_out

    @jax.checkpoint
    def run_chunk(carry, chunk_forces):
        return jax.lax.scan(step_fn, carry, chunk_forces)

    chunked_forces = excitation_forces.reshape(n_chunks, chunk_size, D)
    _, out_chunks = jax.lax.scan(run_chunk, init_carry, chunked_forces)
    out = out_chunks.reshape(padded_steps, L)
    return out[:n_steps]
