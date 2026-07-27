# Changelog

Tracks features implemented on the `pinode_research` branch. Newest first.
Not a release changelog (this branch isn't versioned/released) — a running
record of what's been built, for picking work back up across sessions.

## 2026-07-27 — Spring-mass parity engine + differentiable synthesis track

### `sonify_core/src/spring_mass_parity/` — numpy reimplementation of SonoBox

A from-scratch reimplementation of SonoBox's mass-interaction physics
engine, built by reading source (`processing_sonobox/` + the miPhysics
library at `/home/hannes/sketchbook/libraries/miPhysics/`) rather than
inferring behavior from the JSON config schema. Serves as a numpy-only
ground-truth reference for validating faster/differentiable
reimplementations (e.g. a future PINODE) against.

- **`processing_model.py`** — `System` dataclass, `build_system()`,
  `simulate()`. Verified facts (not assumptions) baked in:
  - Grid dims come from `numNodesPerLayer`/`dx`/`dz`, not a guessed shape.
  - Corner nodes are fixed unconditionally in the real engine; the JSON's
    `bounds` field is dead code (`applyBoundaryConditions()` has zero call
    sites).
  - The integrator is the CORDIS-ANIMA two-history-position recursion
    (`x[n+1] = x[n]*(2-fric/M) - x[n-1]*(1-fric/M) + F[n]/M`), not
    semi-implicit Euler with an explicit velocity state.
  - `SECOND` interaction type is a specific forward-only offset set, not
    8-neighborhood or distance-2 axial.
  - Listener readout is Observer3D's one-pole high-pass (coef 0.95) +
    ~10,000-sample linear ramp-in, summed across x+y+z (`listenerAxis.ALL`)
    — not raw position magnitude.
  - `K`/`M`/`C` in the JSON are 3-element arrays but the engine only ever
    reads index `[0]`; `contributing_pixels`/`stiffnessArray`/
    `acoustic_scaling_factor` are parsed but never applied anywhere.
  - A malformed or out-of-range driver/listener node name crashes the real
    app (`PhyModel.addInOut`'s null-mass branch calls `.getName()` on the
    null it just checked) — `build_system()` raises the same way instead of
    silently tolerating it.
  - `System.springs_K`/`springs_C` are per-spring arrays (not scalars),
    generalizing the engine to support non-uniform material — needed for
    `real_config.py` below.
- **`parity_and_timing.py`** — runner/benchmark script: builds a small
  self-consistent demo config (the checked-in `template.json` used to be
  stale/malformed enough to crash the real app if loaded as-is — since
  fixed, see below), runs it, benchmarks steps/sec.
- **`real_config.py`** — reconstructs the *real* per-node mass / per-spring
  stiffness+damping / real excitation a live SonoBox session used for a
  given OCT sequence folder, by calling the same deterministic
  `sonify_core` functions a real session calls (`pipeline.init`,
  `tracking.mapping.map_physical_params`, `pipeline.base.process_frame_once`)
  rather than reimplementing tracking/segmentation. Nothing about a real
  session's config or excitation gets persisted anywhere — this is how to
  get it back. Validated against a real `injection_000` session: driving
  the numpy engine with the extracted real config + excitation and
  comparing mel-spectrograms against the real `recording.wav` shows closely
  matching temporal structure (energy rises/dips line up in time).

### `sonify_core/src/spring_mass_synthesis/` — differentiable parameter fitting

Given a target recording (and, for the modal-synthesis approaches, a known
excitation protocol), recover spring-mass material parameters by
backpropagating through a differentiable synthesis model. Separate from
`spring_mass_parity/` — this track fits a model to audio, it doesn't
reimplement SonoBox's engine.

- **`explicit_system.py`** — `ExplicitSystem`: known/trusted per-region
  boundaries (hard assignment, not learned), trainable per-region
  (mass, stiffness, damping).
- **`modal_synthesis_fit.py`** (PyTorch) / **`jax_modal_fit.py`** (JAX,
  preferred) — differentiable modal synthesis on a 1D chain: eigendecompose
  the region-parameterized system, convolve modal impulse responses with a
  traversal excitation, fit via multi-resolution STFT loss.
- **`siren_pinn_fit.py`** — SIREN-PINN inverse-problem fallback for cases
  the modal assumption breaks (nonlinear springs, time-varying contact).
- **`stability_analysis.py`** — pole margins, driven steady-state
  loudness/resonance, critical timestep, Floquet parametric-resonance check.
- **`render_and_analyze.py`** — wav export + mel-spectrogram comparison
  utilities shared by the demos above.
- Demonstrated end-to-end: fit `jax_modal_fit` to a real SonoBox recording
  of `injection_000`, render the fitted model's own reconstruction,
  compare mel-spectrograms. Honest result: captures the right general
  low-frequency energy region, but far sparser than the real recording's
  dense harmonic comb — expected, since it's a 3-region 60-node 1D chain
  approximating a real ~50+ node 3D grid, not a parity claim.

### Fixes made along the way
- `template.json` (`sonify_core/src/sonification_configs/`): grid size
  (`dx`/`numNodesPerLayer`) and `drivers`/`listeners` were stale/malformed
  (one driver name didn't even parse, several indices exceeded the file's
  own declared grid) — would crash real SonoBox if loaded as-is. Fixed to
  match the real 5×60 default and a valid full-center-column driver list.
- `pipeline/init.py`: `sound_model_config_init`'s default
  (`num_nodes_x=16, num_nodes_y=16`) disagreed with the only real call
  path's actual default (`num_nodes_x=5, num_nodes_y=60`,
  `ioct_sonification.py`) — now they agree. Inert for real runs (the real
  call path always passed explicit args); removes a live trap for direct
  callers.
- `explicit_system.ExplicitSystem`: registered its boundary buffer on the
  default (CPU) device regardless of the input positions' device, crashing
  on first CUDA use before `.to(device)` could help. Fixed.
- `jax_modal_fit`: the demo's two example traversal protocols (different
  `f_e`) produced different strike counts, so `jax.vmap`-batching them via
  a plain `jnp.stack` always raised a shape-mismatch error. Added
  `stack_protocols()` (zero-weight padding) to fix.
- `processing_model._apply_offsets_at`: `numpy.bool_ + numpy.bool_`
  saturates (logical OR) instead of upcasting to int in the numpy version
  in use, silently miscounting a 2-axis diagonal spring as 1 axis. Fixed by
  counting with explicit int flags (matching the Java source's own
  `fx/fy/fz` pattern) instead of summing booleans.

### Tests
127 tests total (`sonify_core/test/`, run via `pytest` from `sonify_core/`):
`test_spring_mass_parity.py` (engine correctness: fixed corners, CORDIS-ANIMA
recursion + observer readout hand-derivation, SECOND-interaction spring
topology, malformed/out-of-range node names raise), `test_spring_mass_parity_real_config.py`
(the real per-node/per-spring combination rule, synthetic fixtures only),
`test_spring_mass_synthesis.py` (each synthesis-track module imports and
runs on a tiny input; torch/jax-gated via `pytest.importorskip`). No real
image data or ONNX inference in the automated suite by design — real-data
runs are manual/one-off, not part of `pytest`.

### Not yet implemented (see `/home/hannes/.claude/plans/gentle-brewing-hare.md`)
Approved plan for a genuine JAX port of the real-topology parity engine
(`processing_model_jax.py`, differentiable, checkpointed `lax.scan`) plus a
separate training loop (`real_grid_region.py` + `fit_real_topology.py`)
that fits per-tissue-class material parameters to a real recording over
the whole session. Phase A (real config/excitation extraction, above) is
done; Phase B (JAX engine) and Phase C (training loop) are not started.
