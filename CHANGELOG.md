# Changelog

Tracks features implemented on the `pinode_research` branch. Newest first.
Not a release changelog (this branch isn't versioned/released) — a running
record of what's been built, for picking work back up across sessions.

## 2026-07-27 (later) — Cross-engine speed benchmark, real training run, stability investigation

### Three-way forward-pass speed comparison

Built `bench/ForwardPassBenchmark.java` — a standalone benchmark of the
**real** Java SonoBox engine (`SonoBox.jar` + `miPhysics.jar` directly, no
Processing sketch/OSC/audio-callback layer), answering "architecture
loaded, only excitation sent" forward-pass throughput. Deliberately lives
at the repo top level, not inside `processing_sonobox/` — Processing
auto-scans every `.java` file in a sketch folder (including subfolders) as
a sketch tab, so a stray benchmark class in there broke the real sketch's
build ("class cannot have the same name as your sketch", unresolved
`miPhysics.Engine` symbols). Run via `bench/run_bench.sh`.

All three engines benchmarked on the **identical** topology (300 nodes,
771 springs, 5×60 SECOND-interaction grid) and the same 1,960,686-step
session length:

| Engine | Environment | steps/s | µs/step |
|---|---|---|---|
| Real SonoBox (Java) | native JIT-compiled, single-threaded CPU | **157,533** | 6.35 |
| JAX (`processing_model_jax.py`) | XLA-compiled, GPU | 80,789 | 12.38 |
| numpy (`processing_model.py`) | interpreted Python, single-threaded CPU | 11,610 | 86.1 |

**The real Java engine wins on raw forward-pass throughput** — confirmed
with a clean, 3-call-consistent JAX measurement (call 2 and 3 both
24.269s, ruling out the initial worry that JIT recompilation was
inflating the number; actual one-time compile overhead is only ~0.12s).
The recursion is inherently sequential (step n+1 depends on step n) and
small per step (300 nodes / 771 springs), so it doesn't hand the GPU
enough parallel work to amortize kernel-dispatch overhead; a JIT-compiled
native loop over a cache-resident working set wins instead. JAX's actual
value proposition is differentiability (SonoBox and the numpy port can't
be backpropagated through), not forward-pass speed.

**Follow-up idea raised, not yet built**: the real-topology *time-domain*
engine isn't the only architecture available. `jax_modal_fit.py`/
`explicit_system.py` already demonstrate a fundamentally different,
massively-parallelizable approach for the 1D chain -- eigendecompose the
(linearized) system once, then get the whole output waveform via a single
FFT convolution instead of sequential time-stepping, exploiting LTI
superposition. This works because the response to any excitation is
`h * F` for a genuinely linear system. The real engine's distance-spring
formulation (`unit = d/|d|`) is geometrically nonlinear, so this isn't
exact for it, but should be an excellent approximation at the amplitudes
observed (~1e-4–1e-3 relative to spacing=3.2). Generalizing the modal/FFT
approach from the 1D chain to the real grid topology (a "Phase D") would
trade exact bit-for-bit parity with SonoBox for a genuinely better
algorithm (O(N³) one-time eigendecomposition + O(T log T) parallel
convolution instead of O(T) sequential stepping) — likely a much bigger
win than anything achievable by further optimizing the time-domain scan.

### Real training run against `injection_000`, and a real instability found

Ran the training loop for 50 real optimizer steps against the actual
`recording.wav` (not a synthetic target). Loss decreased steadily and
monotonically the whole way: 5.804 → 4.478. **But rendering the final
(post-step-50) fitted parameters produced non-finite output** — the
render that trained fine throughout broke on the very last parameter
update.

Root cause (confirmed via `stability_check.py`, assembling the *actual*
3D coupled linearized stiffness matrix from the real topology + fitted
params, not a single-spring approximation): this is a **numerical
stability limit of the discrete time integrator**, not a violation of
passivity/linearity of the underlying continuous system. The CORDIS-ANIMA
position recursion is a Verlet/leapfrog-style explicit scheme, which is
only stable for `omega * dt <= 2` (the same "2.0" constant already
present in `stability_analysis.critical_timestep`'s `"verlet"` limit,
independently re-derived here from the recursion's own characteristic
equation: `z^2 - (2-c-K/M)z + (1-c) = 0`, unstable once the roots leave
the unit circle). Nothing currently in `real_grid_region.py`/
`fit_real_topology.py` constrains the fit to stay inside that region —
unconstrained Adam is free to push per-class stiffness up (chasing lower
STFT loss) until the *coupled* system's max eigenfrequency crosses the
stability boundary, at which point the simulation it's being scored
against no longer exists. This matches a design note already present from
the very start of this work (`INTEGRATION.md`'s original notes): "Modal
synthesis has no timestep stability limit; the parity engine does."

**Confirmed precisely**, via a re-run with per-step finiteness checking and
parameter snapshots (`phase_c_validate_50_v2.py`): the first 45 steps all
rendered finite; step 46's update was the first non-finite one. Checking
`stability_check.py`'s coupled-eigenvalue diagnosis on both snapshots:

| | max coupled omega (rad/sample) | vs. limit (2.0) |
|---|---|---|
| Step 45 (last finite) | 1.9891 | 99.5% |
| Step 46 (first non-finite) | 2.0393 | 102.0% |

The update crossed the stability boundary almost symmetrically (5 of 888
modes went unstable simultaneously — expected, since one region's
stiffness touches every mode it participates in). As clean a confirmation
as this kind of diagnosis gets. Not yet fixed: candidates are a stability
penalty/projection in the loss (keep `omega_max` inside the safe region
via the same eigenvalue check, differentiably) or reparametrizing K to be
bounded relative to the current M/friction; not implemented this round.

### Listening comparison + a reproducibility caveat

Saved a `jax_forward_pass.wav` (from `processing_model_jax.py`'s
full-session forward pass) into the real run folder
(`runs/physics_based_injection_000_inference_27_07_2026_16_28_43/`)
alongside the real `recording.wav`, for direct listening comparison.

While preparing it, found that comparing it numerically against the
numpy engine's earlier saved output showed a **0.0017 max difference** —
much larger than the rigorously-confirmed 1.56e-11 numpy/JAX agreement.
This is *not* an engine discrepancy: the 1.56e-11 figure came from feeding
both engines the *same* extracted excitation within one script run; the
0.0017 figure compares outputs from two *separate*
`real_config.extract_excitation()` calls (separate script invocations).
`process_frame_once` reads from a background spline-fitting thread's
queue (`collect_recent_spline_results`), so extraction isn't perfectly
deterministic run-to-run — a real, separate reproducibility gap worth
fixing later, not a sign the two physics engines disagree.

### Deeper validation of the step-45 (last stable) fit

Beyond the mel-spectrogram eyeball comparison: overall time-domain Pearson
correlation against the real recording is **~0.002** (essentially zero),
and windowed (1s) correlation stays near zero throughout (mean 0.003).
Framewise spectral cosine similarity is moderate (mean 0.588, ranging
~0.3–0.9 depending on the time window) and log-spectral distance shows
real structure over time (better — LSD ~2–4 — during the 10–20s and
25–42s stretches, worse — LSD ~6–8 — at the very start and after ~42s).
Model output is also much quieter overall (RMS 0.017 vs. target's 0.188,
both after the same peak-normalization).

This is a real, informative, and *expected* pattern given how the loss is
built: `mr_stft_loss` compares magnitude spectra only (`jnp.abs(rfft(...))`)
and is completely phase-blind by design (the same reason raw-waveform L2
was rejected as a loss in the original design notes). Optimizing purely
for magnitude-spectrum alignment gets you magnitude-spectrum alignment —
moderate cosine similarity, matching mel-spectrogram shape — and says
nothing about time-domain phase, hence near-zero raw correlation. Also
worth weighing this against: only 46 of the planned 50 steps ran before
hitting the stability wall, and loss was *still decreasing steadily*
(never plateaued) at that point — this is an early, clearly under-trained
fit, not a converged one. Artifacts (both here and copied into
`runs/physics_based_injection_000_inference_27_07_2026_16_28_43/` as
`jax_fitted_step45_reconstruction.wav` / `jax_fit_similarity_over_time.png`
alongside the real `recording.wav` and the pure-forward-pass
`jax_forward_pass.wav`): `phase_c_last_finite_fit.wav`,
`phase_c_similarity_over_time.png`.

### Tests
137 tests, unchanged since the previous entry (no new automated tests
this round — this entry is benchmarking + a real-data training run +
investigation, not new library code).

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

### `processing_model_jax.py` — differentiable JAX port of the real-topology engine

Approved plan: `/home/hannes/.claude/plans/gentle-brewing-hare.md`. Same
CORDIS-ANIMA recursion as `processing_model.simulate()` (identical
topology setup, reused from numpy), restructured as **one continuous**
`jax.lax.scan` so it's differentiable end-to-end. Per-node mass
(`inv_mass`) and per-spring stiffness/damping (`springs_K`/`springs_C`)
are ordinary function arguments (not baked into a dataclass), so a
training loop can `jax.grad` through the whole simulation without this
module knowing anything about fitting. `jax.checkpoint` is applied per
chunk inside that one scan purely as a backward-pass memory technique —
position state carries continuously across the whole session regardless
of chunking; there's one model, one simulation, one output waveform.
`events_to_dense_excitation()` converts `real_config.extract_excitation`'s
sparse event list into the dense per-step array the scan consumes, via
one scatter (not a python loop).

**Validated against real `injection_000` data**: matches the numpy engine
to **1.56e-11** max absolute difference on the real (non-uniform)
per-node/per-spring config. Full-session (~1.96M-step) forward pass: 24.5s
(~80,145 steps/s) on GPU — about **7x faster** than the numpy engine's
~11,610 steps/s.

### `sonify_core/src/spring_mass_synthesis/real_grid_region.py` + `fit_real_topology.py` — fitting the real topology

The actual end use case this whole exercise targets: given a real
recording plus its driving trajectory (tracking data), reconstruct a
spring-mass model that reproduces that sound under that same trajectory.

- **`real_grid_region.py`** — `RealGridRegion`-equivalent (a JAX pytree +
  pure functions, matching `jax_modal_fit.py`'s style rather than
  `ExplicitSystem`'s `torch.nn.Module`): known/trusted per-node and
  per-spring tissue-class assignment (from `real_config.extract_real_system`'s
  `node_class`/`spring_class`, i.e. real segmentation, not learned), with
  only per-class `(mass, stiffness, damping)` triples trainable (~12
  scalars for 4 real classes). **Known simplification**: broadcasts
  per-class values directly, without the real engine's boundary-node 4x
  mass scaling or the cross-class/diagonal-zeroing spring rule
  (`real_config._spring_params`) — an approximation, consistent with this
  track's existing "fits a model to audio" scope rather than
  `spring_mass_parity`'s literal-fidelity one.
- **`fit_real_topology.py`** — the training loop: real target recording +
  `RealGridRegion` + the real excitation schedule → `jax.value_and_grad`
  through `processing_model_jax.simulate_jax` → Adam updates on the
  per-class scalars, using a generalized (arbitrary-length) version of
  `jax_modal_fit.mr_stft_loss`. Kept deliberately separate from
  `processing_model_jax.py` (the engine has no knowledge of fitting/loss/
  optimizers, so it's reusable standalone — e.g. by a future PINODE
  training something else against it).
- **Stability note**: `init_region_params`'s neutral default (`m=1,
  k=e^1`) is not universally safe — it diverged to NaN within the first
  sample on a real 6x6 SECOND-interaction grid whose real masses are
  ~O(100). Always seed from real per-class means
  (`model_setup.masses`/`.stiffnesses`/`.damping`, aggregated per class)
  when fitting a real topology; documented directly in the function's
  docstring.
- **Validated against the real `injection_000` recording** (not just a
  synthetic target): an 8-step staged run confirmed a stable,
  monotonically-decreasing loss (5.803→5.562) and measured the real
  per-step cost — **~85s/step steady-state** (first step ~92s, including
  one-time JIT compilation of the gradient graph), about 3.5x the
  forward-only pass, consistent with checkpointed-backward recompute
  overhead. A 50-step full training run against the real recording was
  started to get an actually-fitted model (loss still decreasing through
  step 15 of 50 as of this entry — 5.804→5.415 — full results, plus
  deeper validation beyond mel-spectrograms (windowed cross-correlation,
  framewise spectral distance/cosine similarity over time), pending).

### Tests
137 tests total (`sonify_core/test/`, run via `pytest` from `sonify_core/`):
`test_spring_mass_parity.py` (engine correctness: fixed corners, CORDIS-ANIMA
recursion + observer readout hand-derivation, SECOND-interaction spring
topology, malformed/out-of-range node names raise), `test_spring_mass_parity_real_config.py`
(the real per-node/per-spring combination rule, synthetic fixtures only),
`test_spring_mass_synthesis.py` (each synthesis-track module imports and
runs on a tiny input; torch/jax-gated via `pytest.importorskip`),
`test_processing_model_jax.py` (JAX engine matches numpy engine exactly,
including on non-uniform per-node/per-spring params), `test_real_grid_region_and_fit.py`
(region-field broadcast correctness, one fit step produces finite
loss/gradients). No real image data or ONNX inference in the automated
suite by design — real-data runs are manual/one-off, not part of `pytest`.

### Not yet done
- The 50-step real training run (above) hadn't finished as of this entry —
  final loss, fitted parameters, rendered reconstruction, and the deeper
  similarity analysis (cross-correlation over time, framewise spectral
  distance) are a follow-up changelog entry once it completes.
- Everything in this entry is uncommitted-pending-review beyond what's
  already in git history — check `git log`/`git status` for the actual
  commit boundary.
