"""
Differentiable spring-mass modeling: SonoBox's mass-spring physics,
reimplemented so it can be simulated forward AND fit backward (unlike
SonoBox itself, which only implements the forward path). Two halves, in one
package because the second is built directly on the first (see
fit_real_topology.py's `from .processing_model_jax import simulate_jax`):

Forward (the verified simulator):
    processing_model.py      — numpy CORDIS-ANIMA reimplementation, built from
                               processing_sonobox/'s Processing/Java source +
                               the miPhysics library, not from the JSON schema
                               alone. This is the ground-truth reference other
                               engines are checked against.
    processing_model_jax.py  — differentiable JAX port (checkpointed
                               jax.lax.scan), verified to match
                               processing_model.py to ~1e-11. Topology
                               (grid/springs/drivers/listeners) is plain numpy
                               setup; only the per-sample physics recursion is
                               JAX, so it's what a training loop backprops
                               through.
    real_config.py           — reconstructs a REAL session's actual per-node
                               mass / per-spring stiffness+damping / real
                               excitation for a given OCT sequence folder, by
                               calling the same sonify_core functions a live
                               session calls (not by reimplementing
                               tracking/segmentation/classification).
    parity_and_timing.py     — numpy benchmark/demo runner.

Inverse (fitting a model to a target recording):
    explicit_system.py       — 1D toy chain, KNOWN/trusted material-region
                               layout, PyTorch (modal_synthesis_fit.py) or
                               JAX (jax_modal_fit.py) fitting target.
    jax_modal_fit.py         — preferred: fits the 1D chain via linear/FFT
                               modal-superposition synthesis (JAX).
    modal_synthesis_fit.py   — same idea, PyTorch.
    siren_pinn_fit.py        — SIREN-PINN fit, for cases the modal assumption
                               (linear, time-invariant) breaks.
    real_grid_region.py      — the real_grid_region.py analogue of
                               explicit_system.py for the REAL grid topology
                               (processing_model_jax.simulate_jax) instead of
                               the 1D chain: known/trusted per-node/per-spring
                               tissue-class assignment (from real_config's
                               extract_real_system), only the per-class
                               (mass, stiffness, damping) triples trainable.
    fit_real_topology.py     — the training loop for real_grid_region.py:
                               fits per-class parameters to a real recording,
                               driven by the real excitation schedule (both
                               from real_config.py), through
                               processing_model_jax.simulate_jax.
    stability_analysis.py    — checks a fitted system's pole margins /
                               resonant loudness / Floquet stability.
    render_and_analyze.py    — exports wav + mel-spectrogram comparisons.

See models.diff_spring_mass_model.DiffSpringMassModel for the
TrainableSonificationModel wrapper around real_grid_region.py +
fit_real_topology.py's real-topology fit — that's the object other code
(training scripts, data.DataSource-driven runs) should generally use rather
than calling render()/fit() here directly.
"""
