# Changelog

Newest first. Not a release changelog — a running record of what's been
built, for picking work back up across sessions.

## 2026-08-16 — Split into three repositories

This repo had grown three unrelated purposes, and the coupling between them
was making each one harder to work on. They are now three repos, one purpose
each (see README's "Related repositories"):

- **`ioct_sonification`** (this one) — sonifying OCT B-scan sequences with
  SonoBox. Unchanged apart from the removals below.
- **`diff_spring_mass`** — everything that was in `src/diff_spring_mass/`,
  `src/models/` and `src/data/`, plus the `sonification-scaffold` skill and
  the full record of the `pinode_research` work (the previous contents of
  this CHANGELOG, which were entirely about that track, moved with it).
- **`sonobox_playground`** — `bench/`, `scripts/run_uniform_grid_sonobox.py`,
  `SonoboxModel`, and a copy of `processing_sonobox/`.

**Removed from here**: `sonify_core/src/{diff_spring_mass,models,data}/`,
`bench/`, `sonify_core/scripts/run_uniform_grid_sonobox.py`,
`.claude/skills/sonification-scaffold/`, and their tests.
`requirements.txt` drops `jax`, `optax` and `torch` as a result.

**Added here**: `sonify_core/scripts/export_real_config.py`. `diff_spring_mass`
needs a real session's actual per-node mass / per-spring stiffness+damping /
excitation to fit against, and reconstructing those requires driving the live
tracking+segmentation pipeline — the single dependency that used to drag the
whole OCT stack (opencv, onnxruntime, scikit-learn, python-osc) into an
otherwise pure numpy/JAX package. The reconstruction stays here, next to the
`OSCTransport.set_sonification_params` combination rule its `_spring_params`
mirrors line for line, and now writes an artifact (`son_config.json` +
`real_config.npz`) instead of returning live Python objects. What crosses the
repo boundary is data, not code. The old
`test_diff_spring_mass_real_config.py` moved to `test_export_real_config.py`
with it and gained a `grid_dims` test.

Test counts after the split: 124 here, 56 in `diff_spring_mass`, 56 in
`sonobox_playground` (`osc_transport`/`osc_raw_client`/`processing_utils`
tests are duplicated, matching the duplicated modules).
