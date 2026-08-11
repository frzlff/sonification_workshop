---
name: sonification-scaffold
description: Use when the user asks to "create a new model", "add a new sonification model", "scaffold a model", "create a new source", "add a new data source", or "scaffold a data source" in this repository (ioct_sonification / sonify_core). Generates placeholder scaffolding for a new models.ports.SonificationModel (optionally TrainableSonificationModel) implementation, following the diff_spring_mass/ + models/diff_spring_mass_model.py pattern, or a new data.ports.DataSource implementation, following data/filesystem_source.py / data/live_model_source.py — matching this repo's established naming conventions and test style.
---

# Sonification model / data-source scaffolding

This repo (`sonify_core/src/`) lets any sonification approach plug in behind
two small Protocols, so trying a new one means writing a new class, not
touching `pipeline/` or a training script:

- `models.ports.SonificationModel` — `forward(excitation) -> AudioSignal`.
  `models.ports.TrainableSonificationModel` extends it with
  `loss`/`fit_step`/`parameters`, for models that are differentiable.
- `data.ports.DataSource` — `list_ids()` / `get(example_id) -> TrainingExample`.

Read `sonify_core/src/models/ports.py` and `sonify_core/src/data/ports.py`
first — they're short and are the actual contract everything below must
satisfy. Read README.md's "Models & training" section for the worked
example of how a model and a source compose.

This skill only produces **scaffolding**: correct imports, correct
Protocol-satisfying method signatures, real docstrings, and a passing
placeholder test suite. It does not invent the model's actual physics/ML/
sonification logic, or a source's actual storage backend — those are
domain decisions only the user can make. Placeholder bodies raise
`NotImplementedError("TODO: ...")` with a specific, actionable message, not
silently return fake data.

## Adding a new model

Ask the user (if not already stated): a short name for the model
(`snake_case`, e.g. `spectral_lstm`), and whether it's trainable
(differentiable — implements `TrainableSonificationModel`) or forward-only
like SonoBox (implements only `SonificationModel`).

1. **If the model needs its own implementation package** (anything beyond a
   thin wrapper over something that already exists, e.g. `transport/`) —
   most models will: create `sonify_core/src/<name>/__init__.py` with a
   module docstring in the style of `diff_spring_mass/__init__.py` —
   state up front whether this is forward-only or forward+inverse, and list
   what each submodule will do. Add placeholder submodule(s) (e.g.
   `<name>/model.py`) with function/class stubs and `NotImplementedError`
   bodies — don't guess at the algorithm.

   Skip this step for a model that's purely a wrapper around existing
   machinery (like `SonoboxModel` wraps `transport/` with no
   `sonify_core/src/sonobox/` package of its own).

2. **Create the wrapper**: `sonify_core/src/models/<name>_model.py`,
   class `<Name>Model` (PascalCase). Pattern-match
   `models/diff_spring_mass_model.py` (trainable) or
   `models/sonobox_model.py` (forward-only):
   - `__init__` takes whatever config/topology the model needs as
     constructor args — document each one.
   - `forward(self, excitation) -> AudioSignal` — required. Docstring must
     state what `excitation`'s shape/type is *for this model specifically*
     (ports.py deliberately leaves this untyped — every model documents its
     own).
   - If trainable, also: `loss(self, excitation, target: AudioSignal) -> float`,
     `fit_step(self, excitation, target: AudioSignal) -> float` (one
     optimizer step, returns the pre-update loss), `parameters(self) -> Any`.
   - Real logic bodies raise `NotImplementedError("TODO: <specific next step>")`
     — e.g. `"TODO: run <name>'s forward simulation and return an AudioSignal"`
     — not `pass` or a fabricated return value.

3. **Update `sonify_core/src/models/__init__.py`**'s module listing to add
   the new file, one line, matching the existing entries' format.

4. **Add tests**: `sonify_core/test/test_<name>_model.py`, pattern-matching
   `test_sonobox_model.py` / `test_diff_spring_mass_model.py`:
   - A `TestProtocolConformance` class asserting
     `isinstance(model, SonificationModel)` (and `TrainableSonificationModel`
     if applicable) — this must pass even with placeholder bodies, since
     Protocol conformance only checks method signatures exist.
   - One test per real method, marked
     `@pytest.mark.skip(reason="TODO: implement <Name>Model.forward — see models/<name>_model.py")`
     until the real logic lands, so the suite collects and stays green
     rather than failing on placeholders.
   - If the model has fakeable dependencies (a transport, another model),
     use `test/fakes.py`'s existing fakes or add a new minimal fake there
     rather than mocking a third-party library directly.

5. **Update README.md**: add the model to "Models & training"'s bullet list
   under `SonificationModel`/`TrainableSonificationModel`, and add its
   package (if any) + `models/<name>_model.py` to the module map.

## Adding a new source

Ask the user (if not already stated): a short name (`snake_case`, e.g.
`s3`), and where its examples actually come from (this determines the
constructor args and what `get()`'s placeholder needs to eventually do).

1. **Create** `sonify_core/src/data/<name>_source.py`, class
   `<Name>DataSource` (PascalCase). Pattern-match
   `data/filesystem_source.py` / `data/live_model_source.py`:
   - `__init__` takes whatever's needed to reach the source (a directory, a
     client/connection, credentials — whatever's appropriate; don't invent
     a specific remote protocol the user hasn't specified).
   - `list_ids(self) -> list[str]` and `get(self, example_id: str) -> TrainingExample`
     — required; `get` must raise `KeyError` for an unknown id (matches
     `DataSource`'s documented contract, checked by existing tests' pattern).
   - Placeholder bodies raise `NotImplementedError("TODO: ...")` with a
     specific next step (e.g. `"TODO: fetch {example_id} from the remote
     store and decode it into a TrainingExample"`).

2. **Update `sonify_core/src/data/__init__.py`**'s module listing.

3. **Add tests**: `sonify_core/test/test_<name>_source.py`, pattern-matching
   `test_data_sources.py`:
   - A `test_satisfies_data_source_protocol` test
     (`isinstance(source, DataSource)`).
   - `@pytest.mark.skip(reason="TODO: ...")` placeholders for `get`/`list_ids`
     behavior until the real backend lands.

4. **Update README.md**: add the source to "Models & training"'s
   `DataSource` bullet list and the module map.

## After scaffolding

Run `cd sonify_core && conda activate ioct_sonification && pytest -q` and
confirm the suite is still green (placeholders skipped, not failing) before
reporting the scaffold as done. Tell the user exactly which files have
`NotImplementedError`/`skip` placeholders left to fill in.
