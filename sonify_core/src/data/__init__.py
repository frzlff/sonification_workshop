"""
Training data behind a shared interface (see ports.py), so a training loop
doesn't care whether an example's excitation/target come from disk, from
running another model right now, or (on a GPU cluster) from a remote store
— only that it can `get(example_id)` a TrainingExample.

    ports.py               TrainingExample, DataSource Protocol.
    filesystem_source.py    FilesystemDataSource — precomputed (excitation, target)
                            pairs already lying around on disk.
    live_model_source.py    LiveModelDataSource — generates its target by running
                            a models.ports.SonificationModel forward right now
                            (e.g. SonoboxModel as the ground-truth target generator
                            for DiffSpringMassModel training).

A remote/object-store DataSource (for training on a GPU cluster separate
from wherever SonoBox itself runs) is a natural third implementation but
isn't built here — there's no remote protocol to build against yet. Nothing
in models/ or a training script needs to change to add one: it only needs
to satisfy DataSource.
"""
