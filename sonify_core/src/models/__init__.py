"""
Sonification models behind a shared forward/train interface (see ports.py),
so trying out a different approach means writing a new class, not touching
pipeline/ or a training script.

    ports.py                    SonificationModel / TrainableSonificationModel Protocols, AudioSignal.
    sonobox_model.py             SonoboxModel — forward-only (SonoBox itself has no gradient to give back).
    diff_spring_mass_model.py    DiffSpringMassModel — trainable, wraps diff_spring_mass/'s
                                 real-topology differentiable simulator + fitting loop.

See data/ for the matching DataSource abstraction (where a model's target
audio comes from — filesystem, a live SonoboxModel forward pass, or later a
remote store), and README.md's "Models & training" section for how these
compose.
"""
