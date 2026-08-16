"""
Adapters + ports for everything the sonification pipeline talks to over a
wire or a model: the sound engine (SoundEngineTransport) and the
segmentation model (SegmentationBackend). See ports.py for the interfaces
pipeline/base.py, pipeline/loop.py, and ioct_sonification.py depend on.

    ports.py              SoundEngineTransport / SegmentationBackend Protocols.
    osc_transport.py       OSCTransport — talks to SonoBox over OSC.
    osc_raw_client.py      OSC_Transmitt_Process — raw per-message OSC sender OSCTransport wraps.
    null_transport.py      NullTransport — no-op default (sessions that never send anything).
    onnx_segmentation.py   OnnxSegmentationBackend — the ONNX B-scan model.

Swapping in a different sound engine (e.g. the differentiable JAX physics
engine in the diff_spring_mass repo) or segmentation model means adding a new
class here that implements the matching Protocol and passing an instance of
it in — pipeline code never imports a concrete adapter itself.
"""
