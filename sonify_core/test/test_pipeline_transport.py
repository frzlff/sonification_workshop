"""
Adapter-agnostic tests for BaseIOCTSonification's excitation callbacks
(a_scan_callback, ilm_rpe_callback): they assert on *what* gets sent to
transport.ports.SoundEngineTransport, using fakes.RecordingTransport, never
on how a specific adapter (OSC, or any future sound engine) implements
sending it. No OSC socket, python-osc mock, or SonoBox process involved —
see test_osc_transport.py for OSCTransport's own OSC-specific behavior.
"""
import numpy as np
import pytest

from pipeline.base import BaseIOCTSonification
from transport.null_transport import NullTransport

from fakes import RecordingTransport


def _session(transport=None, **overrides):
    kwargs = dict(
        num_nodes_x=3, num_nodes_y=3,
        extend_roi_to_needle_tip=False, add_margin_to_roi=0,
        sep_f_components=False, static_mapping_type="dClass",
        separate_ilm=False, ranges="INCREMENTAL", simulator_path="",
        include_retina_in_ilm_rpe_drivers=False, thickness_statistic="median",
        transport=transport,
    )
    kwargs.update(overrides)
    return BaseIOCTSonification(**kwargs)


class TestDefaultTransport:
    def test_defaults_to_null_transport(self):
        session = _session()
        assert isinstance(session.transport, NullTransport)

    def test_null_transport_default_does_not_raise_on_ready_ascan(self):
        session = _session()
        session.live_state.update(node_magnitudes=np.ones(3), ready=True)
        session.a_scan_callback()  # must not raise, even with nothing to send to


class TestAScanCallback:
    def test_forwards_live_forces_to_transport(self):
        transport = RecordingTransport()
        session = _session(transport=transport, sep_f_components=True)
        forces = np.array([[1.0, 2.0]])
        session.live_state.update(node_magnitudes=forces, ready=True)

        session.a_scan_callback()

        [(args, kwargs)] = transport.calls_to("sonify_ascan")
        assert np.array_equal(args[0], forces)
        assert kwargs["separate_f_components"] is True

    def test_not_ready_sends_nothing(self):
        transport = RecordingTransport()
        session = _session(transport=transport)
        # live_state.ready defaults to False until the frame loop marks it ready.

        session.a_scan_callback()

        assert transport.calls == []


class TestIlmRpeCallback:
    def _ready_state(self, session, *, current_class=2, f_ilm=10.0, f_rpe=0.0):
        session.live_state.update(
            current_class=current_class,
            smoothed_f_ilm=f_ilm,
            smoothed_f_rpe=f_rpe,
            needle_pos=(5, 5),
            roi_bounds=(0, 0, 100, 100),
            dist_to_anatomy=0.0,
            ready=True,
        )

    def test_forwards_ramped_force_when_active_in_tissue(self):
        transport = RecordingTransport()
        session = _session(transport=transport)
        self._ready_state(session, current_class=2, f_ilm=10.0)

        session.ilm_rpe_callback()

        [(args, kwargs)] = transport.calls_to("sonify_ilm_rpe")
        # ramp=0.15 (first tick) * gain=0.4 * f_ilm=10.0
        assert kwargs["f_ilm"] == pytest.approx(0.6)
        assert kwargs["f_rpe"] == 0

    def test_class_zero_sends_nothing(self):
        transport = RecordingTransport()
        session = _session(transport=transport)
        self._ready_state(session, current_class=0, f_ilm=10.0)

        session.ilm_rpe_callback()

        assert transport.calls == []

    def test_needle_outside_roi_and_far_sends_nothing(self):
        transport = RecordingTransport()
        session = _session(transport=transport)
        session.live_state.update(
            current_class=2, smoothed_f_ilm=10.0, smoothed_f_rpe=0.0,
            needle_pos=(500, 500), roi_bounds=(0, 0, 10, 10),
            dist_to_anatomy=999.0, ready=True,
        )

        session.ilm_rpe_callback()

        assert transport.calls == []
