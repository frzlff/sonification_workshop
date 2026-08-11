"""
Shared proximity-to-anatomy math.

Used by ioct_sonification.py's proximity-driven sonification modes:
  - proximity_beep / proximity_beep_tissue_pitch (offline-synthesized beeps,
    see event_sonification.transition_cues.synthesize_proximity_cue)
  - sonobox_proximity_rate (SonoBox's own live excitation cadence, see
    pipeline.base.VariableRateIOCTSonifier.sonobox_proximity_rate_ascan_provider)

Keeping this math in one place means "distance to ILM/RPE" and "beep rate for
a given distance" mean exactly the same thing everywhere they're used, whether
the sound is an offline-synthesized beep or the SonoBox physical model's
excitation cadence.

Anatomical region model (needle tip relative to the ILM/RPE spline lines):

    vitreous  --ILM-->  ILM  --(retina)-->  RPE  --(crossed)-->  RPE (deeper)

`classify_region` collapses this into four labels: "vitreous", "ILM", "retina",
"RPE" (the last one also covers "past RPE" — callers that need to know how far
past should look at the signed `dist_to_rpe` directly, which goes negative
once the tip has crossed).
"""
from __future__ import annotations

import numpy as np

VITREOUS = "vitreous"
ILM = "ILM"
RETINA = "retina"
RPE = "RPE"


def signed_distances_to_boundaries(needle_tip_pos, ilm_line, rpe_line):
    """
    Signed pixel distance from the needle tip to the ILM and RPE boundaries at
    the tip's x-column. Positive = tip is still above (before) the boundary;
    negative = tip has passed it. Returns (dist_to_ilm, dist_to_rpe), each
    float('inf') if undetermined (no tip, or NaN boundary at that column).
    """
    if needle_tip_pos[0] is None or needle_tip_pos[1] is None:
        return float("inf"), float("inf")

    tip_x = int(np.clip(needle_tip_pos[0], 0, len(ilm_line) - 1))
    tip_y = float(needle_tip_pos[1])

    ilm_y = ilm_line[tip_x] if not np.isnan(ilm_line[tip_x]) else None
    rpe_y = rpe_line[tip_x] if not np.isnan(rpe_line[tip_x]) else None

    dist_to_ilm = float(ilm_y - tip_y) if ilm_y is not None else float("inf")
    dist_to_rpe = float(rpe_y - tip_y) if rpe_y is not None else float("inf")
    return dist_to_ilm, dist_to_rpe


def classify_region(dist_to_ilm: float, dist_to_rpe: float, tolerance: float = 10.0) -> str:
    """
    Map signed ILM/RPE distances to a coarse anatomical region label.
    Mirrors the thresholds originally in
    DistanceBasedIOCTSonifier.detect_anatomical_region.
    """
    if not np.isfinite(dist_to_ilm):
        return VITREOUS  # undetermined -> treat as "not yet in tissue"

    if dist_to_ilm > tolerance:
        return VITREOUS
    if abs(dist_to_ilm) <= tolerance:
        return ILM
    if np.isfinite(dist_to_rpe) and dist_to_rpe > tolerance:
        return RETINA
    return RPE


def calculate_distance_to_next_layer(needle_tip_pos, ilm_line, rpe_line, anatomical_region):
    """
    Unsigned distance (pixels) to the next layer in the direction of travel:
    to the ILM while in the vitreous, to the RPE while in the retina, 0 once
    sitting at a boundary. Returns (distance, target_layer_name).
    """
    dist_to_ilm, dist_to_rpe = signed_distances_to_boundaries(needle_tip_pos, ilm_line, rpe_line)

    if anatomical_region == VITREOUS and np.isfinite(dist_to_ilm):
        return max(0.0, dist_to_ilm), "ILM"
    if anatomical_region == RETINA and np.isfinite(dist_to_rpe):
        return max(0.0, dist_to_rpe), "RPE"
    if anatomical_region in {ILM, RPE}:
        return 0.0, anatomical_region

    return float("inf"), "none"


def map_distance_to_pulse_rate(
    distance: float,
    *,
    max_distance: float = 100.0,
    min_freq: float = 4.0,
    max_freq: float = 50.0,
    min_distance: float = 20.0,
) -> float:
    """
    Closer -> faster beeping. The base rate curve shared by every
    proximity-driven sonification mode (see module docstring).
    """
    if not np.isfinite(distance):
        return min_freq
    normalized_distance = (distance - min_distance) / (max_distance - min_distance)
    frequency = max_freq - (normalized_distance * (max_freq - min_freq))
    return max(min_freq, frequency)


def _logistic(x: float) -> float:
    # Clip to avoid overflow in exp() for very large |x|; result is unaffected
    # since logistic() saturates to 0/1 well before this range anyway.
    x = float(np.clip(x, -60.0, 60.0))
    return 1.0 / (1.0 + np.exp(-x))


def map_state_to_loudness(
    region: str,
    dist_to_ilm: float,
    dist_to_rpe: float,
    *,
    min_distance: float = 20.0,
    max_distance: float = 100.0,
    quiet_gain: float = 0.06,
    plateau_gain: float = 1.0,
    rpe_falloff_distance_px: float = 12.0,
    sigmoid_center_px: float = 55.0,
    sigmoid_steepness_px: float = 18.0,
) -> float:
    """
    Loudness envelope shared by every proximity-driven mode:
      - vitreous: quiet_gain -> plateau_gain via a logistic (sigmoid) curve in
        dist_to_ilm, centered at sigmoid_center_px from the ILM. Unlike a
        linear ramp over the full min/max distance (too gradual to hear) or
        an overly steep sigmoid (a near-silent-then-sudden-jump — perceived
        as "crass"), these defaults (center=55px, steepness=18px) spread the
        rise smoothly across most of the vitreous approach: audible even at
        max_distance (~13%), climbing steadily, reaching ~93% by the
        classify_region tolerance (10px) before handing off to the flat
        plateau below — so the ILM crossing still reads as the point where it
        settles at full volume, without the approach itself being a flat,
        inaudible crawl.
      - ILM / retina: held at plateau_gain (the "safe to be here, listen closely" zone).
      - RPE (at or past): drops off quickly (exponential in penetration depth)
        past the RPE crossing — a "you've gone too far" cue.

    Purely a function of the current signed distances (no time-history), so it
    stays correct regardless of needle speed or direction changes.
    """
    if region == VITREOUS:
        if not np.isfinite(dist_to_ilm):
            return quiet_gain
        norm = _logistic((sigmoid_center_px - dist_to_ilm) / max(sigmoid_steepness_px, 1e-6))
        return quiet_gain + (plateau_gain - quiet_gain) * norm

    if region in (ILM, RETINA):
        return plateau_gain

    # RPE or deeper: dist_to_rpe <= 0 once crossed.
    depth_past = max(0.0, -dist_to_rpe) if np.isfinite(dist_to_rpe) else 0.0
    return plateau_gain * float(np.exp(-depth_past / rpe_falloff_distance_px))


def map_state_to_pulse_rate(
    region: str,
    dist_to_ilm: float,
    dist_to_rpe: float,
    *,
    min_distance: float = 20.0,
    max_distance: float = 100.0,
    min_freq: float = 4.0,
    max_freq: float = 50.0,
) -> float:
    """
    Beep-rate companion to map_state_to_loudness: faster as the tip approaches
    the ILM (from the vitreous), or the RPE (once past the ILM). Past the RPE,
    continues to track abs(dist_to_rpe) so the beep also slows back down as the
    cue fades out via map_state_to_loudness — both signal "danger has passed."
    """
    if region == VITREOUS:
        rate_distance = dist_to_ilm
    else:
        rate_distance = dist_to_rpe

    if np.isfinite(rate_distance):
        rate_distance = abs(rate_distance)

    return map_distance_to_pulse_rate(
        rate_distance, max_distance=max_distance, min_freq=min_freq, max_freq=max_freq, min_distance=min_distance,
    )


def map_rpe_relative_pulse_rate(
    region: str,
    dist_to_ilm: float,
    dist_to_rpe: float,
    *,
    min_distance: float = 20.0,
    max_distance: float = 100.0,
    min_freq: float = 4.0,
    max_freq: float = 50.0,
) -> float:
    """
    The "sonobox_proximity_rate" mode's excitation-rate mapping (SonoBox's own
    excitation cadence), also used by proximity_beep/proximity_beep_tissue_pitch.

    While still in the vitreous there's no ILM/RPE reference frame yet, so
    this behaves like map_state_to_pulse_rate — absolute distance to the ILM.

    Once past the ILM, rate is driven by *relative* depth toward the RPE:
    dist_to_rpe as a fraction of the local ILM-to-RPE thickness (dist_to_rpe
    - dist_to_ilm at the current column), rather than an absolute pixel
    distance — so a thin and a thick patch of retina produce the same rate
    curve. This lands at ~min_freq right after crossing the ILM (relative
    depth ~1, "reasonable threshold to the retina") and ramps to max_freq at
    the RPE (relative depth ~0). Past the RPE it stays pinned at max_freq;
    map_state_to_loudness handles "gone too far" via its own falloff.
    """
    if region == VITREOUS:
        return map_distance_to_pulse_rate(
            dist_to_ilm, max_distance=max_distance, min_freq=min_freq, max_freq=max_freq, min_distance=min_distance,
        )

    total_thickness = dist_to_rpe - dist_to_ilm  # ILM-to-RPE distance at this column
    if not np.isfinite(total_thickness) or total_thickness <= 0 or not np.isfinite(dist_to_rpe):
        return max_freq

    relative_to_rpe = float(np.clip(dist_to_rpe / total_thickness, 0.0, 1.0))
    return min_freq + (max_freq - min_freq) * (1.0 - relative_to_rpe)
