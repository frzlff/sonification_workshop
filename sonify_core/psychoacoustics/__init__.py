"""
Sonification-mode synthesis for the physics-based iOCT pipeline.

Modules:
    generate_cue     — low-level tone/envelope building blocks (amplitude
                       transients, pitch sweeps, proximity gain rolloff).
    proximity_cues   — shared distance-to-ILM/RPE math: region classification,
                       pulse-rate and loudness mappings. Used by both the
                       offline proximity_beep* modes here and SonoBox's own
                       live "sonobox_proximity_rate" excitation.
    transition_cues  — synthesis for every named sonification mode (see
                       ALL_SONIFICATION_MODES): transition_transient,
                       transition_earcon, proximity_beep, proximity_beep_tissue_pitch.
    cue_pipeline     — orchestrates a full run: renders every mode and mixes
                       each into its own audio/video (synthesize_all_sonification_modes).
"""
