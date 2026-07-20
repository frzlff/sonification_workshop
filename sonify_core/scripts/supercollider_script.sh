#!/bin/bash
# Boots the SuperCollider audio engine (sclang) with the project's distance-based
# synth definitions (../dist_sonification_main.scd).
#
# On Linux with PipeWire, scsynth's built-in JACK backend tries to open the ALSA
# device directly and collides with PipeWire, which already owns it. Installing
# the `pipewire-jack` package provides a libjack.so.0 shim that routes JACK calls
# through PipeWire instead; point LD_LIBRARY_PATH at it here so scsynth picks it
# up. If pipewire-jack isn't installed, this is skipped and scsynth falls back to
# its default JACK behavior.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPEWIRE_JACK_LIB="/usr/lib/x86_64-linux-gnu/pipewire-0.3/jack"
if [ -d "$PIPEWIRE_JACK_LIB" ]; then
    export LD_LIBRARY_PATH="$PIPEWIRE_JACK_LIB:$LD_LIBRARY_PATH"
fi

exec sclang "$SCRIPT_DIR/../dist_sonification_main.scd"
