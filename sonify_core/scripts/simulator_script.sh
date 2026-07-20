#!/bin/bash
# Runs the exported SonoBox Processing application.
# Export first: Processing → File → Export Application → Linux (64-bit)
# That creates processing_sonobox/linux-amd64/processing_sonobox.
#
# SonoBox's audio engine (JavaSound) always opens a real system audio output
# and plays sound in real time as it synthesizes — the WAV recording comes
# from a separate internal tap on the same computed samples, independent of
# what's actually audible. Setting PULSE_SINK to a null sink does NOT reliably
# stop this: PipeWire/PulseAudio's stream-restore module remembers this specific
# app's last-used sink by name ("PipeWire ALSA [java]") and reconnects it there
# regardless of the env var. So instead, poll for that sink-input right after
# launch and mute it directly — reliable regardless of which sink it lands on.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"$SCRIPT_DIR/../../processing_sonobox/linux-amd64/processing_sonobox" &
SONOBOX_PID=$!

if command -v pactl >/dev/null 2>&1; then
    (
        for _ in $(seq 1 100); do  # up to ~10s
            sleep 0.1
            IDS=$(pactl list sink-inputs 2>/dev/null | awk '
                /^Sink Input #/ { id = $3; sub("#", "", id) }
                /application\.name = "PipeWire ALSA \[java\]"/ { print id }
            ')
            if [ -n "$IDS" ]; then
                for id in $IDS; do
                    pactl set-sink-input-mute "$id" 1 2>/dev/null
                done
                break
            fi
        done
    ) &
fi

wait "$SONOBOX_PID"