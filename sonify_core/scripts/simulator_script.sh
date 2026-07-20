#!/bin/bash
# Runs the exported SonoBox Processing application.
# Export first: Processing → File → Export Application → Linux (64-bit)
# That creates processing_sonobox/linux-amd64/processing_sonobox.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$SCRIPT_DIR/../../processing_sonobox/linux-amd64/processing_sonobox"