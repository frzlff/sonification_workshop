#!/bin/bash
# Compile and run ForwardPassBenchmark.java against the exported SonoBox
# build's jars (built once, not part of the sketch itself -- see
# ForwardPassBenchmark.java's header for why this lives outside
# processing_sonobox/). Requires processing_sonobox/ to have been exported
# at least once (File -> Export Application in Processing), so
# processing_sonobox/linux-amd64/lib/{SonoBox,miPhysics}.jar exist.
#
# Usage: ./run_bench.sh [n_steps]   (default 1,960,686 -- matches the real
#                                     injection_000 session length)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
LIB="$REPO_ROOT/processing_sonobox/linux-amd64/lib"
JAVA_HOME_DIR="$REPO_ROOT/processing_sonobox/linux-amd64/java"

if [ ! -f "$LIB/SonoBox.jar" ] || [ ! -f "$LIB/miPhysics.jar" ]; then
    echo "Missing $LIB/SonoBox.jar or miPhysics.jar -- export the Processing sketch first" >&2
    exit 1
fi

JAVAC="$JAVA_HOME_DIR/bin/javac"
JAVA="$JAVA_HOME_DIR/bin/java"
[ -x "$JAVAC" ] || { JAVAC=javac; JAVA=java; }  # fall back to system JDK if the bundled one isn't there

"$JAVAC" -cp "$LIB/SonoBox.jar:$LIB/miPhysics.jar" -d "$SCRIPT_DIR" "$SCRIPT_DIR/ForwardPassBenchmark.java"
"$JAVA" -cp "$SCRIPT_DIR:$LIB/SonoBox.jar:$LIB/miPhysics.jar" ForwardPassBenchmark "$@"
rm -f "$SCRIPT_DIR"/*.class
