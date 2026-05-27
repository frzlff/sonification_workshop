#!/bin/bash

# Check if an argument was provided
if [ "$#" -ne 1 ]; then
    echo "You must provide a file path as an argument."
    exit 1
fi

# Get the current timestamp
TIMESTAMP=$(date +%s)

# Path to the new workspace file
NEW_WORKSPACE="/tmp/Workspace_${TIMESTAMP}.iws"

# Replace "$FILENAME$" with the provided path in Workspace.iws and save to the new location
sed "s/\$FILENAME\$/$1/g" Workspace.iws > "${NEW_WORKSPACE}"

# Launch ImFusionSuite with the new workspace file
ImFusionSuite "${NEW_WORKSPACE}"

