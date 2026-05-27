#!/bin/bash

# Directory where the files are currently moved
SRC_DIR="test"

# Original directory
DEST_DIR="train"

# Find all insertion directories and move them back
DIRS_TO_MOVE=$(find $SRC_DIR -mindepth 2 -type d)

# Move the directories
for DIR in $(echo "$DIRS_TO_MOVE"); do
    # Create original directory if it doesn't exist
    mkdir -p "$DEST_DIR/$(dirname "${DIR#$SRC_DIR/}")"
    # Move the directory back
    mv "$DIR" "$DEST_DIR/$(dirname "${DIR#$SRC_DIR/}")"
done

