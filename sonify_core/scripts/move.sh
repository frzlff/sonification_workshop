#!/bin/bash

# Folder paths
b_scans_folder=$1
logs_folder=$2

# List all log files
for log_file in $logs_folder/*.csv; do
    # Extract the base name of the file
    log_base_name=$(basename "$log_file")

    # Extract the corresponding folder name from the log file name
    folder_name=$(echo "$log_base_name" | grep -o -E '._[ir][0-9]+')

    # Move the log file to the corresponding b_scans subfolder
    if [ -d "$b_scans_folder/$folder_name" ]; then
        mv "$log_file" "$b_scans_folder/$folder_name/"
    else
        echo "Corresponding folder does not exist for $log_file"
    fi
done

