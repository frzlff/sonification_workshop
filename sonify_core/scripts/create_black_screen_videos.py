#!/usr/bin/env python3
"""
Script to create black screen versions of videos while preserving the original audio.
This is useful for audio-only user studies where visual content should be removed.
"""

import os
import glob
import subprocess
from pathlib import Path

def get_video_duration(video_path):
    """Get the duration of a video using ffprobe."""
    cmd = [
        'ffprobe', 
        '-v', 'quiet', 
        '-show_entries', 'format=duration', 
        '-of', 'default=noprint_wrappers=1:nokey=1', 
        video_path
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except subprocess.CalledProcessError as e:
        print(f"Error getting duration for {video_path}: {e}")
        return None

def create_black_screen_video(input_video, output_video, duration=None):
    """Create a black screen video with the same audio as the input video."""
    
    if duration is None:
        duration = get_video_duration(input_video)
        if duration is None:
            print(f"Could not determine duration for {input_video}")
            return False
    
    # FFmpeg command to create black screen video with original audio
    cmd = [
        'ffmpeg',
        '-i', input_video,  # Input video (for audio)
        '-f', 'lavfi',      # Use lavfi filter
        '-i', f'color=black:size=1920x1080:duration={duration}:rate=30',  # Black video
        '-c:v', 'libx264',  # Video codec
        '-c:a', 'aac',      # Audio codec
        '-map', '1:v',      # Map black video
        '-map', '0:a',      # Map original audio
        '-shortest',        # Stop when shortest stream ends
        '-y',               # Overwrite output file
        output_video
    ]
    
    try:
        print(f"Creating black screen version: {os.path.basename(input_video)} -> {os.path.basename(output_video)}")
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"✓ Successfully created {os.path.basename(output_video)}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error processing {input_video}: {e}")
        print(f"FFmpeg stderr: {e.stderr}")
        return False

def process_directory(input_dir, output_dir=None):
    """Process all MP4 videos in a directory."""
    
    input_path = Path(input_dir)
    
    # Create output directory
    if output_dir is None:
        output_dir = input_path / "black_screen_versions"
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(exist_ok=True)
    
    # Find all MP4 files
    video_files = list(input_path.glob("*.mp4"))
    
    if not video_files:
        print(f"No MP4 files found in {input_dir}")
        return
    
    print(f"Found {len(video_files)} video files to process")
    print(f"Output directory: {output_dir}")
    print("-" * 50)
    
    successful = 0
    failed = 0
    
    for video_file in video_files:
        # Create output filename with "_black" suffix
        output_name = video_file.stem + "_black.mp4"
        output_path = output_dir / output_name
        
        if create_black_screen_video(str(video_file), str(output_path)):
            successful += 1
        else:
            failed += 1
    
    print("-" * 50)
    print(f"Processing complete!")
    print(f"✓ Successful: {successful}")
    if failed > 0:
        print(f"✗ Failed: {failed}")
    print(f"Black screen videos saved to: {output_dir}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Create black screen versions of videos with original audio")
    parser.add_argument("input_dir", help="Directory containing MP4 videos")
    parser.add_argument("-o", "--output", help="Output directory (default: input_dir/black_screen_versions)")
    parser.add_argument("--resolution", default="1920x1080", help="Resolution for black screen (default: 1920x1080)")
    parser.add_argument("--framerate", default="30", help="Frame rate for black screen (default: 30)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist")
        return 1
    
    # Check if ffmpeg is available
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Error: ffmpeg not found. Please install ffmpeg to use this script.")
        print("On macOS: brew install ffmpeg")
        return 1
    
    process_directory(args.input_dir, args.output)
    return 0

if __name__ == "__main__":
    exit(main())