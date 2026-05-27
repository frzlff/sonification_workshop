from pathlib import Path
import shutil
import subprocess
import sys

import regex

def convert_wav_to_mp3_320k(input_wav, output_mp3):
    """Convert WAV file to MP3 at 320 kbps using ffmpeg"""
    try:
        # Check if ffmpeg is available
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("ffmpeg not found. Install with: brew install ffmpeg")
        return False
    
    try:
        # Convert to MP3 at 320 kbps
        cmd = [
            "ffmpeg", "-i", str(input_wav),
            "-b:a", "320k",  # 320 kbps bitrate
            "-y",  # overwrite output file if exists
            str(output_mp3)
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error converting {input_wav} to MP3: {e}")
        return False

def reencode_video_for_html(input_mp4, output_mp4):
    """Re-encode MP4 for HTML compatibility using ffmpeg"""
    try:
        # Check if ffmpeg is available
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("ffmpeg not found. Install with: brew install ffmpeg")
        return False
    
    try:
        # Re-encode for HTML compatibility
        cmd = [
            "ffmpeg", "-i", str(input_mp4),
            "-c:v", "libx264",  # x264 codec
            "-c:a", "aac",      # AAC audio
            "-strict", "experimental",
            "-y",  # overwrite output file if exists
            str(output_mp4)
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error re-encoding {input_mp4} for HTML: {e}")
        return False

# PATH = "/Users/luisreyes/Sonify/SonifyOCT/utilities/runs/us_new/10fps"
PATH = "/Users/luisreyes/Sonify/SonifyOCT/utilities/runs/videos_new/dist"
# PATH = "/Users/luisreyes/Sonify/SonifyOCT/utilities/runs/videos_new"
base = Path(PATH)

for folder in base.glob("*_injection_*"):
    # Get the injection number from injection_xxx
    name = regex.search(r"injection_\d+", folder.name)
    if name:
        name = name.group(0)
    video = folder / "merged_raw.mp4"
    audio = folder / "recording.wav"
    if video.exists():
        target = base / f"{name}.mp4"
        target_web = base / f"{name}_web.mp4"
        target_audio = base / f"distance_{name}.mp3"
        shutil.copy(video, target)  # use shutil.move(...) to move instead
        
        # Re-encode video for HTML compatibility
        if reencode_video_for_html(target, target_web):
            print(f"Re-encoded {target} for HTML compatibility: {target_web}")
        else:
            print(f"Failed to re-encode {target}")
        
        # Convert WAV to MP3 at 320 kbps
        if audio.exists():
            if convert_wav_to_mp3_320k(audio, target_audio):
                print(f"Converted {audio} to MP3 at 320 kbps: {target_audio}")
            else:
                print(f"Failed to convert {audio}")
        else:
            print(f"Audio file not found: {audio}")
