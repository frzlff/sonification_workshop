import json
import os
import glob
import matplotlib.pyplot as plt
import numpy as np
import librosa
import librosa.display

PATH = "runs/systematic"
PATH = "/Users/luisreyes/Sonify/SonifyOCT/utilities/runs/videos_new/dist"
PATH = "/Users/luisreyes/Sonify/SonifyOCT/utilities/runs/videos_new"
runs = glob.glob(PATH + "/*")

for run in runs:
    path_recording = os.path.join(run, "recording.wav")
    path_enhanced = os.path.join(run, "recording_ace.wav")
    path_mp4 = os.path.join(run, "simulation_video.mp4")
    out_name = os.path.join(run, "merged_raw.mp4")
    out_name_ace = os.path.join(run, "merged_ace.mp4")
    out_name_web = os.path.join(run, "merged_raw_web.mp4")
    out_name_ace_web = os.path.join(run, "merged_ace_web.mp4")
    
    if os.path.exists(path_recording) and os.path.exists(path_mp4):
        # Merge original audio with video
        command = f'ffmpeg -y -i "{path_mp4}" -i "{path_recording}" -c:v copy -c:a aac -map 0:v:0 -map 1:a:0 -shortest "{out_name}"'
        os.system(command)
    if os.path.exists(path_enhanced) and os.path.exists(path_mp4):
        # Merge enhanced audio with video
        command = f'ffmpeg -y -i "{path_mp4}" -i "{path_enhanced}" -c:v copy -c:a aac -map 0:v:0 -map 1:a:0 -shortest "{out_name_ace}"'
        os.system(command)

    # Re-encode merged videos for HTML compatibility
    if os.path.exists(out_name):
        command = f'ffmpeg -y -i "{out_name}" -c:v libx264 -c:a aac -strict experimental "{out_name_web}"'
        os.system(command)
    if os.path.exists(out_name_ace):
        command = f'ffmpeg -y -i "{out_name_ace}" -c:v libx264 -c:a aac -strict experimental "{out_name_ace_web}"'
        os.system(command)

    
