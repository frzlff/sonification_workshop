import numpy as np
import matplotlib.pyplot as plt
import librosa
import json
from matplotlib.patches import Rectangle
import seaborn as sns

# Set up the plot style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# File paths
audio_path = "/Users/luisreyes/Sonify/SonifyOCT/utilities/runs/physics_based_b_i17_inference_22_02_2026_22_15_51/recording.wav"
class_changes_path = "/Users/luisreyes/Sonify/SonifyOCT/utilities/runs/physics_based_b_i17_inference_22_02_2026_22_15_51/class_changes_log.json"

# Define class colors as requested
class_colors = {
    0: '#808080',  # Gray
    2: '#8A2BE2',  # Purple (BlueViolet)
    3: '#32CD32',  # Green (LimeGreen)
    4: '#FF8C00'   # Orange (DarkOrange)
}

class_labels = {
    0: 'Class 0',
    2: 'Class 2', 
    3: 'Class 3',
    4: 'Class 4'
}

def load_audio_data(audio_path):
    """Load audio file and return waveform and sample rate"""
    try:
        y, sr = librosa.load(audio_path, sr=None)
        return y, sr
    except Exception as e:
        print(f"Error loading audio: {e}")
        return None, None

def load_class_changes(class_changes_path):
    """Load class changes from JSON file"""
    try:
        with open(class_changes_path, 'r') as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"Error loading class changes: {e}")
        return None

def create_class_segments(class_changes, total_duration, start_time=0.0):
    """Create segments with start time, end time, and class"""
    segments = []
    
    # Start with class 0 from beginning
    current_class = 0
    current_time = start_time
    
    # Process each change
    for change in class_changes['changes']:
        # End current segment
        if current_time < change['time_seconds']:
            segments.append({
                'start': current_time,
                'end': change['time_seconds'],
                'class': current_class
            })
        
        # Update for next segment
        current_class = change['to_class']
        current_time = change['time_seconds']
    
    # Add final segment if needed
    if current_time < start_time + total_duration:
        segments.append({
            'start': current_time,
            'end': start_time + total_duration,
            'class': current_class
        })
    
    return segments

def plot_audio_with_classes():
    """Create a clean waveform diagram with class-based color segmentation"""
    # Load data
    print("Loading audio data...")
    y, sr = load_audio_data(audio_path)
    if y is None or sr is None:
        return
    
    print("Loading class changes...")
    class_changes = load_class_changes(class_changes_path)
    if class_changes is None:
        return
    
    # Trim audio to a 10-second window starting at 2 seconds
    max_duration = 10.0
    shift_time = 2.0
    total_duration = len(y) / sr
    if total_duration > shift_time + max_duration:
        start_time = shift_time
        start_sample = int(start_time * sr)
        end_sample = start_sample + int(max_duration * sr)
        y = y[start_sample:end_sample]
        duration = len(y) / sr
        time_axis = np.arange(len(y)) / sr + start_time
    else:
        duration = total_duration
        time_axis = np.arange(len(y)) / sr
        start_time = 0.0

    # Filter class changes to those within the trimmed window
    segments = create_class_segments(class_changes, duration, start_time)

    # Create the plot - single clean diagram
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))

    # Overlay: draw each segment as a semi-transparent rectangle with overlap only forward
    overlay_width = 0.25  # seconds to extend each segment forward for smooth transitions
    y_min, y_max = np.min(y), np.max(y)
    for segment in segments:
        color = class_colors.get(segment['class'], '#CCCCCC')
        start = segment['start']
        end = min(segment['end'] + overlay_width, start_time + duration)
        rect = Rectangle((start, y_min), end - start, y_max - y_min,
                         color=color, alpha=0.15, zorder=1)
        ax.add_patch(rect)

    # Plot waveform
    ax.plot(time_axis, y, color='black', linewidth=0.3, alpha=0.9, zorder=2)

    # Remove all axes, labels, and decorations for clean diagram
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    
    # Remove any padding
    plt.tight_layout()
    plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0, hspace=0)
    
    # Print summary information
    print(f"\n=== Audio Analysis Summary ===")
    print(f"Total Duration: {duration:.2f} seconds")
    print(f"Sample Rate: {sr} Hz")
    print(f"Total Class Changes: {len(class_changes['changes'])}")
    print(f"Classes Present: {sorted(set(s['class'] for s in segments))}")
    
    print(f"\n=== Class Distribution ===")
    for cls in sorted(set(s['class'] for s in segments)):
        total_time = sum(s['end'] - s['start'] for s in segments if s['class'] == cls)
        percentage = (total_time / duration) * 100
        print(f"Class {cls}: {total_time:.2f}s ({percentage:.1f}%)")
    
    plt.show()
    
    # Save the clean diagram
    output_path = audio_path.replace('.wav', '_clean_waveform_diagram.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0)
    print(f"\nClean waveform diagram saved to: {output_path}")

if __name__ == "__main__":
    plot_audio_with_classes()