import torch
import numpy as np
import cv2
import os
import glob
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms
import pygame
import threading
import queue
import time

# Load a pretrained FlowFeat model from PyTorch Hub
model = torch.hub.load(
    "tum-vision/flowfeat",
    "flowfeat",
    name="dinov2_vits14_yt",   # model variant
    pretrained=True
)

model.eval()

PATH = "/Users/luisreyes/Sonify/SonifyOCT/data/data_sample/06_28_23/b_i3"
PATH = "/Users/luisreyes/Sonify/SonifyOCT/data/data_sample_with_tip/07_25_23/b_i49"
PATH = "/Users/luisreyes/Sonify/SonifyOCT/data/OCT_Force_Dataset/07_11_23/b_i12"
PATH = "/Users/luisreyes/Sonify/SonifyOCT/data/data_sample_injection/SonBscans/A/Image"

def load_images_from_sequences(base_path):
    """
    Load all images from sequences in the given path.
    
    Args:
        base_path (str): Base path containing image sequences
        
    Returns:
        list: List of image file paths
        list: List of sequence labels
    """
    image_paths = []
    sequence_labels = []
    
    # Common image extensions
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
    
    # If base_path is a single directory with images
    if os.path.isdir(base_path):
        for ext in extensions:
            pattern = os.path.join(base_path, ext)
            paths = glob.glob(pattern)
            if paths:
                image_paths.extend(sorted(paths))
                sequence_labels.extend([os.path.basename(base_path)] * len(paths))
        
        # Also check subdirectories for sequences
        for subdir in os.listdir(base_path):
            subdir_path = os.path.join(base_path, subdir)
            if os.path.isdir(subdir_path):
                for ext in extensions:
                    pattern = os.path.join(subdir_path, ext)
                    paths = glob.glob(pattern)
                    if paths:
                        image_paths.extend(sorted(paths))
                        sequence_labels.extend([subdir] * len(paths))
    
    return image_paths, sequence_labels

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Load and preprocess image for the model.
    
    Args:
        image_path (str): Path to the image file
        target_size (tuple): Target size for resizing
        
    Returns:
        torch.Tensor: Preprocessed image tensor
    """
    # Define preprocessing transforms
    transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    try:
        # Load image
        image = Image.open(image_path).convert('RGB')
        # Apply transforms
        image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
        return image_tensor
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None

def encode_images_with_flowfeat(image_paths, model, device='cpu'):
    """
    Encode images using FlowFeat model and extract encoder features.
    
    Args:
        image_paths (list): List of image file paths
        model: FlowFeat model
        device (str): Device to run inference on
        
    Returns:
        numpy.ndarray: Encoded features array
        list: Valid image paths (excluding failed loads)
    """
    model = model.to(device)
    encoded_features = []
    valid_paths = []
    
    print(f"Encoding {len(image_paths)} images...")
    
    for i, img_path in enumerate(image_paths):
        if i % 10 == 0:
            print(f"Processing image {i+1}/{len(image_paths)}")
            
        # Preprocess image
        img_tensor = preprocess_image(img_path)
        if img_tensor is None:
            continue
            
        img_tensor = img_tensor.to(device)
        
        try:
            with torch.no_grad():
                # Get model output (encoder_out, decoder_out)
                encoder_out, decoder_out = model(img_tensor)
                
                # Take mean along axis 1 (spatial dimensions) to get embedding
                if len(encoder_out.shape) == 4:  # [B, C, H, W]
                    features = encoder_out.mean(dim=[2, 3])  # Average spatial dimensions
                elif len(encoder_out.shape) == 3:  # [B, H*W, C] (vision transformer style)
                    features = encoder_out.mean(dim=1)  # Average over tokens
                else:
                    features = encoder_out
                
                # Convert to numpy and store
                features_np = features.cpu().numpy().flatten()
                encoded_features.append(features_np)
                valid_paths.append(img_path)
                
        except Exception as e:
            print(f"Error encoding image {img_path}: {e}")
            continue
    
    return np.array(encoded_features), valid_paths

def create_temporal_segments(valid_paths, n_segments=3):
    """
    Create temporal segment labels based on the position in the sequence.
    
    Args:
        valid_paths (list): List of image file paths
        n_segments (int): Number of temporal segments to create
        
    Returns:
        list: Temporal segment labels for each image
    """
    temporal_labels = []
    total_images = len(valid_paths)
    
    for i, path in enumerate(valid_paths):
        # Calculate which segment this image belongs to based on its position
        segment_idx = min(int(i * n_segments / total_images), n_segments - 1)
        
        # Create descriptive labels based on temporal position
        if n_segments == 3:
            segment_names = ['Early', 'Mid', 'Late']
        elif n_segments == 4:
            segment_names = ['T1', 'T2', 'T3', 'T4']
        elif n_segments == 5:
            segment_names = ['Start', 'Early', 'Mid', 'Late', 'End']
        else:
            segment_names = [f'T{i+1}' for i in range(n_segments)]
        
        temporal_labels.append(segment_names[segment_idx])
    
    return temporal_labels

def cluster_and_visualize(features, sequence_labels, n_clusters=5, method='pca', show_labels=True, valid_paths=None):
    """
    Cluster embeddings and visualize using PCA or t-SNE.
    
    Args:
        features (numpy.ndarray): Feature embeddings
        sequence_labels (list): Sequence labels for coloring
        n_clusters (int): Number of clusters for K-means
        method (str): Visualization method ('pca' or 'tsne')
        show_labels (bool): Whether to show numbered labels on points
        valid_paths (list): List of image paths corresponding to features (for detailed labeling)
    """
    print(f"Clustering {features.shape[0]} embeddings into {n_clusters} clusters...")
    
    # Create temporal segments for better labeling
    temporal_labels = create_temporal_segments(valid_paths, n_segments=n_clusters)
    
    # Perform K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(features)
    
    # Reduce dimensionality for visualization
    if method.lower() == 'pca':
        print("Applying PCA for visualization...")
        reducer = PCA(n_components=2)
        features_2d = reducer.fit_transform(features)
        title_suffix = f"PCA (Explained variance: {reducer.explained_variance_ratio_.sum():.3f})"
    else:  # t-SNE
        print("Applying t-SNE for visualization...")
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, features.shape[0]-1))
        features_2d = reducer.fit_transform(features)
        title_suffix = "t-SNE"
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Colored by temporal segments
    unique_temporal = list(set(temporal_labels))
    colors1 = plt.cm.tab10(np.linspace(0, 1, len(unique_temporal)))
    
    for i, temporal_seg in enumerate(unique_temporal):
        mask = np.array(temporal_labels) == temporal_seg
        ax1.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                   c=[colors1[i]], label=temporal_seg, alpha=0.7, s=60)
    
    # Add temporal labels to each point (optional)
    if show_labels:
        for idx, (x, y) in enumerate(features_2d):
            # Create simple temporal label
            temporal_label = temporal_labels[idx] if idx < len(temporal_labels) else f"{idx}"
            label_text = f"{temporal_label}{idx % 10}"  # Add last digit for uniqueness within segment
            
            ax1.annotate(label_text, (x, y), xytext=(2, 2), textcoords='offset points', 
                        fontsize=8, alpha=0.9, ha='left', va='bottom', weight='bold',
                        bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.8, edgecolor='gray', linewidth=0.5))
    
    ax1.set_title(f'FlowFeat Embeddings by Temporal Sequence - {title_suffix}')
    ax1.set_xlabel('Component 1')
    ax1.set_ylabel('Component 2')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Colored by cluster labels
    colors2 = plt.cm.tab10(np.linspace(0, 1, n_clusters))
    
    for i in range(n_clusters):
        mask = cluster_labels == i
        ax2.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                   c=[colors2[i]], label=f'Cluster {i}', alpha=0.7, s=60)
    
    # Add cluster labels to each point (optional)
    if show_labels:
        for idx, (x, y) in enumerate(features_2d):
            # Create simple cluster + temporal label
            cluster_id = cluster_labels[idx]
            temporal_label = temporal_labels[idx] if idx < len(temporal_labels) else "?"
            label_text = f"C{cluster_id}-{temporal_label[0]}{idx % 10}"  # C0-E1, C1-M3, etc.
            
            ax2.annotate(label_text, (x, y), xytext=(2, 2), textcoords='offset points', 
                        fontsize=8, alpha=0.9, ha='left', va='bottom', weight='bold',
                        bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.8, edgecolor='gray', linewidth=0.5))
    
    ax2.set_title(f'FlowFeat Embeddings by K-means Clusters - {title_suffix}')
    ax2.set_xlabel('Component 1')
    ax2.set_ylabel('Component 2')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print cluster statistics
    print(f"\nCluster Statistics:")
    for i in range(n_clusters):
        cluster_size = np.sum(cluster_labels == i)
        print(f"Cluster {i}: {cluster_size} images ({cluster_size/len(cluster_labels)*100:.1f}%)")
    
    # Print temporal segment statistics
    print(f"\nTemporal Segment Statistics:")
    for temporal_seg in unique_temporal:
        seg_count = temporal_labels.count(temporal_seg)
        print(f"{temporal_seg}: {seg_count} images ({seg_count/len(temporal_labels)*100:.1f}%)")
    
    # Cross-tabulation: cluster vs temporal segment
    print(f"\nCluster vs Temporal Segment Cross-tabulation:")
    for i in range(n_clusters):
        cluster_mask = cluster_labels == i
        cluster_temporal = [temporal_labels[j] for j, is_in_cluster in enumerate(cluster_mask) if is_in_cluster]
        temporal_counts = {seg: cluster_temporal.count(seg) for seg in unique_temporal}
        print(f"Cluster {i}: {temporal_counts}")


def generate_resonant_tone(frequency, duration, sample_rate=44100, decay_factor=0.95):
    """
    Generate a resonant tone that simulates a vibrating plate.
    
    Args:
        frequency (float): Base frequency in Hz
        duration (float): Duration in seconds
        sample_rate (int): Audio sample rate
        decay_factor (float): Exponential decay factor for resonance
    
    Returns:
        np.ndarray: Audio signal
    """
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    
    # Create resonant tone with harmonics and decay
    fundamental = np.sin(2 * np.pi * frequency * t)
    harmonic2 = 0.3 * np.sin(2 * np.pi * frequency * 2 * t)
    harmonic3 = 0.1 * np.sin(2 * np.pi * frequency * 3 * t)
    
    # Combine harmonics
    tone = fundamental + harmonic2 + harmonic3
    
    # Apply exponential decay for resonance effect
    decay = np.exp(-t * decay_factor)
    tone = tone * decay
    
    # Apply envelope to prevent clicks
    envelope_length = int(0.01 * sample_rate)  # 10ms envelope
    envelope = np.ones_like(tone)
    envelope[:envelope_length] = np.linspace(0, 1, envelope_length)
    envelope[-envelope_length:] = np.linspace(1, 0, envelope_length)
    
    return tone * envelope


def sonify_clusters_with_video(features, image_paths, n_clusters=3, fps=20):
    """
    Sonify cluster assignments with video display at specified fps.
    
    Args:
        features (np.ndarray): FlowFeat features for each frame
        image_paths (list): List of image file paths
        n_clusters (int): Number of clusters (should be 3)
        fps (int): Frames per second for video display and sonification
    """
    try:
        import pygame
    except ImportError:
        print("pygame not available. Please install pygame: pip install pygame")
        return
    
    # Perform clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(features)
    centroids = kmeans.cluster_centers_
    
    # Calculate distances to each centroid for each frame
    distances = []
    for i, feature in enumerate(features):
        frame_distances = []
        for centroid in centroids:
            dist = np.linalg.norm(feature - centroid)
            frame_distances.append(dist)
        distances.append(frame_distances)
    
    distances = np.array(distances)
    
    # Normalize distances to [0, 1] for each cluster
    normalized_distances = np.zeros_like(distances)
    for cluster_idx in range(n_clusters):
        cluster_distances = distances[:, cluster_idx]
        min_dist = np.min(cluster_distances)
        max_dist = np.max(cluster_distances)
        if max_dist > min_dist:
            normalized_distances[:, cluster_idx] = 1.0 - (cluster_distances - min_dist) / (max_dist - min_dist)
        else:
            normalized_distances[:, cluster_idx] = 0.5
    
    # Define frequency mapping: cluster 3 = high, 2 = mid, 1 = low
    # Note: cluster indices are 0, 1, 2, so we map them accordingly
    # Using distinctive musical notes with good separation and audibility
    base_frequencies = {
        0: 770.0,  # G3 - Low but cuts through (cluster 1)
        1: 440.0,  # A4 - Standard tuning note (cluster 2)  
        2: 196.0   # A5 - Perfect octave above (cluster 3)
    }
    
    # Initialize pygame for audio
    pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=512)
    pygame.init()
    
    # Audio parameters
    sample_rate = 44100
    frame_duration = 1.0 / fps  # Duration of each frame in seconds
    
    # Create audio queue for real-time playback
    audio_queue = queue.Queue()
    
    def audio_thread():
        """Thread function to handle audio playback"""
        while True:
            try:
                audio_data = audio_queue.get(timeout=1.0)
                if audio_data is None:  # Sentinel to stop thread
                    break
                
                # Convert to pygame sound and play
                audio_data_int = (audio_data * 32767).astype(np.int16)
                stereo_data = np.column_stack((audio_data_int, audio_data_int))
                sound = pygame.sndarray.make_sound(stereo_data)
                sound.play()
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Audio thread error: {e}")
                break
    
    # Start audio thread
    audio_thread_handle = threading.Thread(target=audio_thread, daemon=True)
    audio_thread_handle.start()
    
    print(f"Starting sonification visualization...")
    print(f"Cluster frequencies: {base_frequencies}")
    print(f"Playing at {fps} FPS")
    print("Press 'q' to quit, SPACE to pause/resume")
    
    # Main visualization loop
    paused = False
    frame_idx = 0
    start_time = time.time()
    
    try:
        while frame_idx < len(image_paths):
            if not paused:
                # Load and display current frame
                img_path = image_paths[frame_idx]
                frame = cv2.imread(img_path)
                
                if frame is not None:
                    # Resize frame for display (optional)
                    display_frame = cv2.resize(frame, (800, 600))
                    
                    # Add cluster information overlay
                    current_cluster = cluster_labels[frame_idx]
                    cluster_distances = normalized_distances[frame_idx]
                    
                    # Calculate exponential activations for display (same as audio calculation)
                    exponential_factor = 2.0
                    exponential_activations = np.power(cluster_distances, exponential_factor)
                    max_activation = np.max(exponential_activations)
                    if max_activation > 0:
                        exponential_activations = exponential_activations / max_activation
                    
                    # Draw cluster info
                    cv2.putText(display_frame, f"Frame: {frame_idx+1}/{len(image_paths)}", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(display_frame, f"Cluster: {current_cluster + 1}", 
                              (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(display_frame, f"Exponential Factor: {exponential_factor}", 
                              (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                    
                    # Draw cluster activation levels (showing exponential values)
                    for i in range(n_clusters):
                        raw_activation = cluster_distances[i]
                        exp_activation = exponential_activations[i]
                        y_pos = 115 + i * 35
                        color = (0, 255, 0) if i == current_cluster else (100, 100, 100)
                        
                        # Show both raw and exponential values
                        cv2.putText(display_frame, f"Cluster {i+1}: {raw_activation:.2f} -> {exp_activation:.2f}", 
                                  (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                        
                        # Draw exponential activation bar (audio level)
                        bar_width = int(exp_activation * 200)
                        cv2.rectangle(display_frame, (220, y_pos-12), (220 + bar_width, y_pos-4), color, -1)
                        
                        # Draw raw activation bar for comparison (thinner, above)
                        raw_bar_width = int(raw_activation * 200)
                        cv2.rectangle(display_frame, (220, y_pos-18), (220 + raw_bar_width, y_pos-15), (150, 150, 150), -1)
                    
                    cv2.imshow('Cluster Sonification', display_frame)
                    
                    # Generate and queue audio for this frame
                    mixed_audio = np.zeros(int(sample_rate * frame_duration))
                    
                    # Apply EXPONENTIAL activation to make dominant cluster strongly override others
                    exponential_factor = 4.0  # Higher values = more dominance (try 2.0-8.0)
                    exponential_activations = np.power(cluster_distances, exponential_factor)
                    
                    # Renormalize so the strongest activation becomes prominent
                    max_activation = np.max(exponential_activations)
                    if max_activation > 0:
                        exponential_activations = exponential_activations / max_activation
                    
                    for cluster_idx in range(n_clusters):
                        activation = exponential_activations[cluster_idx]
                        if activation > 0.05:  # Lower threshold since exponential reduces small values
                            frequency = base_frequencies[cluster_idx]
                            volume = activation * 0.4  # Slightly higher volume since fewer clusters will be active
                            
                            tone = generate_resonant_tone(frequency, frame_duration, sample_rate)
                            mixed_audio += tone * volume
                    
                    # Normalize to prevent clipping
                    if np.max(np.abs(mixed_audio)) > 0:
                        mixed_audio = mixed_audio / np.max(np.abs(mixed_audio)) * 0.5
                    
                    # Queue audio for playback
                    audio_queue.put(mixed_audio)
                    
                    frame_idx += 1
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                paused = not paused
                if paused:
                    print("Paused")
                else:
                    print("Resumed")
            
            # Frame timing
            expected_time = start_time + frame_idx / fps
            current_time = time.time()
            if current_time < expected_time:
                time.sleep(expected_time - current_time)
    
    except KeyboardInterrupt:
        print("\nSonification interrupted by user")
    
    finally:
        # Cleanup
        audio_queue.put(None)  # Signal audio thread to stop
        cv2.destroyAllWindows()
        pygame.quit()
        print("Sonification completed!")
        
        # Print cluster statistics
        print(f"\nCluster Statistics:")
        for i in range(n_clusters):
            cluster_frames = np.sum(cluster_labels == i)
            percentage = (cluster_frames / len(cluster_labels)) * 100
            print(f"Cluster {i+1} ({base_frequencies[i]:.0f}Hz): {cluster_frames} frames ({percentage:.1f}%)")


# Main execution
if __name__ == "__main__":
    print(f"Loading images from: {PATH}")
    
    # Check if CUDA is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load all images from sequences
    image_paths, sequence_labels = load_images_from_sequences(PATH)
    print(f"Found {len(image_paths)} images across {len(set(sequence_labels))} sequences")
    
    if len(image_paths) == 0:
        print("No images found! Please check the PATH.")
        exit(1)
    
    # Encode images with FlowFeat
    features, valid_paths = encode_images_with_flowfeat(image_paths, model, device)
    
    if len(features) == 0:
        print("No valid features extracted!")
        exit(1)
    
    print(f"Successfully encoded {len(features)} images")
    print(f"Feature shape: {features.shape}")
    
    # Update sequence labels to match valid paths
    valid_sequence_labels = []
    for path in valid_paths:
        # Find corresponding sequence label
        original_idx = image_paths.index(path)
        valid_sequence_labels.append(sequence_labels[original_idx])
    
    # Cluster and visualize using both PCA and t-SNE
    print("\n" + "="*50)
    print("Clustering and Visualization")
    print("="*50)
    
    # Run sonification with 3 clusters
    print(f"\n{'='*50}")
    print("Running Sonification with Video Display")
    print('='*50)
    
    sonify_clusters_with_video(features, valid_paths, n_clusters=3)

