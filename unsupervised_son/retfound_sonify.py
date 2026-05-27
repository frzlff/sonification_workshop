import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
import models_vit as models
from huggingface_hub import hf_hub_download
from pytorch_grad_cam import GradCAM
import cv2
import glob
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import pygame
import threading
import queue
import time

np.set_printoptions(threshold=np.inf)
np.random.seed(1)
torch.manual_seed(1)

def prepare_model(chkpt_dir, arch='RETFound_mae'):
    
    # load model
    checkpoint = torch.load(chkpt_dir, map_location='cpu', weights_only=False)
    
    # build model
    if arch=='RETFound_mae':
        model = models.__dict__[arch](
            img_size=224,
            num_classes=5,
            drop_path_rate=0,
            global_pool=True,
        )
        msg = model.load_state_dict(checkpoint, strict=False)
    else:
        model = models.__dict__[arch](
            num_classes=5,
            drop_path_rate=0,
            args=None,
        )
        msg = model.load_state_dict(checkpoint['teacher'], strict=False)
    return model

def run_one_image(img, model, arch):
    
    x = torch.tensor(img)
    x = x.unsqueeze(dim=0)
    x = torch.einsum('nhwc->nchw', x)
    
    x = x.to(device, non_blocking=True)
    latent = model.forward_features(x.float())
    
    if arch=='dinov2_large':
        latent = latent[:, 1:, :].mean(dim=1,keepdim=True)
        latent = nn.LayerNorm(latent.shape[-1], eps=1e-6).to(device)(latent)
    
    latent = torch.squeeze(latent)

    return latent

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

def preprocess_image_retfound(image_path, target_size=(224, 224)):
    img = Image.open(image_path).convert('L')  # grayscale
    img = img.resize(target_size)

    img_array = np.array(img).astype(np.float32)

    # Normalize for RetFound
    img_array = (img_array - img_array.mean()) / (img_array.std() + 1e-6)

    # Expand to 3 channels because RETFound-mae expects a ViT-like input
    img_array = np.stack([img_array]*3, axis=-1)

    return img_array

def encode_images_with_retfound(image_paths, model, arch, device='cpu'):
    """
    Encode images using RetFound model and extract features.
    
    Args:
        image_paths (list): List of image file paths
        model: RetFound model
        arch (str): Model architecture
        device (str): Device to run inference on
        
    Returns:
        numpy.ndarray: Encoded features array (1024-dimensional)
        list: Valid image paths (excluding failed loads)
    """
    encoded_features = []
    valid_paths = []
    
    print(f"Encoding {len(image_paths)} images with RetFound...")
    
    for i, img_path in enumerate(image_paths):
        if i % 10 == 0:
            print(f"Processing image {i+1}/{len(image_paths)}")
            
        # Preprocess image
        img_array = preprocess_image_retfound(img_path)
        if img_array is None:
            continue
            
        try:
            # Extract features using RetFound
            latent = run_one_image(img_array, model, arch)
            
            # Convert to numpy
            features_np = latent.detach().cpu().numpy().flatten()
            encoded_features.append(features_np)
            valid_paths.append(img_path)
            
        except Exception as e:
            print(f"Error encoding image {img_path}: {e}")
            continue
    
    return np.array(encoded_features), valid_paths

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

def sonify_retfound_clusters_with_video(features, image_paths, n_clusters=3, fps=20):
    """
    Sonify RetFound cluster assignments with video display at specified fps.
    
    Args:
        features (np.ndarray): RetFound features for each frame (1024-dimensional)
        image_paths (list): List of image file paths
        n_clusters (int): Number of clusters (default: 3)
        fps (int): Frames per second for video display and sonification
    """
    try:
        import pygame
    except ImportError:
        print("pygame not available. Please install pygame: pip install pygame")
        return
    
    print(f"Clustering {features.shape[0]} RetFound features (dim: {features.shape[1]}) into {n_clusters} clusters...")
    
    # Perform clustering on 1024-dimensional RetFound features
    pca = PCA(n_components=20, whiten=True, random_state=42)
    features_reduced = pca.fit_transform(features)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(features_reduced)
    centroids = kmeans.cluster_centers_
    
    # Calculate distances to each centroid for each frame
    distances = []
    for i, feature in enumerate(features_reduced):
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
    
    # Define frequency mapping optimized for RetFound features
    # Using distinctive frequencies for better separation
    base_frequencies = {
        0: 220.0,  # A3 - Low frequency (cluster 1)
        1: 440.0,  # A4 - Mid frequency (cluster 2)  
        2: 880.0   # A5 - High frequency (cluster 3)
    }
    
    # Add more frequencies if more clusters
    if n_clusters > 3:
        additional_freqs = [110.0, 660.0, 1760.0, 330.0, 1100.0]
        for i in range(3, min(n_clusters, 8)):
            base_frequencies[i] = additional_freqs[i-3]
    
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
    
    print(f"Starting RetFound sonification visualization...")
    print(f"Feature dimensionality: {features.shape[1]} (RetFound)")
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
                    
                    # Calculate exponential activations for display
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
                    cv2.putText(display_frame, f"RetFound Features (1024D)", 
                              (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                    
                    # Draw cluster activation levels
                    for i in range(n_clusters):
                        raw_activation = cluster_distances[i]
                        exp_activation = exponential_activations[i] if i < len(exponential_activations) else 0
                        y_pos = 115 + i * 35
                        color = (0, 255, 0) if i == current_cluster else (100, 100, 100)
                        
                        # Show both raw and exponential values
                        cv2.putText(display_frame, f"Cluster {i+1}: {raw_activation:.2f} -> {exp_activation:.2f}", 
                                  (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                        
                        # Draw activation bars
                        bar_width = int(exp_activation * 200) if exp_activation > 0 else 0
                        cv2.rectangle(display_frame, (220, y_pos-12), (220 + bar_width, y_pos-4), color, -1)
                        
                        raw_bar_width = int(raw_activation * 200)
                        cv2.rectangle(display_frame, (220, y_pos-18), (220 + raw_bar_width, y_pos-15), (150, 150, 150), -1)
                    
                    cv2.imshow('RetFound Cluster Sonification', display_frame)
                    
                    # Generate and queue audio for this frame
                    mixed_audio = np.zeros(int(sample_rate * frame_duration))
                    
                    # Apply EXPONENTIAL activation to make dominant cluster strongly override others
                    exponential_factor = 4.0  # Higher values = more dominance
                    exponential_activations = np.power(cluster_distances, exponential_factor)
                    
                    # Renormalize so the strongest activation becomes prominent
                    max_activation = np.max(exponential_activations)
                    if max_activation > 0:
                        exponential_activations = exponential_activations / max_activation
                    
                    for cluster_idx in range(n_clusters):
                        if cluster_idx < len(exponential_activations):
                            activation = exponential_activations[cluster_idx]
                            if activation > 0.05:  # Lower threshold since exponential reduces small values
                                frequency = base_frequencies.get(cluster_idx, 440.0)
                                volume = activation * 0.4  # Volume based on activation
                                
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
        print("RetFound sonification completed!")
        
        # Print cluster statistics
        print(f"\nCluster Statistics:")
        for i in range(n_clusters):
            cluster_frames = np.sum(cluster_labels == i)
            percentage = (cluster_frames / len(cluster_labels)) * 100
            freq = base_frequencies.get(i, 'N/A')
            print(f"Cluster {i+1} ({freq}Hz): {cluster_frames} frames ({percentage:.1f}%)")

def visualize_retfound_clusters(features, image_paths, n_clusters=3):
    """
    Visualize RetFound feature clusters using PCA and t-SNE
    
    Args:
        features (numpy.ndarray): RetFound feature embeddings
        image_paths (list): List of image paths
        n_clusters (int): Number of clusters for K-means
    """
    print(f"Visualizing {features.shape[0]} RetFound embeddings (dim: {features.shape[1]}) with {n_clusters} clusters...")
    
    # Perform K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(features)
    
    # Create temporal labels
    temporal_labels = []
    for i, path in enumerate(image_paths):
        segment_idx = min(int(i * n_clusters / len(image_paths)), n_clusters - 1)
        if n_clusters == 3:
            segment_names = ['Early', 'Mid', 'Late']
        else:
            segment_names = [f'T{j+1}' for j in range(n_clusters)]
        temporal_labels.append(segment_names[segment_idx])
    
    # Reduce dimensionality for visualization
    print("Applying PCA for visualization...")
    pca = PCA(n_components=2)
    features_2d_pca = pca.fit_transform(features)
    
    print("Applying t-SNE for visualization...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, features.shape[0]-1))
    features_2d_tsne = tsne.fit_transform(features)
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: PCA colored by temporal segments
    unique_temporal = list(set(temporal_labels))
    colors1 = plt.cm.tab10(np.linspace(0, 1, len(unique_temporal)))
    
    for i, temporal_seg in enumerate(unique_temporal):
        mask = np.array(temporal_labels) == temporal_seg
        axes[0, 0].scatter(features_2d_pca[mask, 0], features_2d_pca[mask, 1], 
                   c=[colors1[i]], label=temporal_seg, alpha=0.7, s=60)
    
    axes[0, 0].set_title(f'RetFound PCA by Temporal Sequence\n(Explained variance: {pca.explained_variance_ratio_.sum():.3f})')
    axes[0, 0].set_xlabel('PC1')
    axes[0, 0].set_ylabel('PC2')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: PCA colored by cluster labels
    colors2 = plt.cm.tab10(np.linspace(0, 1, n_clusters))
    
    for i in range(n_clusters):
        mask = cluster_labels == i
        axes[0, 1].scatter(features_2d_pca[mask, 0], features_2d_pca[mask, 1], 
                   c=[colors2[i]], label=f'Cluster {i+1}', alpha=0.7, s=60)
    
    axes[0, 1].set_title('RetFound PCA by K-means Clusters')
    axes[0, 1].set_xlabel('PC1')
    axes[0, 1].set_ylabel('PC2')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: t-SNE colored by temporal segments
    for i, temporal_seg in enumerate(unique_temporal):
        mask = np.array(temporal_labels) == temporal_seg
        axes[1, 0].scatter(features_2d_tsne[mask, 0], features_2d_tsne[mask, 1], 
                   c=[colors1[i]], label=temporal_seg, alpha=0.7, s=60)
    
    axes[1, 0].set_title('RetFound t-SNE by Temporal Sequence')
    axes[1, 0].set_xlabel('t-SNE 1')
    axes[1, 0].set_ylabel('t-SNE 2')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: t-SNE colored by cluster labels
    for i in range(n_clusters):
        mask = cluster_labels == i
        axes[1, 1].scatter(features_2d_tsne[mask, 0], features_2d_tsne[mask, 1], 
                   c=[colors2[i]], label=f'Cluster {i+1}', alpha=0.7, s=60)
    
    axes[1, 1].set_title('RetFound t-SNE by K-means Clusters')
    axes[1, 1].set_xlabel('t-SNE 1')
    axes[1, 1].set_ylabel('t-SNE 2')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print cluster statistics
    print(f"\nCluster Statistics:")
    for i in range(n_clusters):
        cluster_size = np.sum(cluster_labels == i)
        print(f"Cluster {i+1}: {cluster_size} images ({cluster_size/len(cluster_labels)*100:.1f}%)")


# Configuration
chkpt_dir = hf_hub_download(repo_id="YukunZhou/RETFound_dinov2_meh", filename="RETFound_dinov2_meh.pth")
# data_path = '/Users/luisreyes/Sonify/SonifyOCT/data/OCT_Force_Dataset/06_28_23/b_i4/b_scans000076_1687979532.427042.jpg'
data_path = '/Users/luisreyes/Sonify/SonifyOCT/data/OCT_Force_Dataset/08_08_23/f_i1'  # Directory with images
data_path = "/Users/luisreyes/Sonify/SonifyOCT/data/data_sample_injection/SonBscans/C/Image"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
arch = 'RETFound_mae'

# Load model
model = prepare_model(chkpt_dir, arch)
model.to(device)
model.eval()

if __name__ == "__main__":
    print("RetFound OCT Sonification")
    print("=" * 40)
    print(f"Model: {arch}")
    print(f"Device: {device}")
    print(f"Data path: {data_path}")
    print()
    
    # Load images from directory
    image_paths, sequence_labels = load_images_from_sequences(data_path)
    print(f"Found {len(image_paths)} images")
    
    if len(image_paths) == 0:
        print("No images found! Please check the data_path.")
        exit(1)
    
    # Extract RetFound features
    features, valid_paths = encode_images_with_retfound(image_paths, model, arch, device)
    
    if len(features) == 0:
        print("No valid features extracted!")
        exit(1)
    
    print(f"Successfully encoded {len(features)} images")
    print(f"RetFound feature shape: {features.shape}")
    print(f"Feature dimensionality: {features.shape[1]}")
    
    # Visualize clusters
    print("\n" + "="*50)
    print("CLUSTERING VISUALIZATION")
    print("="*50)
    
    visualize_retfound_clusters(features, valid_paths, n_clusters=3)
    
    # Run sonification
    print(f"\n{'='*50}")
    print("RUNNING RETFOUND SONIFICATION")
    print('='*50)
    
    sonify_retfound_clusters_with_video(features, valid_paths, n_clusters=3, fps=20)