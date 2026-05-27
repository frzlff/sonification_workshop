#!/usr/bin/env python3
"""
LSTM Autoencoder Inference Script

This script loads a pretrained LSTM autoencoder model and performs inference on video clips,
visualizing the original vs reconstructed sequences.
"""

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
from typing import Optional, Tuple, List
import glob

# Import dataset and model classes
from dataset import IOCTClipsDataset, ClipTransform
from models.lstm_ae import LSTMAE
from lstm_train import LSTMAutoEncoderTrainer, LSTMFlattenTransform, CombinedTransform


class LSTMInference:
    """Class for performing LSTM autoencoder inference on video clips."""
    
    def __init__(self, 
                 checkpoint_path: str,
                 device: str = 'auto',
                 video_shape: Tuple[int, int, int] = (1, 64, 64)):
        """
        Initialize LSTM inference.
        
        Args:
            checkpoint_path: Path to the trained model checkpoint
            device: Device to run inference on ('auto', 'cpu', 'cuda', 'mps')
            video_shape: Shape of video frames (C, H, W)
        """
        self.checkpoint_path = checkpoint_path
        self.video_shape = video_shape
        
        # Set device
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)
            
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = self._load_model()
        self.model.eval()
        
    def _load_model(self):
        """Load the pretrained LSTM autoencoder model."""
        try:
            # Load the Lightning checkpoint
            model = LSTMAutoEncoderTrainer.load_from_checkpoint(
                self.checkpoint_path,
                video_shape=self.video_shape
            )
            model = model.to(self.device)
            print(f"Successfully loaded model from {self.checkpoint_path}")
            
            # Print model info
            total_params = sum(p.numel() for p in model.parameters())
            print(f"Model parameters: {total_params:,}")
            print(f"Input size: {model.model.input_size}")
            print(f"Hidden size: {model.model.hidden_size}")
            print(f"Sequence length: {model.model.seq_len}")
            
            return model
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def _flatten_to_video(self, flattened_sequence: torch.Tensor) -> torch.Tensor:
        """Convert flattened sequence back to video format [T, C, H, W]."""
        T, features = flattened_sequence.shape
        C, H, W = self.video_shape
        
        # Reshape back to video: [T, features] -> [T, C, H, W]
        video = flattened_sequence.view(T, C, H, W)
        return video
    
    def infer_clip(self, clip: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform inference on a single clip.
        
        Args:
            clip: Input clip tensor [T, features] or [T, C, H, W]
            
        Returns:
            Tuple of (original_clip, reconstructed_clip) both as [T, C, H, W]
        """
        with torch.no_grad():
            # Ensure clip is on correct device
            clip = clip.to(self.device)
            
            # If clip is in video format [T, C, H, W], flatten it
            if len(clip.shape) == 4:
                T, C, H, W = clip.shape
                clip_flat = clip.view(T, -1)  # [T, C*H*W]
            else:
                clip_flat = clip  # Already flattened
                
            # Add batch dimension
            clip_batch = clip_flat.unsqueeze(0)  # [1, T, features]
            
            # Reconstruct
            reconstructed_batch = self.model(clip_batch)  # [1, T, features]
            reconstructed_flat = reconstructed_batch.squeeze(0)  # [T, features]
            
            # Convert back to video format
            if len(clip.shape) == 4:
                original_video = clip
            else:
                original_video = self._flatten_to_video(clip_flat)
                
            reconstructed_video = self._flatten_to_video(reconstructed_flat)
            
            return original_video.cpu(), reconstructed_video.cpu()
    
    def infer_from_dataset(self, 
                          root_dir: str,
                          clip_len: int = 8,
                          resize_hw: Tuple[int, int] = (64, 64),
                          ext: str = '.jpg',
                          num_clips: int = 5) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Perform inference on clips from a dataset.
        
        Args:
            root_dir: Root directory of the dataset
            clip_len: Length of clips to extract
            resize_hw: Size to resize frames to
            ext: File extension of frames
            num_clips: Number of clips to process
            
        Returns:
            List of (original, reconstructed) clip pairs
        """
        # Create transform
        transform = CombinedTransform(
            resize_hw=resize_hw,
            flip_prob=0.0,  # No augmentation for inference
            flatten_spatial=True
        )
        
        # Create dataset
        dataset = IOCTClipsDataset(
            root_dir=root_dir,
            transform=transform,
            ext=ext,
            clip_len=clip_len,
            stride=clip_len,  # No overlap for inference
            skip_static=5
        )
        
        print(f"Dataset contains {len(dataset)} clips")
        
        results = []
        num_clips = min(num_clips, len(dataset))
        
        # Process clips
        indices = np.linspace(0, len(dataset)-1, num_clips, dtype=int)
        
        for i, idx in enumerate(indices):
            print(f"Processing clip {i+1}/{num_clips} (index {idx})...")
            
            sample = dataset[idx]
            clip_t = sample["clip_t"]  # [T, features]
            
            # Ensure clip_t is a tensor
            if not isinstance(clip_t, torch.Tensor):
                clip_t = torch.tensor(clip_t, dtype=torch.float32)
            
            # Perform inference
            original, reconstructed = self.infer_clip(clip_t)
            results.append((original, reconstructed))
            
        return results
    
    def infer_from_video_file(self, 
                             video_path: str,
                             clip_len: int = 8,
                             resize_hw: Tuple[int, int] = (64, 64),
                             max_clips: int = 10) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Perform inference on clips extracted from a video file.
        
        Args:
            video_path: Path to video file
            clip_len: Length of clips to extract
            resize_hw: Size to resize frames to
            max_clips: Maximum number of clips to process
            
        Returns:
            List of (original, reconstructed) clip pairs
        """
        # Read video
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Convert to grayscale and normalize
            if len(frame.shape) == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Resize
            frame = cv2.resize(frame, resize_hw)
            frame = frame.astype(np.float32) / 255.0
            frames.append(frame)
            
        cap.release()
        
        if len(frames) < clip_len:
            raise ValueError(f"Video has {len(frames)} frames but clip_len is {clip_len}")
            
        print(f"Loaded {len(frames)} frames from {video_path}")
        
        # Extract clips
        results = []
        num_clips = min((len(frames) - clip_len + 1), max_clips)
        
        step = max(1, (len(frames) - clip_len) // (num_clips - 1)) if num_clips > 1 else 1
        
        for i in range(0, len(frames) - clip_len + 1, step):
            if len(results) >= max_clips:
                break
                
            # Extract clip
            clip_frames = frames[i:i + clip_len]
            
            # Convert to tensor [T, C, H, W]
            clip = torch.tensor(clip_frames).unsqueeze(1)  # Add channel dimension
            
            print(f"Processing clip {len(results)+1}/{min(num_clips, max_clips)} (frames {i}-{i+clip_len-1})...")
            
            # Perform inference
            original, reconstructed = self.infer_clip(clip)
            results.append((original, reconstructed))
            
        return results
    
    def visualize_results(self, 
                         results: List[Tuple[torch.Tensor, torch.Tensor]],
                         save_dir: str = "./inference_results",
                         save_videos: bool = True):
        """
        Visualize inference results.
        
        Args:
            results: List of (original, reconstructed) clip pairs
            save_dir: Directory to save visualizations
            save_videos: Whether to save video sequences
        """
        os.makedirs(save_dir, exist_ok=True)
        
        for i, (original, reconstructed) in enumerate(results):
            self._plot_clip_comparison(original, reconstructed, i, save_dir)
            
            if save_videos:
                self._save_video_comparison(original, reconstructed, i, save_dir)
                
        print(f"Results saved to {save_dir}")
    
    def _plot_clip_comparison(self, 
                             original: torch.Tensor, 
                             reconstructed: torch.Tensor,
                             clip_idx: int,
                             save_dir: str):
        """Plot comparison between original and reconstructed clip."""
        T, C, H, W = original.shape
        
        # Create figure
        fig, axes = plt.subplots(3, min(T, 8), figsize=(min(T, 8) * 2.5, 7))
        if T == 1:
            axes = axes.reshape(3, 1)
        elif min(T, 8) == 1:
            axes = axes.reshape(3, 1)
            
        frames_to_show = np.linspace(0, T-1, min(T, 8), dtype=int)
        
        for j, t_idx in enumerate(frames_to_show):
            col = j if min(T, 8) > 1 else 0
            
            # Original frame
            if C == 1:  # Grayscale
                im1 = axes[0, col].imshow(original[t_idx, 0].numpy(), cmap='gray', vmin=0, vmax=1)
            else:  # RGB
                im1 = axes[0, col].imshow(original[t_idx].permute(1, 2, 0).numpy())
            axes[0, col].set_title(f'Original t={t_idx}')
            axes[0, col].axis('off')
            
            # Reconstructed frame
            if C == 1:  # Grayscale
                im2 = axes[1, col].imshow(reconstructed[t_idx, 0].numpy(), cmap='gray', vmin=0, vmax=1)
            else:  # RGB
                im2 = axes[1, col].imshow(reconstructed[t_idx].permute(1, 2, 0).numpy())
            axes[1, col].set_title(f'Reconstructed t={t_idx}')
            axes[1, col].axis('off')
            
            # Difference
            diff = torch.abs(original[t_idx] - reconstructed[t_idx])
            if C == 1:
                im3 = axes[2, col].imshow(diff[0].numpy(), cmap='hot', vmin=0, vmax=1)
            else:
                im3 = axes[2, col].imshow(diff.permute(1, 2, 0).numpy())
            axes[2, col].set_title(f'|Difference| t={t_idx}')
            axes[2, col].axis('off')
        
        # Calculate reconstruction error
        mse = F.mse_loss(original, reconstructed).item()
        mae = F.l1_loss(original, reconstructed).item()
        
        plt.suptitle(f'Clip {clip_idx} Reconstruction (MSE: {mse:.6f}, MAE: {mae:.6f})', fontsize=14)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/clip_{clip_idx:03d}_comparison.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Clip {clip_idx}: MSE = {mse:.6f}, MAE = {mae:.6f}")
    
    def _save_video_comparison(self,
                              original: torch.Tensor,
                              reconstructed: torch.Tensor,
                              clip_idx: int,
                              save_dir: str):
        """Save video comparison as MP4."""
        T, C, H, W = original.shape
        
        # Create side-by-side video
        try:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        except:
            # Use integer fourcc code as fallback
            fourcc = 0x7634706d  # 'mp4v' as integer
        
        video_path = f"{save_dir}/clip_{clip_idx:03d}_comparison.mp4"
        
        # Side-by-side width
        out_width = W * 2
        out_height = H
        
        out = cv2.VideoWriter(video_path, fourcc, 10.0, (out_width, out_height), isColor=(C==3))
        
        for t in range(T):
            # Get frames
            if C == 1:  # Grayscale
                orig_frame = (original[t, 0].numpy() * 255).astype(np.uint8)
                recon_frame = (reconstructed[t, 0].numpy() * 255).astype(np.uint8)
            else:  # RGB
                orig_frame = (original[t].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                recon_frame = (reconstructed[t].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            
            # Create side-by-side frame
            if C == 1:
                combined_frame = np.hstack([orig_frame, recon_frame])
                combined_frame = cv2.cvtColor(combined_frame, cv2.COLOR_GRAY2BGR)
            else:
                combined_frame = np.hstack([orig_frame, recon_frame])
                combined_frame = cv2.cvtColor(combined_frame, cv2.COLOR_RGB2BGR)
            
            out.write(combined_frame)
        
        out.release()
        print(f"Saved video comparison: {video_path}")


def main():
    parser = argparse.ArgumentParser(description='LSTM Autoencoder Inference')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--input_type', type=str, choices=['dataset', 'video'], default='dataset',
                        help='Input type: dataset or single video file')
    parser.add_argument('--input_path', type=str, required=True,
                        help='Path to dataset root or video file')
    parser.add_argument('--clip_len', type=int, default=8,
                        help='Length of clips to process')
    parser.add_argument('--resize_hw', type=int, nargs=2, default=[64, 64],
                        help='Resize height and width for frames')
    parser.add_argument('--ext', type=str, default='.jpg',
                        help='Frame file extension (for dataset input)')
    parser.add_argument('--num_clips', type=int, default=5,
                        help='Number of clips to process')
    parser.add_argument('--output_dir', type=str, default='./inference_results',
                        help='Directory to save results')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cpu', 'cuda', 'mps'],
                        help='Device to run inference on')
    parser.add_argument('--save_videos', action='store_true',
                        help='Save video comparisons as MP4 files')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    
    if not os.path.exists(args.input_path):
        raise FileNotFoundError(f"Input path not found: {args.input_path}")
    
    # Calculate video shape
    C = 1  # Assuming grayscale
    H, W = tuple(args.resize_hw)
    video_shape = (C, H, W)
    
    print(f"Starting LSTM inference...")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Input: {args.input_path} ({args.input_type})")
    print(f"Video shape: {video_shape}")
    print(f"Clip length: {args.clip_len}")
    print(f"Output directory: {args.output_dir}")
    
    # Initialize inference
    inference = LSTMInference(
        checkpoint_path=args.checkpoint,
        device=args.device,
        video_shape=video_shape
    )
    
    # Perform inference
    if args.input_type == 'dataset':
        results = inference.infer_from_dataset(
            root_dir=args.input_path,
            clip_len=args.clip_len,
            resize_hw=tuple(args.resize_hw),
            ext=args.ext,
            num_clips=args.num_clips
        )
    elif args.input_type == 'video':
        results = inference.infer_from_video_file(
            video_path=args.input_path,
            clip_len=args.clip_len,
            resize_hw=tuple(args.resize_hw),
            max_clips=args.num_clips
        )
    else:
        raise ValueError(f"Unknown input type: {args.input_type}")
    
    print(f"Processed {len(results)} clips")
    
    # Visualize results
    inference.visualize_results(
        results=results,
        save_dir=args.output_dir,
        save_videos=args.save_videos
    )
    
    print("Inference completed successfully!")


if __name__ == "__main__":
    main()