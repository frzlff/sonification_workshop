#!/usr/bin/env python3
"""
Example usage of lstm_infer.py

This script demonstrates how to use the LSTM inference script to visualize reconstructions.
"""

import os
import sys
from pathlib import Path

# Add the directory to Python path
current_dir = Path(__file__).parent
sys.path.append(str(current_dir))

from lstm_infer import LSTMInference

def example_inference():
    """Example of how to use LSTM inference."""
    
    # Configuration
    checkpoint_path = "./checkpoints/lstm_ae_best.ckpt"
    dataset_path = "/Users/luisreyes/Sonify/SonifyOCT/OCT_Force_Dataset"
    output_dir = "./inference_examples"
    
    # Check if checkpoint exists
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        print("Available checkpoints:")
        checkpoints_dir = "./checkpoints"
        if os.path.exists(checkpoints_dir):
            for f in os.listdir(checkpoints_dir):
                if f.endswith('.ckpt'):
                    print(f"  {f}")
        return
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        print(f"Dataset not found: {dataset_path}")
        return
    
    print("Starting LSTM inference example...")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Dataset: {dataset_path}")
    print(f"Output: {output_dir}")
    
    # Initialize inference
    try:
        inference = LSTMInference(
            checkpoint_path=checkpoint_path,
            device='auto',
            video_shape=(1, 64, 64)  # Grayscale 64x64
        )
        
        # Perform inference on a few clips from the dataset
        results = inference.infer_from_dataset(
            root_dir=dataset_path,
            clip_len=8,
            resize_hw=(64, 64),
            ext='.jpg',
            num_clips=3
        )
        
        print(f"Successfully processed {len(results)} clips")
        
        # Visualize results
        inference.visualize_results(
            results=results,
            save_dir=output_dir,
            save_videos=False  # Set to True if you want video outputs
        )
        
        print(f"Results saved to {output_dir}")
        print("Check the generated images to see original vs reconstructed clips!")
        
    except Exception as e:
        print(f"Error during inference: {e}")
        import traceback
        traceback.print_exc()

def example_command_line():
    """Print example command line usage."""
    
    print("\n" + "="*60)
    print("COMMAND LINE USAGE EXAMPLES")
    print("="*60)
    
    print("\n1. Inference on dataset:")
    print("python lstm_infer.py \\")
    print("    --checkpoint ./checkpoints/lstm_ae_best.ckpt \\")
    print("    --input_type dataset \\")
    print("    --input_path /Users/luisreyes/Sonify/SonifyOCT/OCT_Force_Dataset \\")
    print("    --clip_len 8 \\")
    print("    --num_clips 5 \\")
    print("    --output_dir ./inference_results \\")
    print("    --save_videos")
    
    print("\n2. Inference on single video file:")
    print("python lstm_infer.py \\")
    print("    --checkpoint ./checkpoints/lstm_ae_best.ckpt \\")
    print("    --input_type video \\")
    print("    --input_path /path/to/video.mp4 \\")
    print("    --clip_len 16 \\")
    print("    --num_clips 3 \\")
    print("    --output_dir ./video_inference \\")
    print("    --device mps")
    
    print("\n3. Quick test with different settings:")
    print("python lstm_infer.py \\")
    print("    --checkpoint ./checkpoints/lstm_ae_best-v4.ckpt \\")
    print("    --input_type dataset \\")
    print("    --input_path /Users/luisreyes/Sonify/SonifyOCT/OCT_Force_Dataset \\")
    print("    --clip_len 8 \\")
    print("    --resize_hw 32 32 \\")
    print("    --num_clips 2 \\")
    print("    --output_dir ./quick_test")

if __name__ == "__main__":
    print("LSTM Inference Example")
    print("="*40)
    
    # Run programmatic example
    example_inference()
    
    # Show command line examples
    example_command_line()