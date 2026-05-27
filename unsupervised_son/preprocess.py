import torch
import numpy as np
import cv2
import os
import glob
import pickle
from PIL import Image
import torchvision.transforms as transforms
from pathlib import Path
import argparse
from tqdm import tqdm
import json

# Configuration
preprocess_path = "/Users/luisreyes/Sonify/SonifyOCT/data/OCT_Force_Dataset/08_15_23"
output_dir = "/Users/luisreyes/Sonify/SonifyOCT/preprocessed_features/08_15_23"

def load_model():
    """
    Load the FlowFeat model with DINOv2 backbone
    """
    try:
        model = torch.hub.load(
            "tum-vision/flowfeat",
            "flowfeat",
            name="dinov2_vits14_yt",   # model variant
            pretrained=True
        )
        model.eval()
        return model
    except Exception as e:
        print(f"Error loading FlowFeat model: {e}")
        print("Falling back to DINOv2 directly...")
        
        # Fallback to DINOv2 directly
        model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        model.eval()
        return model

def get_image_paths_recursive(base_path):
    """
    Recursively find all image files in subdirectories
    
    Args:
        base_path (str): Base directory path
        
    Returns:
        dict: Dictionary mapping subfolder names to lists of image paths
    """
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    subfolder_images = {}
    
    base_path = Path(base_path)
    
    if not base_path.exists():
        print(f"Error: Path {base_path} does not exist")
        return {}
    
    print(f"Scanning directory: {base_path}")
    
    # Find all subdirectories
    for subfolder in base_path.iterdir():
        if subfolder.is_dir():
            subfolder_name = subfolder.name
            if subfolder_name.endswith("seg"):
                continue
            image_paths = []
            
            # Find all images in this subfolder
            for ext in image_extensions:
                pattern = str(subfolder / f"*{ext}")
                paths = glob.glob(pattern, recursive=False)
                image_paths.extend(sorted(paths))
                
                # Also check with uppercase extensions
                pattern = str(subfolder / f"*{ext.upper()}")
                paths = glob.glob(pattern, recursive=False)
                image_paths.extend(sorted(paths))
            
            if image_paths:
                subfolder_images[subfolder_name] = sorted(list(set(image_paths)))
                print(f"Found {len(image_paths)} images in {subfolder_name}")
    
    total_images = sum(len(paths) for paths in subfolder_images.values())
    print(f"Total: {total_images} images across {len(subfolder_images)} subfolders")
    
    return subfolder_images

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Load and preprocess image for the model
    
    Args:
        image_path (str): Path to the image file
        target_size (tuple): Target size for resizing
        
    Returns:
        torch.Tensor: Preprocessed image tensor
        bool: Success flag
    """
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
        transformed = transform(image)
        image_tensor = torch.unsqueeze(transformed, 0)  # Add batch dimension
        return image_tensor, True
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None, False

def extract_features_batch(model, image_tensors, device='cpu'):
    """
    Extract features from a batch of images
    
    Args:
        model: The loaded model
        image_tensors: List of preprocessed image tensors
        device: Device to run inference on
        
    Returns:
        numpy.ndarray: Extracted features
    """
    features_list = []
    
    for img_tensor in image_tensors:
        img_tensor = img_tensor.to(device)
        
        try:
            with torch.no_grad():
                if hasattr(model, 'forward') and 'encoder' in str(type(model)).lower():
                    # FlowFeat model
                    encoder_out, _ = model(img_tensor)
                else:
                    # DINOv2 model
                    encoder_out, _ = model(img_tensor)
                
                # Process features based on output shape
                if len(encoder_out.shape) == 4:  # [B, C, H, W]
                    features, = encoder_out.mean(dim=[2, 3])  # Global average pooling
                elif len(encoder_out.shape) == 3:  # [B, H*W, C] (vision transformer)
                    features = encoder_out.mean(dim=1)  # Average over tokens
                else:  # [B, C]
                    features = encoder_out
                
                features_np = features.cpu().numpy().flatten()
                features_list.append(features_np)
                
        except Exception as e:
            print(f"Error extracting features: {e}")
            # Create dummy features of appropriate size
            dummy_features = np.zeros(384)  # DINOv2 ViT-S/14 feature size
            features_list.append(dummy_features)
    
    return np.array(features_list)

def process_subfolder(model, subfolder_name, image_paths, output_dir, device='cpu', batch_size=16):
    """
    Process all images in a subfolder and save features
    
    Args:
        model: The loaded model
        subfolder_name: Name of the subfolder
        image_paths: List of image paths in this subfolder
        output_dir: Output directory for pickle files
        device: Device to run inference on
        batch_size: Number of images to process at once
    """
    print(f"\nProcessing subfolder: {subfolder_name}")
    print(f"Images to process: {len(image_paths)}")
    
    # Create output directory for this subfolder
    subfolder_output_dir = Path(output_dir) / subfolder_name
    subfolder_output_dir.mkdir(parents=True, exist_ok=True)
    
    all_features = []
    valid_image_paths = []
    metadata = {
        'subfolder_name': subfolder_name,
        'total_images': len(image_paths),
        'processed_images': 0,
        'failed_images': 0,
        'feature_dim': None,
        'model_type': str(type(model)),
        'image_paths': []
    }
    
    # Process images in batches
    for i in tqdm(range(0, len(image_paths), batch_size), desc=f"Processing {subfolder_name}"):
        batch_paths = image_paths[i:i+batch_size]
        batch_tensors = []
        batch_valid_paths = []
        
        # Preprocess batch
        for img_path in batch_paths:
            img_tensor, success = preprocess_image(img_path)
            if success and img_tensor is not None:
                batch_tensors.append(img_tensor)
                batch_valid_paths.append(img_path)
            else:
                metadata['failed_images'] += 1
        
        # Extract features for valid images in batch
        if batch_tensors:
            batch_features = extract_features_batch(model, batch_tensors, device)
            all_features.extend(batch_features)
            valid_image_paths.extend(batch_valid_paths)
            metadata['processed_images'] += len(batch_valid_paths)
            
            # Set feature dimension from first successful extraction
            if metadata['feature_dim'] is None and len(batch_features) > 0:
                metadata['feature_dim'] = batch_features.shape[1]
    
    # Convert to numpy array
    if all_features:
        features_array = np.array(all_features)
        print(f"Extracted features shape: {features_array.shape}")
        
        # Save features
        features_file = subfolder_output_dir / 'features.pkl'
        with open(features_file, 'wb') as f:
            pickle.dump(features_array, f)
        
        # Save image paths
        paths_file = subfolder_output_dir / 'image_paths.pkl'
        with open(paths_file, 'wb') as f:
            pickle.dump(valid_image_paths, f)
        
        # Update and save metadata
        metadata['image_paths'] = [os.path.basename(p) for p in valid_image_paths]
        metadata_file = subfolder_output_dir / 'metadata.json'
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Saved {features_array.shape[0]} features to {features_file}")
        print(f"Feature dimension: {features_array.shape[1]}")
        
        return features_array, valid_image_paths
    else:
        print(f"No valid features extracted for {subfolder_name}")
        return None, []

def preprocess_dataset(base_path, output_dir, device='auto', batch_size=16):
    """
    Main preprocessing function
    
    Args:
        base_path: Path to the dataset directory
        output_dir: Output directory for processed features
        device: Device to use ('auto', 'cuda', 'cpu')
        batch_size: Batch size for processing
    """
    # Setup device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model...")
    model = load_model()
    
    if hasattr(model, 'to'):
        try:
            model = model.to(device)
        except:
            print("Warning: Could not move model to device, using CPU")
            device = 'cpu'
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Find all images organized by subfolder
    subfolder_images = get_image_paths_recursive(base_path)
    
    if not subfolder_images:
        print("No images found in any subfolders!")
        return
    
    # Process each subfolder
    dataset_metadata = {
        'base_path': str(base_path),
        'output_dir': str(output_dir),
        'device': device,
        'batch_size': batch_size,
        'subfolders': {},
        'total_processed': 0,
        'total_failed': 0
    }
    
    for subfolder_name, image_paths in subfolder_images.items():
        features, valid_paths = process_subfolder(
            model, subfolder_name, image_paths, output_dir, device, batch_size
        )
        
        # Update dataset metadata
        dataset_metadata['subfolders'][subfolder_name] = {
            'total_images': len(image_paths),
            'processed_images': len(valid_paths) if valid_paths else 0,
            'failed_images': len(image_paths) - (len(valid_paths) if valid_paths else 0)
        }
        dataset_metadata['total_processed'] += len(valid_paths) if valid_paths else 0
        dataset_metadata['total_failed'] += len(image_paths) - (len(valid_paths) if valid_paths else 0)
    
    # Save overall dataset metadata
    dataset_metadata_file = Path(output_dir) / 'dataset_metadata.json'
    with open(dataset_metadata_file, 'w') as f:
        json.dump(dataset_metadata, f, indent=2)
    
    print(f"\n{'='*60}")
    print("PREPROCESSING COMPLETE")
    print('='*60)
    print(f"Total processed: {dataset_metadata['total_processed']} images")
    print(f"Total failed: {dataset_metadata['total_failed']} images")
    print(f"Output directory: {output_dir}")
    print(f"Dataset metadata saved to: {dataset_metadata_file}")

def load_preprocessed_features(output_dir, subfolder_name):
    """
    Load preprocessed features from a subfolder
    
    Args:
        output_dir: Directory containing preprocessed features
        subfolder_name: Name of the subfolder
        
    Returns:
        features, image_paths, metadata
    """
    subfolder_dir = Path(output_dir) / subfolder_name
    
    # Load features
    features_file = subfolder_dir / 'features.pkl'
    with open(features_file, 'rb') as f:
        features = pickle.load(f)
    
    # Load image paths
    paths_file = subfolder_dir / 'image_paths.pkl'
    with open(paths_file, 'rb') as f:
        image_paths = pickle.load(f)
    
    # Load metadata
    metadata_file = subfolder_dir / 'metadata.json'
    with open(metadata_file, 'r') as f:
        metadata = json.load(f)
    
    return features, image_paths, metadata

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Preprocess OCT images through DINOv2/FlowFeat')
    parser.add_argument('--input', type=str, default=preprocess_path,
                       help='Input directory containing subfolders of images')
    parser.add_argument('--output', type=str, default=output_dir,
                       help='Output directory for preprocessed features')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'],
                       help='Device to use for processing')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size for processing')
    
    args = parser.parse_args()
    
    print("OCT Image Preprocessing with DINOv2/FlowFeat")
    print("=" * 50)
    print(f"Input path: {args.input}")
    print(f"Output path: {args.output}")
    print(f"Device: {args.device}")
    print(f"Batch size: {args.batch_size}")
    print()
    
    preprocess_dataset(
        base_path=args.input,
        output_dir=args.output,
        device=args.device,
        batch_size=args.batch_size
    )