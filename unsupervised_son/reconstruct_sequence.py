import os
import random
import torch
import matplotlib.pyplot as plt
from models.vanilla_vae import VanillaVAE
from dataset import IOCTVideosDataset
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, ScaleIntensityRanged, EnsureTyped, RandSpatialCropD, ResizeD, Transposed
import numpy as np
from tqdm import tqdm

# ============================================================
# Configuration
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cpu" and torch.backends.mps.is_available():
    device = torch.device("mps")

checkpoint_path = "/Users/luisreyes/Sonify/SonifyOCT/unsupervised_son/checkpoints/vae_epoch007_val0.0251.pth"  # <-- update to your best model
root_dir = "/Users/luisreyes/Sonify/SonifyOCT/OCT_Force_Dataset_Processed"

# ============================================================
# Load model
# ============================================================
vae = VanillaVAE(in_channels=1, latent_dim=64).to(device)
vae.load_state_dict(torch.load(checkpoint_path, map_location=device))
vae.eval()
print(f"✅ Loaded model from {checkpoint_path}")

# ============================================================
# Define transform (same preprocessing as training, but no random augmentations)
# ============================================================
val_transforms = Compose([
    LoadImaged(keys=["frame_t", "frame_next", "frame_prev"]),
    Transposed(keys=["frame_t", "frame_next", "frame_prev"], indices=[1, 0]), 
    EnsureChannelFirstd(keys=["frame_t", "frame_next", "frame_prev"]),
    ResizeD(keys=["frame_t", "frame_next", "frame_prev"], spatial_size=(256,256)),  # 👈 ADD THIS
    ScaleIntensityRanged(keys=["frame_t", "frame_next", "frame_prev"],
                        a_min=0.0, a_max=255.0, b_min=0.0, b_max=1.0, clip=True),
    EnsureTyped(keys=["frame_t", "frame_next", "frame_prev"]),
])

dataset = IOCTVideosDataset(root_dir=root_dir, ext=".jpg", transform=val_transforms, one_acc=1)


video_sequence = []

for i in tqdm(range(len(dataset))):
    data = dataset[i]
    frame_t = data["frame_t"].to(device).unsqueeze(0)  # add batch dim

    with torch.no_grad():
        recons, _, _, _ = vae(frame_t)
    
    recon = recons[0, 0].cpu().numpy()
    video_sequence.append(recon)

# Save as video as mp4
import cv2
video_sequence = np.array(video_sequence)
video_sequence = (video_sequence * 255).astype(np.uint8)
height, width = video_sequence[0].shape
video_path = "reconstructed_sequence.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_writer = cv2.VideoWriter(video_path, fourcc, 10, (width, height), isColor=False)

for frame in video_sequence:
    video_writer.write(frame)

video_writer.release()
print(f"✅ Saved reconstructed video sequence to {video_path}")