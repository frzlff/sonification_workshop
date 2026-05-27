import os
import random
import torch
import matplotlib.pyplot as plt
from models.vanilla_vae import VanillaVAE
from dataset import IOCTVideosDataset
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, ScaleIntensityRanged, EnsureTyped, RandSpatialCropD, ResizeD, Transposed

# ============================================================
# Configuration
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cpu" and torch.backends.mps.is_available():
    device = torch.device("mps")

checkpoint_path = "/Users/luisreyes/Sonify/SonifyOCT/unsupervised_son/checkpoints/vae_epoch012_val0.0232.pth"  # <-- update to your best model
root_dir = "/Users/luisreyes/Sonify/SonifyOCT/OCT_Force_Dataset"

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
# ============================================================
# Load dataset and pick a few samples
# ============================================================
dataset = IOCTVideosDataset(root_dir=root_dir, ext=".jpg", transform=None)

# pick a few random samples
# indices = [10, 50, 100, 200]  # or random.sample(range(len(dataset)), 4)
indices = random.sample(range(len(dataset)), 4)

fig, axs = plt.subplots(len(indices), 2, figsize=(6, 3 * len(indices)))
if len(indices) == 1:
    axs = [axs]  # make iterable for single case

for i, idx in enumerate(indices):
    data = dataset[idx]
    data = val_transforms(data)
    frame_t = data["frame_t"].to(device).unsqueeze(0)  # add batch dim

    with torch.no_grad():
        recons, _, _, _ = vae(frame_t)
    
    inp = frame_t[0, 0].cpu().numpy()
    rec = recons[0, 0].cpu().numpy()

    
    axs[i][0].imshow(inp, cmap="gray")
    axs[i][0].set_title(f"Input #{idx}")
    axs[i][0].axis("off")
    
    axs[i][1].imshow(rec, cmap="gray")
    axs[i][1].set_title("Reconstruction")
    axs[i][1].axis("off")

plt.tight_layout()
plt.show()
