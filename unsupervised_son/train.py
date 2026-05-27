import os
import random
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import Dataset, DataLoader
from monai.transforms import (
    Compose, LoadImaged, EnsureTyped,
    RandFlipd, RandAffined,
    ScaleIntensityRanged, EnsureChannelFirstd,
    Transposed
)
from monai.transforms import ResizeD, RandSpatialCropd

from monai.data import Dataset as MonaiDataset
from monai.data.utils import list_data_collate
from tqdm import tqdm
import numpy as np
from models.vanilla_vae import VanillaVAE  # adjust import path if needed
from dataset import IOCTVideosDataset
from multiprocessing import freeze_support
import matplotlib.pyplot as plt

checkpoint_path = "/Users/luisreyes/Sonify/SonifyOCT/unsupervised_son/checkpoints/best_so_far.pth"

if __name__ == "__main__":
    # ============================================================
    #  MONAI transforms (shared random state across both keys)
    # ============================================================
    train_transforms = Compose([
        LoadImaged(keys=["frame_t", "frame_next", "frame_prev"]),
        Transposed(keys=["frame_t", "frame_next", "frame_prev"], indices=[1, 0]), 
        EnsureChannelFirstd(keys=["frame_t", "frame_next", "frame_prev"]),

        ResizeD(keys=["frame_t", "frame_next", "frame_prev"], spatial_size=(256,256)),

        ScaleIntensityRanged(keys=["frame_t", "frame_next", "frame_prev"],
                            a_min=0.0, a_max=255.0, b_min=0.0, b_max=1.0, clip=True),
        RandFlipd(keys=["frame_t", "frame_next", "frame_prev"], prob=1, spatial_axis=1),
        RandAffined(keys=["frame_t", "frame_next", "frame_prev"], prob=0.5,
                    rotate_range=(0, 0, 0.087),  # ~±5 degrees
                    mode="bilinear"),
        EnsureTyped(keys=["frame_t", "frame_next", "frame_prev"]),
    ])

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
    #  Dataset + Dataloaders
    # ============================================================
    root_dir = "/Users/luisreyes/Sonify/SonifyOCT/OCT_Force_Dataset"
    dataset = IOCTVideosDataset(root_dir=root_dir, ext=".jpg")

    # Train/val split
    num_train = int(0.8 * len(dataset))
    num_val = len(dataset) - num_train
    train_ds, val_ds = torch.utils.data.random_split(dataset, [num_train, num_val])

    train_ds = MonaiDataset(data=train_ds, transform=train_transforms)
    val_ds = MonaiDataset(data=val_ds, transform=val_transforms)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=4, collate_fn=list_data_collate)
    val_loader   = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=4, collate_fn=list_data_collate)
    print(f"Training samples: {len(train_ds)} | Validation samples: {len(val_ds)}")
    print(f"Total samples: {len(dataset)}")


    # ============================================================
    #  Model + Optimizer
    # ============================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Add mps option
    if device.type == "cpu" and torch.backends.mps.is_available():
        device = torch.device("mps")
    vae = VanillaVAE(in_channels=1, latent_dim=64).to(device)
    vae.load_state_dict(torch.load(checkpoint_path, map_location=device))
    optimizer = optim.Adam(vae.parameters(), lr=1e-4)

    λ_smooth = 0.001
    epochs = 100
    best_val_loss = float("inf")
    os.makedirs("checkpoints", exist_ok=True)


    # ============================================================
    #  Training Loop
    # ============================================================
    for epoch in range(epochs):
        vae.train()
        train_loss = 0
        recon_loss_total = 0
        kld_loss_total = 0
        smooth_loss_total = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            frame_t = batch["frame_t"].to(device)
            frame_next = batch["frame_next"].to(device)

            # # Viz Debug
            # print(f"frame_t: {frame_t.shape}, frame_next: {frame_next.shape}")
            # plt.imshow(frame_t[0,0].cpu().numpy(), cmap="gray")
            # plt.show()
            # exit()


            # Optional time-reversal augmentation
            if random.random() < 0.5:
                frame_t, frame_next = frame_next, frame_t

            recons, _, mu, log_var = vae(frame_t)
            _, _, mu_next, _ = vae(frame_next)
            target = frame_t

            # Predict next frame occasionally, to understand dynamics
            if random.random() < 0.5:
                target = frame_next


            loss_dict = vae.loss_function(recons, target, mu, log_var, M_N=0.1 / len(train_loader))
            recon_loss = loss_dict["Reconstruction_Loss"]
            kld_loss = -loss_dict["KLD"]
            smooth_loss = torch.mean((mu_next - mu.detach()) ** 2)

            total_loss = loss_dict["loss"] + λ_smooth * smooth_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            train_loss += total_loss.item()
            recon_loss_total += recon_loss.item()
            kld_loss_total += kld_loss.item()
            smooth_loss_total += smooth_loss.item()

        avg_train_loss = train_loss / len(train_loader)
        print(f"Epoch {epoch+1} | Train={avg_train_loss} | Recon={recon_loss_total/len(train_loader)} | KLD={kld_loss_total/len(train_loader)} | Smooth={smooth_loss_total/len(train_loader)}")

        # -------------------- Validation --------------------
        vae.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                frame_t = batch["frame_t"].to(device)
                frame_next = batch["frame_next"].to(device)

                recons, _, mu, log_var = vae(frame_t)
                _, _, mu_next, _ = vae(frame_next)
                loss_dict = vae.loss_function(recons, frame_next, mu, log_var, M_N=1.0 / len(val_loader))
                smooth_loss = torch.mean((mu_next - mu.detach()) ** 2)
                val_loss += (loss_dict["loss"] + λ_smooth * smooth_loss).item()

        avg_val_loss = val_loss / len(val_loader)
        print(f" → Validation Loss: {avg_val_loss}")

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(vae.state_dict(), f"checkpoints/vae_epoch{epoch+1:03d}_val{avg_val_loss:.4f}.pth")
            print(" ✅ Saved best model.")

    print("Training complete ✅")
