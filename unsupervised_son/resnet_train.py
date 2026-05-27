import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from monai.data import Dataset as MonaiDataset
from monai.data.utils import list_data_collate
from dataset import ClipTransform, IOCTClipsDataset
import torch
import torch.nn.functional as F
from torchvision.models.video import r3d_18
from tqdm import tqdm
import os

checkpoint_path = "/Users/luisreyes/Sonify/SonifyOCT/unsupervised_son/checkpoints/best_so_far.pth"

if __name__ == "__main__":
    # ============================================================
    #  MONAI transforms (shared random state across both keys)
    # ============================================================
    transform = ClipTransform(resize=(128,128), flip_prob=0.5)
    val_trans = ClipTransform(resize=(128,128), flip_prob=0.0)


    # ============================================================
    #  Dataset + Dataloaders
    # ============================================================
    root_dir = "/Users/luisreyes/Sonify/SonifyOCT/OCT_Force_Dataset"
    dataset = IOCTClipsDataset(root_dir=root_dir, ext=".jpg")

    # Train/val split
    num_train = int(0.8 * len(dataset))
    num_val = len(dataset) - num_train
    train_ds, val_ds = torch.utils.data.random_split(dataset, [num_train, num_val])

    train_ds.dataset.transform = transform
    val_ds.dataset.transform = val_trans

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0, collate_fn=list_data_collate)
    val_loader   = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0, collate_fn=list_data_collate)
    print(f"Training samples: {len(train_ds)} | Validation samples: {len(val_ds)}")
    print(f"Total samples: {len(dataset)}")

    best_val_loss = float("inf")
    os.makedirs("checkpoints_resnet", exist_ok=True)


    # ============================================================
    #  Model + Optimizer
    # ============================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Add mps option
    if device.type == "cpu" and torch.backends.mps.is_available():
        device = torch.device("mps")
    model = r3d_18(weights="KINETICS400_V1")
    model = model.to(device)
    model.stem[0].weight.data = model.stem[0].weight.mean(dim=1, keepdim=True)  # grayscale
    model.fc = torch.nn.Identity()  # remove classifier → get latent features

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

    epochs = 20
    # 3. Training loop
    for epoch in range(epochs):
        for i, batch in tqdm(enumerate(train_loader), desc=f"Epoch {epoch+1}/{epochs}"):
            clip_t = batch["clip_t"].to(device)       # [B, 1, T, H, W]
            clip_next = batch["clip_next"].to(device) # [B, 1, T, H, W]

            z_t = model(clip_t.to(device))
            z_next = model(clip_next.to(device))
    
            # Smoothness
            L_smooth = torch.mean((z_t - z_next)**2)
    
            # Simple contrastive negatives (shuffle within batch)
            perm = torch.randperm(z_t.size(0))
            z_neg = z_next[perm]
            sim_pos = F.cosine_similarity(z_t, z_next)
            sim_neg = F.cosine_similarity(z_t, z_neg)
            τ = 0.1
            L_contrast = -torch.log(torch.exp(sim_pos/τ) / (torch.exp(sim_pos/τ) + torch.exp(sim_neg/τ))).mean()

            L = L_smooth + 0.2 * L_contrast

            # Print loss every 100 iters
            if (epoch * len(train_loader) + i) % 100 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(train_loader)}], Loss: {L.item():.4f}")

            optimizer.zero_grad()
            L.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        if epoch % 500 == 0:
            with torch.no_grad():
                for batch in tqdm(val_loader, total=len(val_loader), desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                    clip_t = batch["clip_t"].to(device)
                    clip_next = batch["clip_next"].to(device)

                    z_t = model(clip_t)
                    z_next = model(clip_next)

                    L_smooth = torch.mean((z_t - z_next) ** 2)
                    perm = torch.randperm(z_t.size(0))
                    z_neg = z_next[perm]
                    sim_pos = F.cosine_similarity(z_t, z_next)
                    sim_neg = F.cosine_similarity(z_t, z_neg)
                    τ = 0.1
                    L_contrast = -torch.log(
                        torch.exp(sim_pos / τ) /
                        (torch.exp(sim_pos / τ) + torch.exp(sim_neg / τ))
                    ).mean()

                    L = L_smooth + 0.2 * L_contrast
                    val_loss += L.item()

            avg_val_loss = val_loss / len(val_loader)
            print(f"📉 Validation Loss: {avg_val_loss:.4f}")

            # ============================================================
            # SAVE BEST MODEL
            # ============================================================
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                save_path = f"checkpoints_resnet/r3d_epoch{epoch+1:03d}_val{avg_val_loss:.4f}.pth"
                torch.save(model.state_dict(), save_path)
                print(f"💾 Saved new best model to {save_path}")