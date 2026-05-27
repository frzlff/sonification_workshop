import torch
from torchvision.models.video import r3d_18
from dataset import IOCTClipsDataset, ClipTransform
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# ----------------------------
# Load trained model
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = r3d_18(weights=None)
model.stem[0].weight.data = model.stem[0].weight.mean(dim=1, keepdim=True)
model.fc = torch.nn.Identity()
model.load_state_dict(torch.load("/Users/luisreyes/Sonify/SonifyOCT/unsupervised_son/checkpoints_resnet/r3d_epoch001_val0.0536.pth", map_location=device))
model = model.to(device)
model.eval()

# ---------------------------8
# Dataset & transforms
# ----------------------------
root_dir = "/Users/luisreyes/Sonify/SonifyOCT/OCT_Force_Dataset"
transform = ClipTransform(resize=(128, 128), flip_prob=0.0)
dataset = IOCTClipsDataset(root_dir=root_dir, ext=".jpg", transform=transform, one_acc=8, stride=1, clip_len=1)

# Pick a single acquisition or video
embeddings = []
for i in range(len(dataset)):
    sample = dataset[i]
    clip_t = sample["clip_t"].unsqueeze(0)     # [1,C,T,H,W]
    # clip_t = clip_t[:, :, 0:1, :, :].to(device)  # downsample temporal for speed

    with torch.no_grad():
        z_t = model(clip_t)
        embeddings.append(z_t.cpu().numpy())

embeddings = np.concatenate(embeddings, axis=0)  # [N, D]
print("Embeddings shape:", embeddings.shape)  # (N_clips, latent_dim)

diff = np.linalg.norm(np.diff(embeddings, axis=0), axis=1)
plt.plot(diff)
plt.title("Latent trajectory magnitude")
plt.xlabel("Frame")
plt.ylabel("‖z_t - z_{t+1}‖")
plt.show()

# Cluster embeddings and show clusters
from sklearn.cluster import KMeans
num_clusters = 5
kmeans = KMeans(n_clusters=num_clusters, random_state=0).fit(embeddings)
labels = kmeans.labels_ 
plt.figure(figsize=(10, 5))
plt.scatter(range(len(embeddings)), [0]*len(embeddings), c=labels, cmap='tab10', s=10)
plt.title("KMeans Clustering of Latent Embeddings")
plt.xlabel("Frame")
plt.yticks([])
plt.show()
