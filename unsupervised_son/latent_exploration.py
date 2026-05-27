path = "/Users/luisreyes/Sonify/SonifyOCT/data/OCT_Force_Dataset/08_08_23/f_i1/b_scans000067_1691512357.190338.jpg"

import torch
import numpy as np
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


# -----------------------------------------------------------
# 1. Load DINOv2 model from Torch Hub
# -----------------------------------------------------------
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
model.eval()

# Use the last transformer block’s output
target_block = model.blocks[-1]

features = None


def hook_fn(module, input, output):
    """
    output shape: (1, num_tokens, dim)
    token 0 = CLS token
    tokens 1.. = patches
    """
    global features
    features = output.detach()


target_block.register_forward_hook(hook_fn)


# -----------------------------------------------------------
# 2. Image preprocessing
# -----------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize(518),
    transforms.CenterCrop(518),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])

img = Image.open(path).convert("RGB")
inp = transform(img).unsqueeze(0)


# -----------------------------------------------------------
# 3. Forward pass to populate features from the hook
# -----------------------------------------------------------
_ = model(inp)

# features: (1, num_tokens, dim)
patch_tokens = features[:, 1:, :]           # remove CLS token
patch_tokens = patch_tokens.squeeze(0)      # (num_patches, dim)

num_patches = patch_tokens.shape[0]

# DINOv2 ViT-B/14 = 14×14 = 196 patches
h = w = int(np.sqrt(num_patches))
patch_tokens = patch_tokens.reshape(h, w, -1).cpu().numpy()


# -----------------------------------------------------------
# 4. PCA → 3 components → RGB
# -----------------------------------------------------------
flat = patch_tokens.reshape(-1, patch_tokens.shape[-1])
N_COMPONENTS = 4
pca = PCA(n_components=N_COMPONENTS)
pca_result = pca.fit_transform(flat)
pca_result = pca_result.reshape(h, w, N_COMPONENTS)

# Normalize to [0, 1]
pca_min = pca_result.min(axis=(0,1), keepdims=True)
pca_max = pca_result.max(axis=(0,1), keepdims=True)
pca_norm = (pca_result - pca_min) / (pca_max - pca_min + 1e-6)

# Convert to image
pca_norm = pca_norm[:, :, 1:]
pca_img = Image.fromarray((pca_norm * 255).astype(np.uint8))
pca_img = pca_img.resize(img.size, Image.NEAREST)


# -----------------------------------------------------------
# 5. Display
# -----------------------------------------------------------
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(img)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("DINOv2 PCA Feature Map")
plt.imshow(pca_img)
plt.axis("off")

plt.show()
