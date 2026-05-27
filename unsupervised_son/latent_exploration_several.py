import cv2
import torch
import numpy as np
from torchvision import transforms
from PIL import Image
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


# ----------------------------------------------------------
# Load DINOv2 (torch hub)
# ----------------------------------------------------------
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14")
model.eval()

target_block = model.blocks[-1]
features_list = []


def hook_fn(module, input, output):
    # output shape (1, num_tokens, dim)
    features_list.append(output.detach())


target_block.register_forward_hook(hook_fn)

# ----------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize(518),
    transforms.CenterCrop(518),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    ),
])


# ----------------------------------------------------------
# Load all images in the "column"
# ----------------------------------------------------------
# image_paths = [
#     "/Users/luisreyes/Sonify/SonifyOCT/data/OCT_Force_Dataset/08_08_23/f_i1/b_scans000017_1691512354.2476094.jpg",
#     "/Users/luisreyes/Sonify/SonifyOCT/data/OCT_Force_Dataset/08_08_23/f_i1/b_scans000071_1691512357.417199.jpg",
#     "/Users/luisreyes/Sonify/SonifyOCT/data/OCT_Force_Dataset/08_08_23/f_i1/b_scans000031_1691512355.084593.jpg",
#     "/Users/luisreyes/Sonify/SonifyOCT/data/OCT_Force_Dataset/08_08_23/f_i1/b_scans000150_1691512362.1138444.jpg"
# ]

image_paths = [
    "/Users/luisreyes/Sonify/SonifyOCT/data/data_sample_injection/SonBscans/C/Image/00740.png",
    "/Users/luisreyes/Sonify/SonifyOCT/data/data_sample_injection/SonBscans/C/Image/00960.png",
    "/Users/luisreyes/Sonify/SonifyOCT/data/data_sample_injection/SonBscans/C/Image/00630.png",
    "/Users/luisreyes/Sonify/SonifyOCT/data/data_sample_injection/SonBscans/C/Image/00690.png"
]

def preprocess_ioct_image(path):
    # Load as grayscale
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = img.astype(np.uint8)

    # --- 1. CLAHE ---
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
    img_clahe = clahe.apply(img)

    return Image.fromarray(img_clahe).convert("RGB")

imgs = [Image.open(p).convert("RGB") for p in image_paths]
# Apply clahe to imgs
inputs = [transform(i).unsqueeze(0) for i in imgs]

# Forward pass for each image
with torch.no_grad():
    for inp in inputs:
        features_list.clear()
        _ = model(inp)
        patch_tokens = features_list[0][:, 1:, :]  # remove CLS
        patch_tokens = patch_tokens.squeeze(0)     # (num_patches, dim)
        if 'all_patches' not in locals():
            all_patches = patch_tokens
        else:
            all_patches = torch.cat([all_patches, patch_tokens], dim=0)

# all_patches: (4 * 196, dim)



# ----------------------------------------------------------
# PCA on ALL patches from ALL images
# ----------------------------------------------------------
pca = PCA(n_components=3)
pca_result = pca.fit_transform(all_patches.cpu().numpy())  # (784, 3)


# ----------------------------------------------------------
# For each image: extract its PCA slice and reshape
# ----------------------------------------------------------
H = W = int(np.sqrt(patch_tokens.shape[0]))  # e.g., 14x14

idx = 0
pca_images = []

def prepare_mask(self, mask_image_numpy, grid_size, resize_scale):
    cropped_mask_image_numpy = mask_image_numpy[:int(grid_size[0]*self.model.patch_size*resize_scale), :int(grid_size[1]*self.model.patch_size*resize_scale)]
    image = Image.fromarray(cropped_mask_image_numpy)
    resized_mask = image.resize((grid_size[1], grid_size[0]), resample=Image.Resampling.NEAREST)
    resized_mask = np.asarray(resized_mask).flatten()
    return resized_mask

def get_embedding_visualization(self, tokens, grid_size, resized_mask=None):
    pca = PCA(n_components=3)
    if resized_mask is not None:
      tokens = tokens[resized_mask]
    reduced_tokens = pca.fit_transform(tokens.astype(np.float32))
    if resized_mask is not None:
      tmp_tokens = np.zeros((*resized_mask.shape, 3), dtype=reduced_tokens.dtype)
      tmp_tokens[resized_mask] = reduced_tokens
      reduced_tokens = tmp_tokens
    reduced_tokens = reduced_tokens.reshape((*grid_size, -1))
    normalized_tokens = (reduced_tokens-np.min(reduced_tokens))/(np.max(reduced_tokens)-np.min(reduced_tokens))
    return normalized_tokens

for img in imgs:
    patch_count = H * W
    block = pca_result[idx : idx + patch_count]
    idx += patch_count

    block = block.reshape(H, W, 3)

    # Normalize to [0,1]
    block_min = block.min(axis=(0, 1), keepdims=True)
    block_max = block.max(axis=(0, 1), keepdims=True)
    block = (block - block_min) / (block_max - block_min + 1e-6)

    # Upscale to input image size
    vis = Image.fromarray((block * 255).astype(np.uint8))
    vis = vis.resize(img.size, Image.NEAREST)

    # Background removal using PC1
    pc1 = block[:, :, 0]
    mask = pc1 > pc1.mean()  # simple threshold
    mask = Image.fromarray((mask * 255).astype(np.uint8)).resize(img.size, Image.NEAREST)
    # mask = np.array(mask)

    # Apply mask
    vis = np.array(vis)
    # Mask half the values
    # mask = np.array(mask) // 255
    vis[mask == 0] = 0

    pca_images.append(vis)



# ----------------------------------------------------------
# Show results
# ----------------------------------------------------------
plt.figure(figsize=(12, 10))
for i, (orig, pca_vis) in enumerate(zip(imgs, pca_images)):
    plt.subplot(4, 2, 2*i+1)
    plt.imshow(orig)
    plt.axis("off")
    plt.subplot(4, 2, 2*i+2)
    plt.imshow(pca_vis)
    plt.axis("off")
plt.show()
