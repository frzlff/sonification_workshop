import torch
import os
import glob


PATH = "/Users/luisreyes/Sonify/SonifyOCT/data/data_sample/06_28_23/b_i3"


model = torch.hub.load(
    "tum-vision/flowfeat",
    "flowfeat",
    name="dinov2_vits14_yt",   # model variant
    pretrained=True
)

model.eval()

img_path = "/Users/luisreyes/Sonify/SonifyOCT/data/data_sample_with_tip/06_28_23/b_i3/b_scans000003_1687979370.1850834.jpg"
img_path = "/Users/luisreyes/Sonify/SonifyOCT/data/data_sample_full/08_08_23/f_i2/b_scans000078_1691512426.37475.jpg"
# img_path = "/Users/luisreyes/Sonify/SonifyOCT/data/data_sample_with_tip/08_01_23/f_i7/b_scans000076_1690913405.6917741.jpg"

def load_image(image_path):
    from PIL import Image
    import torchvision.transforms as T

    img = Image.open(image_path).convert("RGB")
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    img = transform(img).unsqueeze(0)  # Add batch dimension
    return img

image = load_image(img_path)

with torch.no_grad():
    y_enc, y_dec = model(image)

print(y_dec.shape)
# Visualize y_dec with pca
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np
pca = PCA(n_components=3)
y_dec_np = y_dec.squeeze().cpu().numpy()   # shape: C x H x W

# transpose to H x W x C
y_dec_np = np.transpose(y_dec_np, (1, 2, 0))   # now H x W x C

h, w, c = y_dec_np.shape

# reshape for PCA
y_dec_reshaped = y_dec_np.reshape(-1, c)

# PCA to 3 dimensions
pca = PCA(n_components=3)
y_dec_pca = pca.fit_transform(y_dec_reshaped)

# reshape back to image
y_dec_pca_img = y_dec_pca.reshape(h, w, 3)

# normalize
y_dec_pca_img = (y_dec_pca_img - y_dec_pca_img.min()) / (y_dec_pca_img.max() - y_dec_pca_img.min())

# Can we filter background from pca?


components = ["PC1", "PC2", "PC3"]

for i in range(3):
    plt.figure(figsize=(5,5))
    plt.title(components[i])
    plt.imshow(y_dec_pca_img[:, :, i], cmap="viridis")
    plt.colorbar()
    plt.axis("off")
    plt.show()
    # Show binary mask of high values
    plt.figure(figsize=(5,5))
    plt.title(f"{components[i]} - Binary Mask")
    binary_mask = y_dec_pca_img[:, :, i] > 0.8
    plt.imshow(binary_mask, cmap="gray")
    plt.axis("off")
    plt.show()