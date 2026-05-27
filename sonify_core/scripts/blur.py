path = "/Users/luisreyes/Sonify/icra-2024-dataset/data sample/08_08_23/f_i1/b_scans000148_1691512361.9750886.jpg"

# SHow image and show one version of it with blurring for denoising of iOCT

from PIL import Image, ImageFilter
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os
import glob

img = Image.open(path)
blurred = img.filter(ImageFilter.GaussianBlur(radius=3))
# blurred = img.filter(ImageFilter.MedianFilter(size=5))
# blurred = img.filter(ImageFilter.BoxBlur(radius=5))
# blurred = img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
# blurred = img.filter(ImageFilter.MinFilter(size=5))

# Convert images to numpy arrays for better visualization with matplotlib
img_np = np.array(img)
blurred_np = np.array(blurred) 
# Display original and blurred images side by side
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(img_np, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title("Blurred Image")
plt.imshow(blurred_np, cmap='gray') 
plt.axis('off')
plt.show()