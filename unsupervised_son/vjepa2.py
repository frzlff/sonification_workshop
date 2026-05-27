import torch
from dataset import IOCTVideosDataset
import numpy as np
processor = torch.hub.load('facebookresearch/vjepa2', 'vjepa2_preprocessor')
vjepa2_encoder, vjepa2_ac_predictor = torch.hub.load('facebookresearch/vjepa2', 'vjepa2_vit_large')
root_dir="/Users/luisreyes/Sonify/SonifyOCT/OCT_Force_Dataset"
dataset = IOCTVideosDataset(root_dir=root_dir, ext=".jpg", transform=None, one_acc=1)

def load_images_and_tensorize(frame_prev_path, frame_t_path, frame_next_path):
    from PIL import Image
    frame_prev = Image.open(frame_prev_path).convert("L")  # Grayscale
    frame_t = Image.open(frame_t_path).convert("L")
    frame_next = Image.open(frame_next_path).convert("L")
    frame_prev, frame_t, frame_next = [np.array(img).astype(np.float32) / 255.0 for img in (frame_prev, frame_t, frame_next)]

    frames = torch.cat([torch.tensor(frame_prev).unsqueeze(0).unsqueeze(0),
               torch.tensor(frame_t).unsqueeze(0).unsqueeze(0),
               torch.tensor(frame_next).unsqueeze(0).unsqueeze(0)], dim=0)
    # Make 3-channel by repeating grayscale
    frames = frames.repeat(1, 3, 1, 1)  #
    return frames


for i in range(len(dataset)):
    data = dataset[i]
    frame_prev = data["frame_prev"]
    frame_t = data["frame_t"]
    frame_next = data["frame_next"]
    frames = load_images_and_tensorize(frame_prev, frame_t, frame_next)
    print(frames.shape)

    with torch.no_grad():
        inputs = processor(frames)
        outputs = vjepa2_encoder(inputs)

    inp = frame_t[0, 0].cpu().numpy()
    rec = outputs[0].cpu().numpy().transpose(1, 2, 0)

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(inp, cmap="gray")
    plt.title(f"Input #{i}")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(rec, cmap="gray")
    plt.title("Reconstruction")
    plt.axis("off")

    plt.tight_layout()
    plt.show()