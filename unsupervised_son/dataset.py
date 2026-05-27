import os
import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
from torchvision import transforms
import torchvision.transforms as T


class IOCTVideosDataset(Dataset):
    """
    Loads iOCT videos stored as subfolders of consecutive frames.
    Each __getitem__ returns frame_t, frame_t+1, and optionally frame_t-1.
    Skips initial static frames if requested.
    """

    def __init__(self, root_dir, transform=None, ext=".npy", skip_static=10, include_prev=True, one_acc=-1):
        """
        Args:
            root_dir (str): path to dataset root (structured as root/acquisition/video/frames)
            transform: optional MONAI transform pipeline
            ext (str): file extension (.npy, .jpg, .png, etc.)
            skip_static (int): number of initial static frames to skip per video
            include_prev (bool): whether to include frame_{t-1}
        """
        self.root_dir = root_dir
        self.transform = transform
        self.ext = ext
        self.include_prev = include_prev

        self.index = []
        self.acq_dates = sorted(os.listdir(root_dir))
        if one_acc >= 0:
            self.acq_dates = [self.acq_dates[one_acc]]
            print(self.acq_dates)

        for acq in self.acq_dates:
            if acq.endswith("_seg") or acq == ".DS_Store":
                continue

            videos = sorted(os.listdir(os.path.join(root_dir, acq)))
            for vid in videos:
                if vid.endswith("_seg") or vid == ".DS_Store":
                    continue
                vid_path = os.path.join(root_dir, acq, vid)
                frames = sorted([f for f in os.listdir(vid_path) if f.endswith(ext)])

                if len(frames) < 3:
                    continue  # not enough frames for triplets

                if skip_static > 0:
                    frames = frames[skip_static:]

                # Build frame triplets
                for i in range(1, len(frames) - 1):  # leave room for prev and next
                    self.index.append((
                        vid_path,
                        frames[i - 1],  # previous
                        frames[i],      # current
                        frames[i + 1]   # next
                    ))

    def __len__(self):
        return len(self.index)

    def load_frame(self, path):
        """Load a single frame as float32 numpy."""
        if self.ext == ".npy":
            img = np.load(path)
        else:
            img = np.array(Image.open(path).convert("L"))
        img = img.astype(np.float32)
        img /= np.max(img) + 1e-8
        return img

    def __getitem__(self, idx):
        vid_path, f_prev, f_curr, f_next = self.index[idx]

        sample = {
            "frame_t": os.path.join(vid_path, f_curr),
            "frame_next": os.path.join(vid_path, f_next)
        }

        if self.include_prev:
            sample["frame_prev"] = os.path.join(vid_path, f_prev)

        if self.transform:
            sample = self.transform(sample)

        return sample
          
class IOCTClipsDataset(Dataset):
    """
    Loads iOCT videos as sequences of frames and returns consecutive clips (clip_t, clip_next)
    suitable for self-supervised fine-tuning of R3D models.
    """

    def __init__(self, root_dir, transform=None, ext=".jpg",
                 clip_len=8, stride=8, skip_static=10, one_acc=-1):
        """
        Args:
            root_dir (str): path to dataset root (root/acquisition/video/frames)
            transform: MONAI or Torchvision transform pipeline
            ext (str): frame extension (.jpg, .png, .npy)
            clip_len (int): number of frames per clip
            stride (int): temporal distance between clip_t and clip_next
            skip_static (int): number of initial static frames to skip
            one_acc (int): select only one acquisition (optional)
        """
        self.root_dir = root_dir
        self.transform = transform
        self.ext = ext
        self.clip_len = clip_len
        self.stride = stride

        self.index = []
        acq_dirs = sorted(os.listdir(root_dir))
        if one_acc >= 0:
            acq_dirs = [acq_dirs[one_acc]]
            print(acq_dirs)
        self.acq_dirs = acq_dirs

        for acq in acq_dirs:
            if acq.endswith("_seg") or acq == ".DS_Store":
                continue

            vid_dirs = sorted(os.listdir(os.path.join(root_dir, acq)))
            for vid in vid_dirs:
                if vid.endswith("_seg") or vid == ".DS_Store":
                    continue
                vid_path = os.path.join(root_dir, acq, vid)
                frames = sorted([f for f in os.listdir(vid_path) if f.endswith(ext)])

                if len(frames) < 2 * clip_len + stride:
                    continue  # not enough frames

                if skip_static > 0:
                    frames = frames[skip_static:]

                # Create index pairs (clip_t_start, clip_next_start)
                for i in range(0, len(frames) - 2 * clip_len - stride, clip_len):
                    self.index.append((vid_path, i))
                
                if one_acc >= 0:
                    print(f"Loaded {vid_path} with {len(frames)} frames, {len(self.index)} clips so far.")
                    break  # only one acquisition

    def __len__(self):
        return len(self.index)

    def load_frame(self, path):
        if self.ext == ".npy":
            img = np.load(path)
        else:
            img = np.array(Image.open(path).convert("L"))
        img = img.astype(np.float32)
        img /= np.max(img) + 1e-8
        return img

    def __getitem__(self, idx):
        vid_path, start_idx = self.index[idx]
        frames = sorted([f for f in os.listdir(vid_path) if f.endswith(self.ext)])

        # clip_t and clip_next are adjacent temporal windows
        clip_t_frames = frames[start_idx : start_idx + self.clip_len]
        clip_next_frames = frames[start_idx + self.clip_len : start_idx + 2 * self.clip_len]

        def load_clip(frame_list):
            clip = [self.load_frame(os.path.join(vid_path, f)) for f in frame_list]
            clip = np.stack(clip, axis=0)  # [T, H, W]
            return clip

        clip_t = load_clip(clip_t_frames)
        clip_next = load_clip(clip_next_frames)

        sample = {"clip_t": clip_t, "clip_next": clip_next}

        if self.transform:
            sample = self.transform(sample)

        # Output shape for R3D: [C, T, H, W]
        for k in ["clip_t", "clip_next"]:
            if isinstance(sample[k], np.ndarray):
                sample[k] = np.expand_dims(sample[k], axis=0)  # add channel dim if needed

        return sample

class ClipTransform:
    def __init__(self, resize=(128, 128), flip_prob=0.5):
        self.resize = resize
        self.flip_prob = flip_prob
        self.resize_fn = T.Resize(resize)
        self.to_tensor = T.ToTensor()

    def __call__(self, sample):
        # sample is a dict: {"clip_t": np.ndarray [T,H,W], "clip_next": np.ndarray [T,H,W]}
        clip_t = sample["clip_t"]
        clip_next = sample["clip_next"]

        # Normalize intensities to [0,1] (if not already)
        clip_t = (clip_t - clip_t.min()) / (clip_t.max() - clip_t.min() + 1e-8)
        clip_next = (clip_next - clip_next.min()) / (clip_next.max() - clip_next.min() + 1e-8)

        # Resize each frame
        clip_t = torch.stack([self.resize_fn(self.to_tensor(f)) for f in clip_t])
        clip_next = torch.stack([self.resize_fn(self.to_tensor(f)) for f in clip_next])

        # Random horizontal flip
        if torch.rand(1) < self.flip_prob:
            clip_t = torch.flip(clip_t, dims=[3])
            clip_next = torch.flip(clip_next, dims=[3])

        # Add channel dim (grayscale → [C,T,H,W])
        clip_t = clip_t.permute(1, 0, 2, 3)  # [1,T,H,W]
        clip_next = clip_next.permute(1, 0, 2, 3)

        return {"clip_t": clip_t, "clip_next": clip_next}
          
if __name__ == "__main__":
    # Simple test
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((256, 256)),
    ])
    dataset = IOCTVideosDataset(root_dir="/Users/luisreyes/Sonify/SonifyOCT/OCT_Force_Dataset", ext=".jpg", transform=transform)
    print(f"Dataset size: {len(dataset)}")
    frame_t, frame_next = dataset[100]
    print(f"Frame t shape: {frame_t.shape}, Frame t+1 shape: {frame_next.shape}")

    # Visualize frames
    import matplotlib.pyplot as plt

    frame_t = frame_t.squeeze().cpu().numpy()
    frame_next = frame_next.squeeze().cpu().numpy()

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.title("Frame t")
    plt.imshow(frame_t, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Frame t+1")
    plt.imshow(frame_next, cmap="gray")
    plt.axis("off")

    plt.show()
