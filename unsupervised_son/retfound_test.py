import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
import models_vit as models
from huggingface_hub import hf_hub_download
from pytorch_grad_cam import GradCAM
np.set_printoptions(threshold=np.inf)
np.random.seed(1)
torch.manual_seed(1)

def prepare_model(chkpt_dir, arch='RETFound_mae'):
    
    # load model
    checkpoint = torch.load(chkpt_dir, map_location='cpu', weights_only=False)
    
    # build model
    if arch=='RETFound_mae':
        model = models.__dict__[arch](
            img_size=224,
            num_classes=5,
            drop_path_rate=0,
            global_pool=True,
        )
        msg = model.load_state_dict(checkpoint, strict=False)
    else:
        model = models.__dict__[arch](
            num_classes=5,
            drop_path_rate=0,
            args=None,
        )
        msg = model.load_state_dict(checkpoint['teacher'], strict=False)
    return model

def run_one_image(img, model, arch):
    
    x = torch.tensor(img)
    x = x.unsqueeze(dim=0)
    x = torch.einsum('nhwc->nchw', x)
    
    x = x.to(device, non_blocking=True)
    latent = model.forward_features(x.float())
    
    if arch=='dinov2_large':
        latent = latent[:, 1:, :].mean(dim=1,keepdim=True)
        latent = nn.LayerNorm(latent.shape[-1], eps=1e-6).to(device)(latent)
    
    latent = torch.squeeze(latent)

    return latent

chkpt_dir = hf_hub_download(repo_id="YukunZhou/RETFound_dinov2_meh", filename="RETFound_dinov2_meh.pth")
data_path = '/Users/luisreyes/Sonify/SonifyOCT/data/OCT_Force_Dataset/06_28_23/b_i4/b_scans000076_1687979532.427042.jpg'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
arch='RETFound_mae'

model = prepare_model(chkpt_dir, arch)
model.to(device)
model.eval()


img = Image.open(data_path).convert("RGB")
img = img.resize((224, 224))
img = np.array(img) / 255.0

latent = run_one_image(img, model, arch)
print(latent.shape)