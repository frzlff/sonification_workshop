import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
from typing import Optional

# Import dataset
from dataset import IOCTClipsDataset, ClipTransform

# Import LSTM autoencoder
from models.lstm_ae import LSTMAE


class LSTMFlattenTransform:
    """Transform to convert video clips to flattened features for LSTM AE."""
    
    def __init__(self, flatten_spatial=True, resize_hw=(64, 64)):
        self.flatten_spatial = flatten_spatial
        self.resize_hw = resize_hw
        
    def __call__(self, sample):
        """
        Convert clip from [C, T, H, W] to [T, features] for LSTM input.
        """
        clip_t = sample["clip_t"]
        clip_next = sample["clip_next"]
        
        if isinstance(clip_t, np.ndarray):
            clip_t = torch.from_numpy(clip_t).float()
        if isinstance(clip_next, np.ndarray):
            clip_next = torch.from_numpy(clip_next).float()
            
        # Resize frames if needed
        if self.resize_hw:
            H, W = self.resize_hw
            clip_t = torch.nn.functional.interpolate(clip_t, size=(H, W), mode='bilinear', align_corners=False)
            clip_next = torch.nn.functional.interpolate(clip_next, size=(H, W), mode='bilinear', align_corners=False)
        
        if self.flatten_spatial:
            # Flatten spatial dimensions: [C, T, H, W] -> [T, C*H*W]
            C, T, H, W = clip_t.shape
            clip_t = clip_t.permute(1, 0, 2, 3).reshape(T, -1)  # [T, C*H*W]
            
            C, T, H, W = clip_next.shape
            clip_next = clip_next.permute(1, 0, 2, 3).reshape(T, -1)  # [T, C*H*W]
        else:
            # Keep as [T, C, H, W] for other processing
            clip_t = clip_t.permute(1, 0, 2, 3)
            clip_next = clip_next.permute(1, 0, 2, 3)
            
        return {"clip_t": clip_t, "clip_next": clip_next}


class CombinedTransform:
    """Combined transform that can be pickled for multiprocessing."""
    
    def __init__(self, resize_hw=(64, 64), flip_prob=0.5, flatten_spatial=True):
        self.clip_transform = ClipTransform(resize=resize_hw, flip_prob=flip_prob)
        self.flatten_transform = LSTMFlattenTransform(flatten_spatial=flatten_spatial, resize_hw=resize_hw)
    
    def __call__(self, sample):
        # First apply clip transform (resize, augment)
        sample = self.clip_transform(sample)
        # Then flatten for LSTM input
        sample = self.flatten_transform(sample)
        return sample


class LSTMAutoEncoderTrainer(pl.LightningModule):
    """PyTorch Lightning module for training LSTM Autoencoder on video clips."""
    
    def __init__(self, 
                 input_size: int,
                 hidden_size: int = 128,
                 dropout_ratio: float = 0.2,
                 seq_len: int = 16,
                 learning_rate: float = 1e-4,
                 use_act: bool = True,
                 plot_every_n_epochs: int = 5,
                 video_shape: tuple = (1, 64, 64)):  # (C, H, W) for reconstruction
        super().__init__()
        self.save_hyperparameters()
        
        self.model = LSTMAE(
            input_size=input_size,
            hidden_size=hidden_size,
            dropout_ratio=dropout_ratio,
            seq_len=seq_len,
            use_act=use_act
        )
        # self.model.load_state_dict(torch.load("unsupervised_son/checkpoints/lstm_ae_best.ckpt")['state_dict'], strict=False)
        
        self.learning_rate = learning_rate
        self.plot_every_n_epochs = plot_every_n_epochs
        self.loss_fn = nn.MSELoss()
        self.video_shape = video_shape  # Store for video reconstruction
        
        # For storing validation samples for plotting
        self._val_samples = []
        
    def forward(self, x):
        return self.model(x)
        
    def training_step(self, batch, batch_idx):
        clip_t, clip_next = batch["clip_t"], batch["clip_next"]
        
        # Reconstruct current clip
        reconstructed = self(clip_t)
        loss = self.loss_fn(reconstructed, clip_t)
        
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss
        
    def validation_step(self, batch, batch_idx):
        clip_t, clip_next = batch["clip_t"], batch["clip_next"]
        
        # Reconstruct current clip
        reconstructed = self(clip_t)
        loss = self.loss_fn(reconstructed, clip_t)
        
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        
        # Store samples for plotting
        if batch_idx == 0 and self.current_epoch % self.plot_every_n_epochs == 0:
            self._val_samples.append({
                'original': clip_t[0].detach().cpu(),  # First sample in batch
                'reconstructed': reconstructed[0].detach().cpu(),
                'epoch': self.current_epoch
            })
            
        return loss
        
    def on_validation_epoch_end(self):
        # Plot reconstructions if we have samples
        if self._val_samples:
            self._plot_reconstructions()
            self._val_samples.clear()
            
    def _flatten_to_video(self, flattened_sequence):
        """Convert flattened sequence back to video format [T, C, H, W]."""
        T, features = flattened_sequence.shape
        C, H, W = self.video_shape
        
        # Reshape back to video: [T, features] -> [T, C, H, W]
        video = flattened_sequence.view(T, C, H, W)
        return video
        
    def _plot_reconstructions(self):
        """Plot original vs reconstructed sequences and video frames."""
        if not self._val_samples:
            return
            
        sample = self._val_samples[0]
        original = sample['original']  # [T, features]
        reconstructed = sample['reconstructed']  # [T, features] 
        epoch = sample['epoch']
        
        T, features = original.shape
        
        # Convert back to video format for visualization
        orig_video = self._flatten_to_video(original)  # [T, C, H, W]
        recon_video = self._flatten_to_video(reconstructed)  # [T, C, H, W]
        
        # Create comprehensive visualization
        fig = plt.figure(figsize=(20, 12))
        
        # 1. Feature trajectories (top row)
        time_steps = np.arange(T)
        feature_indices = [0, features//4, features//2, features-1]
        
        for i, feat_idx in enumerate(feature_indices):
            ax = plt.subplot(3, 4, i+1)
            
            orig_feat = original[:, feat_idx].numpy()
            recon_feat = reconstructed[:, feat_idx].numpy()
            
            ax.plot(time_steps, orig_feat, 'b-', label='Original', linewidth=2)
            ax.plot(time_steps, recon_feat, 'r--', label='Reconstructed', linewidth=2)
            ax.set_title(f'Feature {feat_idx}')
            ax.set_xlabel('Time Step')
            ax.set_ylabel('Value')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 2. Video frames comparison (middle and bottom rows)
        # Show frames at different time points
        frame_indices = [0, T//3, 2*T//3, T-1]
        
        for i, t_idx in enumerate(frame_indices):
            # Original frames (middle row)
            ax = plt.subplot(3, 4, 5 + i)
            if orig_video.shape[1] == 1:  # Grayscale
                ax.imshow(orig_video[t_idx, 0].numpy(), cmap='gray', vmin=0, vmax=1)
            else:  # RGB
                ax.imshow(orig_video[t_idx].permute(1, 2, 0).numpy())
            ax.set_title(f'Original Frame {t_idx}')
            ax.axis('off')
            
            # Reconstructed frames (bottom row)
            ax = plt.subplot(3, 4, 9 + i)
            if recon_video.shape[1] == 1:  # Grayscale
                ax.imshow(recon_video[t_idx, 0].numpy(), cmap='gray', vmin=0, vmax=1)
            else:  # RGB
                ax.imshow(recon_video[t_idx].permute(1, 2, 0).numpy())
            ax.set_title(f'Reconstructed Frame {t_idx}')
            ax.axis('off')
        
        plt.suptitle(f'LSTM Autoencoder Reconstruction - Epoch {epoch}', fontsize=16)
        plt.tight_layout()
        
        # Save plot
        os.makedirs("./reconstruction_plots", exist_ok=True)
        plt.savefig(f"./reconstruction_plots/lstm_ae_epoch_{epoch}.png", dpi=100, bbox_inches='tight')
        plt.close()
        
        # Also save video sequences as separate files for detailed inspection
        self._save_video_sequence(orig_video, recon_video, epoch)
    
    def _save_video_sequence(self, orig_video, recon_video, epoch):
        """Save individual video frames for detailed inspection."""
        os.makedirs("./video_reconstructions", exist_ok=True)
        
        T = orig_video.shape[0]
        
        # Create a grid showing original and reconstructed side by side
        fig, axes = plt.subplots(2, min(T, 8), figsize=(min(T, 8) * 3, 6))
        if T == 1:
            axes = axes.reshape(2, 1)
        
        frames_to_show = np.linspace(0, T-1, min(T, 8), dtype=int)
        
        for i, t_idx in enumerate(frames_to_show):
            # Original frame
            ax_orig = axes[0, i] if T > 1 else axes[0]
            if orig_video.shape[1] == 1:  # Grayscale
                ax_orig.imshow(orig_video[t_idx, 0].numpy(), cmap='gray', vmin=0, vmax=1)
            else:  # RGB
                ax_orig.imshow(orig_video[t_idx].permute(1, 2, 0).numpy())
            ax_orig.set_title(f'Orig t={t_idx}')
            ax_orig.axis('off')
            
            # Reconstructed frame
            ax_recon = axes[1, i] if T > 1 else axes[1]
            if recon_video.shape[1] == 1:  # Grayscale
                ax_recon.imshow(recon_video[t_idx, 0].numpy(), cmap='gray', vmin=0, vmax=1)
            else:  # RGB
                ax_recon.imshow(recon_video[t_idx].permute(1, 2, 0).numpy())
            ax_recon.set_title(f'Recon t={t_idx}')
            ax_recon.axis('off')
        
        plt.suptitle(f'Video Sequence Reconstruction - Epoch {epoch}', fontsize=14)
        plt.tight_layout()
        plt.savefig(f"./video_reconstructions/video_seq_epoch_{epoch}.png", dpi=150, bbox_inches='tight')
        plt.close()
        plt.savefig(f"./reconstruction_plots/lstm_ae_epoch_{epoch}.png", dpi=100, bbox_inches='tight')
        plt.close()
        
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.8, patience=10
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss',
                'frequency': 1
            }
        }


def create_dataset_and_loaders(root_dir: str, 
                             clip_len: int = 16,
                             batch_size: int = 8,
                             val_split: float = 0.2,
                             num_workers: int = 4,
                             resize_hw: tuple = (256, 256),
                             ext: str = ".jpg"):
    """Create dataset and data loaders."""
    
    # Create combined transform that can be pickled
    combined_transform = CombinedTransform(
        resize_hw=resize_hw, 
        flip_prob=0.5, 
        flatten_spatial=True
    )
    
    # Create dataset
    dataset = IOCTClipsDataset(
        root_dir=root_dir,
        transform=combined_transform,
        ext=ext,
        clip_len=clip_len,
        stride=clip_len // 2,  # 50% overlap
        skip_static=10
    )
    
    print(f"Total dataset size: {len(dataset)}")
    
    if len(dataset) == 0:
        raise ValueError(f"No clips found in {root_dir}. Check path and file extensions.")
    
    # Split dataset
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=True if num_workers > 0 else False,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=True if num_workers > 0 else False,
        pin_memory=True
    )
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    return train_loader, val_loader, dataset


def main(args=None):
    parser = argparse.ArgumentParser(description='Train LSTM Autoencoder on iOCT clips')
    parser.add_argument('--root_dir', type=str, default="/Users/luisreyes/Sonify/SonifyOCT/OCT_Force_Dataset",
                        help='Path to dataset root directory')
    parser.add_argument('--clip_len', type=int, default=8,
                        help='Number of frames per clip')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for training')
    parser.add_argument('--max_epochs', type=int, default=200,
                        help='Maximum number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--hidden_size', type=int, default=128,
                        help='LSTM hidden size')
    parser.add_argument('--dropout', type=float, default=0.2,
                        help='LSTM dropout ratio')
    parser.add_argument('--val_split', type=float, default=0.2,
                        help='Validation split ratio')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loader workers')
    parser.add_argument('--resize_hw', type=int, nargs=2, default=[128, 128],
                        help='Resize height and width for frames')
    parser.add_argument('--ext', type=str, default='.jpg',
                        help='Frame file extension')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                        help='Directory to save model checkpoints')
    parser.add_argument('--log_dir', type=str, default='./logs',
                        help='Directory for tensorboard logs')
    
    if args is None:
        args = parser.parse_args()
    else:
        args = parser.parse_args(args)
    
    # Create data loaders
    train_loader, val_loader, dataset = create_dataset_and_loaders(
        root_dir=args.root_dir,
        clip_len=args.clip_len,
        batch_size=args.batch_size,
        val_split=args.val_split,
        num_workers=args.num_workers,
        resize_hw=tuple(args.resize_hw),
        ext=args.ext
    )
    
    # Get input size from a sample
    sample_batch = next(iter(train_loader))
    input_size = sample_batch["clip_t"].shape[-1]  # Last dimension is features
    print(f"Input size for LSTM: {input_size}")
    
    # Calculate video shape from resize_hw and input_size
    C = 1  # Assuming grayscale
    H, W = tuple(args.resize_hw)
    video_shape = (C, H, W)
    print(f"Video shape for reconstruction: {video_shape}")
    
    # Create model
    model = LSTMAutoEncoderTrainer(
        input_size=input_size,
        hidden_size=args.hidden_size,
        dropout_ratio=args.dropout,
        seq_len=args.clip_len,
        learning_rate=args.learning_rate,
        use_act=True,
        plot_every_n_epochs=5,
        video_shape=video_shape
    )
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=args.checkpoint_dir,
        filename='lstm_ae_best',
        monitor='val_loss',
        mode='min',
        save_top_k=3,
        save_last=True,
        auto_insert_metric_name=False
    )
    if checkpoint_callback.best_model_path:
        print(f"Resuming from checkpoint: {checkpoint_callback.best_model_path}")
        # Load from checkpoint if exists
   
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=20,
        mode='min',
        verbose=True
    )
    
    # Logger
    logger = TensorBoardLogger(args.log_dir, name="lstm_autoencoder")
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        callbacks=[checkpoint_callback, early_stopping],
        logger=logger,
        accelerator='mps',
        devices='auto',
        precision='16-mixed' if torch.cuda.is_available() else '32',
        log_every_n_steps=10,
        val_check_interval=0.5,
        enable_progress_bar=True,
        gradient_clip_val=1.0
    )
    
    print("Starting LSTM Autoencoder training...")
    print(f"Model config: hidden_size={args.hidden_size}, dropout={args.dropout}")
    print(f"Data config: clip_len={args.clip_len}, batch_size={args.batch_size}")
    print(f"Input shape: [batch, {args.clip_len}, {input_size}]")
    
    # Train the model
    trainer.fit(model, train_loader, val_loader)
    
    print("Training completed!")
    print(f"Best model checkpoint: {checkpoint_callback.best_model_path}")
    
    # Test the best model
    if checkpoint_callback.best_model_path:
        print("Loading best model for final evaluation...")
        best_model = LSTMAutoEncoderTrainer.load_from_checkpoint(
            checkpoint_callback.best_model_path
        )
        trainer.test(best_model, val_loader)


if __name__ == "__main__":
    main()