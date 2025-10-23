# src/train_champion_cats_robust.py
"""
Robust 50-epoch training with proper tensor size handling and error resilience.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
import glob
import random
from tqdm import tqdm
from model import DualInputNet
from dataset import generate_spectrograms
from collections import Counter

class RobustCatTripletDataset(Dataset):
    """Robust dataset with consistent tensor sizes and error handling."""
    
    def __init__(self, dataframe, samples_per_epoch=800, min_files_per_cat=5):
        self.df = dataframe
        self.samples_per_epoch = samples_per_epoch
        
        # Filter cats with sufficient files
        cat_counts = self.df['cat_id'].value_counts()
        valid_cats = cat_counts[cat_counts >= min_files_per_cat].index
        self.df = self.df[self.df['cat_id'].isin(valid_cats)]
        
        # Group files by cat ID
        self.cat_groups = {}
        for idx, row in self.df.iterrows():
            cat_id = row['cat_id']
            if cat_id not in self.cat_groups:
                self.cat_groups[cat_id] = []
            self.cat_groups[cat_id].append(idx)
        
        self.cat_ids = list(self.cat_groups.keys())
        
        # Pre-validate all files and cache good ones
        print("Pre-validating dataset files...")
        self.validated_files = self.validate_all_files()
        
        print(f"Robust dataset: {len(self.cat_ids)} cats, {len(self.validated_files)} validated files")
        
    def validate_all_files(self):
        """Pre-validate all files to ensure they work with our model."""
        validated = {}
        
        for cat_id in self.cat_ids:
            validated[cat_id] = []
            files = self.cat_groups[cat_id]
            
            for file_idx in files:
                filepath = self.df.iloc[file_idx]['file_path']
                try:
                    # Test if file can generate valid spectrograms
                    freq, time = generate_spectrograms(filepath)
                    
                    # Ensure consistent shapes - accept any reasonable frequency/time dimensions
                    if freq.shape[0] == 128 and time.shape[0] == 64:
                        validated[cat_id].append(file_idx)
                except:
                    continue
            
            print(f"Cat {cat_id}: {len(validated[cat_id])}/{len(files)} files validated")
        
        # Only keep cats with enough validated files
        final_validated = {cat_id: files for cat_id, files in validated.items() if len(files) >= 3}
        self.cat_ids = list(final_validated.keys())
        
        return final_validated
        
    def __len__(self):
        return self.samples_per_epoch
    
    def __getitem__(self, idx):
        """Generate triplet with guaranteed consistent tensor sizes."""
        max_attempts = 10
        
        for attempt in range(max_attempts):
            try:
                # Sample anchor cat
                anchor_cat = random.choice(self.cat_ids)
                anchor_files = self.validated_files[anchor_cat]
                
                if len(anchor_files) < 2:
                    continue
                
                # Sample anchor and positive
                anchor_idx, positive_idx = random.sample(anchor_files, 2)
                
                # Sample negative from different cat
                negative_cat = random.choice([c for c in self.cat_ids if c != anchor_cat])
                negative_idx = random.choice(self.validated_files[negative_cat])
                
                # Load spectrograms with guaranteed sizes
                triplet_data = []
                for file_idx in [anchor_idx, positive_idx, negative_idx]:
                    filepath = self.df.iloc[file_idx]['file_path']
                    
                    freq, time = generate_spectrograms(filepath)
                    
                    # Force exact sizes (crop or pad as needed)
                    freq = self.ensure_shape(freq, (128, 130))
                    time = self.ensure_shape(time, (64, 259))
                    
                    triplet_data.extend([
                        torch.from_numpy(freq).unsqueeze(0).float(),
                        torch.from_numpy(time).unsqueeze(0).float()
                    ])
                
                return tuple(triplet_data)
                
            except Exception as e:
                continue
                
        # Return dummy data as absolute fallback
        dummy_freq = torch.zeros(1, 128, 130)
        dummy_time = torch.zeros(1, 64, 259)
        return tuple([dummy_freq, dummy_time] * 3)
    
    def ensure_shape(self, arr, target_shape):
        """Ensure array has exact target shape through cropping/padding."""
        current_shape = arr.shape
        result = arr.copy()
        
        for dim, (current, target) in enumerate(zip(current_shape, target_shape)):
            if current > target:
                # Crop
                if dim == 0:
                    result = result[:target, :]
                else:
                    result = result[:, :target]
            elif current < target:
                # Pad
                pad_width = [(0, 0)] * len(target_shape)
                pad_width[dim] = (0, target - current)
                result = np.pad(result, pad_width, mode='constant', constant_values=0)
        
        return result

class FocalTripletLoss(nn.Module):
    """Enhanced triplet loss with adaptive margin."""
    
    def __init__(self, margin=0.5, alpha=1.5):
        super(FocalTripletLoss, self).__init__()
        self.margin = margin
        self.alpha = alpha
        
    def forward(self, anchor, positive, negative):
        # L2 normalize embeddings
        anchor = F.normalize(anchor, p=2, dim=1)
        positive = F.normalize(positive, p=2, dim=1)
        negative = F.normalize(negative, p=2, dim=1)
        
        # Calculate distances
        pos_dist = torch.norm(anchor - positive, dim=1)
        neg_dist = torch.norm(anchor - negative, dim=1)
        
        # Basic triplet loss
        basic_loss = torch.relu(pos_dist - neg_dist + self.margin)
        
        # Focal weighting for hard examples
        focal_weight = torch.pow(basic_loss / self.margin + 1e-8, self.alpha)
        
        return (focal_weight * basic_loss).mean()

def robust_50_epoch_training():
    """Robust training for 50 epochs with comprehensive error handling."""
    
    print("🔥 ROBUST 50-EPOCH CHAMPION CAT TRAINING")
    print("="*80)
    
    # Configuration
    CHAMPION_MODEL_PATH = os.path.join('..', 'models', 'embedding_net_final.pth')
    SAVE_PATH = os.path.join('..', 'models', 'embedding_net_champion_cats_50epochs.pth')
    DATASET_PATH = os.path.join('..', 'data', 'MyCatDetection', 'dataset')
    
    BATCH_SIZE = 8  # Smaller for stability
    INITIAL_LR = 5e-5  # Conservative learning rate
    NUM_EPOCHS = 50
    SAMPLES_PER_EPOCH = 600
    MIN_FILES_PER_CAT = 5
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load and prepare dataset
    print(f"\nLoading dataset from {DATASET_PATH}...")
    filepaths = glob.glob(os.path.join(DATASET_PATH, '*.wav'))
    
    # Extract cat ID from filename pattern: B_ANI01_MC_FN_SIM01_101.wav -> ANI01
    individual_ids = []
    for filepath in filepaths:
        filename = os.path.basename(filepath)
        parts = filename.split('_')
        if len(parts) >= 2:
            individual_ids.append(parts[1])  # Second part is cat ID
        else:
            individual_ids.append('UNKNOWN')
    
    df = pd.DataFrame({'file_path': filepaths, 'cat_id': individual_ids})
    
    print(f"Found {len(df)} files from {len(df['cat_id'].unique())} cats")
    
    # Create robust dataset
    dataset = RobustCatTripletDataset(df, 
                                     samples_per_epoch=SAMPLES_PER_EPOCH,
                                     min_files_per_cat=MIN_FILES_PER_CAT)
    
    if len(dataset.cat_ids) < 5:
        print("❌ Not enough valid cats for training!")
        return
    
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, 
                          num_workers=0, pin_memory=True, drop_last=True)
    
    # Load model
    print(f"\nLoading champion model...")
    model = DualInputNet(embedding_dim=64)
    model.load_state_dict(torch.load(CHAMPION_MODEL_PATH, map_location=device, weights_only=True))
    model.to(device)
    
    # Training setup with progressive unfreezing
    print("Setting up progressive training strategy...")
    
    # Phase 1: Only FC layers (epochs 0-19)
    for name, param in model.named_parameters():
        param.requires_grad = 'fc' in name
    
    criterion = FocalTripletLoss(margin=0.3, alpha=1.5)
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], 
                           lr=INITIAL_LR, weight_decay=1e-4)
    
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-7
    )
    
    # Training loop
    print(f"\nStarting robust 50-epoch training...")
    model.train()
    
    best_loss = float('inf')
    losses_history = []
    epoch_times = []
    
    for epoch in range(NUM_EPOCHS):
        epoch_start = torch.cuda.Event(enable_timing=True)
        epoch_end = torch.cuda.Event(enable_timing=True)
        epoch_start.record()
        
        # Progressive unfreezing
        if epoch == 20:
            print(f"\n🔓 Phase 2 (Epoch {epoch+1}): Unfreezing conv2 layers")
            for name, param in model.named_parameters():
                if 'conv2' in name or 'fc' in name:
                    param.requires_grad = True
            optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], 
                                   lr=optimizer.param_groups[0]['lr'], weight_decay=1e-4)
        
        if epoch == 35:
            print(f"\n🔓 Phase 3 (Epoch {epoch+1}): Unfreezing all layers")
            for param in model.parameters():
                param.requires_grad = True
            optimizer = optim.AdamW(model.parameters(), 
                                   lr=optimizer.param_groups[0]['lr'] * 0.5, weight_decay=1e-4)
        
        epoch_losses = []
        successful_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1:2d}/{NUM_EPOCHS}")
        for batch_idx, batch_data in enumerate(pbar):
            try:
                if len(batch_data) != 6:
                    continue
                    
                anchor_freq, anchor_time, pos_freq, pos_time, neg_freq, neg_time = batch_data
                
                # Validate tensor shapes
                if not all(t.shape[2:] == torch.Size([128, 130]) for t in [anchor_freq, pos_freq, neg_freq]):
                    continue
                if not all(t.shape[2:] == torch.Size([64, 259]) for t in [anchor_time, pos_time, neg_time]):
                    continue
                
                # Move to device
                anchor_freq = anchor_freq.to(device, non_blocking=True)
                anchor_time = anchor_time.to(device, non_blocking=True)
                pos_freq = pos_freq.to(device, non_blocking=True)
                pos_time = pos_time.to(device, non_blocking=True)
                neg_freq = neg_freq.to(device, non_blocking=True)
                neg_time = neg_time.to(device, non_blocking=True)
                
                optimizer.zero_grad()
                
                # Forward pass
                anchor_emb, _ = model(anchor_freq, anchor_time)
                positive_emb, _ = model(pos_freq, pos_time)
                negative_emb, _ = model(neg_freq, neg_time)
                
                # Compute loss
                loss = criterion(anchor_emb, positive_emb, negative_emb)
                
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                
                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                epoch_losses.append(loss.item())
                successful_batches += 1
                
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'lr': f'{optimizer.param_groups[0]["lr"]:.2e}',
                    'batches': f'{successful_batches}'
                })
                
            except Exception as e:
                continue
        
        if not epoch_losses:
            print(f"❌ Epoch {epoch+1}: No successful batches")
            continue
            
        avg_loss = np.mean(epoch_losses)
        losses_history.append(avg_loss)
        
        epoch_end.record()
        torch.cuda.synchronize()
        epoch_time = epoch_start.elapsed_time(epoch_end) / 1000.0  # Convert to seconds
        epoch_times.append(epoch_time)
        
        # Update learning rate
        scheduler.step()
        
        print(f"Epoch {epoch+1:2d}: Loss={avg_loss:.4f}, Batches={successful_batches}, Time={epoch_time:.1f}s")
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"✅ New best model saved (loss: {avg_loss:.4f})")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = SAVE_PATH.replace('.pth', f'_epoch_{epoch+1}.pth')
            torch.save(model.state_dict(), checkpoint_path)
            print(f"📁 Checkpoint saved: epoch {epoch+1}")
    
    # Final save and summary
    torch.save(model.state_dict(), SAVE_PATH)
    
    print(f"\n🎉 ROBUST 50-EPOCH TRAINING COMPLETE!")
    print(f"Final model: {SAVE_PATH}")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Total improvement: {losses_history[0] - best_loss:.4f}")
    print(f"Average epoch time: {np.mean(epoch_times):.1f}s")
    print(f"Total training time: {sum(epoch_times)/60:.1f} minutes")
    
    return model, losses_history

if __name__ == "__main__":
    try:
        model, losses = robust_50_epoch_training()
        print("\n🔥 50-epoch champion cat model ready for deployment!")
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()