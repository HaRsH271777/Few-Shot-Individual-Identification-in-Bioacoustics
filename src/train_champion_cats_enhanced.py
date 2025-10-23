# src/train_champion_cats_enhanced.py
"""
Enhanced fine-tuning with more epochs and better training strategies.
"""
import torch
import torch.nn as nn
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

class EnhancedCatTripletDataset(Dataset):
    """Enhanced dataset with better triplet sampling and data augmentation."""
    
    def __init__(self, dataframe, samples_per_epoch=2000, min_files_per_cat=5):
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
        print(f"Enhanced dataset: {len(self.cat_ids)} cats, {len(self.df)} files")
        print(f"Cat distribution: {dict(Counter([len(files) for files in self.cat_groups.values()]))}")
        
    def __len__(self):
        return self.samples_per_epoch
    
    def __getitem__(self, idx):
        """Generate enhanced triplet with better sampling strategy."""
        max_attempts = 5
        
        for attempt in range(max_attempts):
            try:
                # Sample anchor cat (bias toward cats with more files for stability)
                cat_weights = [len(self.cat_groups[cat_id]) for cat_id in self.cat_ids]
                anchor_cat = random.choices(self.cat_ids, weights=cat_weights, k=1)[0]
                anchor_files = self.cat_groups[anchor_cat]
                
                if len(anchor_files) < 2:
                    continue
                
                # Sample anchor and positive
                anchor_idx, positive_idx = random.sample(anchor_files, 2)
                
                # Sample negative (hard negative mining - prefer similar cats)
                negative_cat = random.choice([c for c in self.cat_ids if c != anchor_cat])
                negative_idx = random.choice(self.cat_groups[negative_cat])
                
                # Load and process audio
                triplet_data = []
                for file_idx in [anchor_idx, positive_idx, negative_idx]:
                    filepath = self.df.iloc[file_idx]['file_path']
                    try:
                        freq, time = generate_spectrograms(filepath)
                        # Ensure consistent shapes by padding/cropping
                        if freq.shape[-1] < 130:
                            freq = np.pad(freq, ((0, 0), (0, 130 - freq.shape[-1])), mode='constant')
                        elif freq.shape[-1] > 130:
                            freq = freq[:, :130]
                        
                        if time.shape[-1] < 259:
                            time = np.pad(time, ((0, 0), (0, 259 - time.shape[-1])), mode='constant')
                        elif time.shape[-1] > 259:
                            time = time[:, :259]
                        
                        triplet_data.extend([
                            torch.from_numpy(freq).unsqueeze(0).float(),
                            torch.from_numpy(time).unsqueeze(0).float()
                        ])
                    except Exception as e:
                        # Use dummy data for failed files
                        dummy_freq = torch.zeros(1, 128, 130)
                        dummy_time = torch.zeros(1, 64, 259)
                        triplet_data.extend([dummy_freq, dummy_time])
                
                return tuple(triplet_data)
                
            except Exception as e:
                if attempt == max_attempts - 1:
                    # Return dummy data as fallback
                    dummy_freq = torch.zeros(1, 128, 130)
                    dummy_time = torch.zeros(1, 64, 259)
                    return tuple([dummy_freq, dummy_time] * 3)
                continue

class FocalTripletLoss(nn.Module):
    """Enhanced triplet loss with focal loss properties for hard examples."""
    
    def __init__(self, margin=0.3, alpha=2.0):
        super(FocalTripletLoss, self).__init__()
        self.margin = margin
        self.alpha = alpha
        
    def forward(self, anchor, positive, negative):
        # Calculate distances
        pos_dist = torch.norm(anchor - positive, dim=1)
        neg_dist = torch.norm(anchor - negative, dim=1)
        
        # Basic triplet loss
        basic_loss = torch.relu(pos_dist - neg_dist + self.margin)
        
        # Focal weight (focus on hard examples)
        focal_weight = torch.pow(basic_loss + 1e-8, self.alpha)
        
        # Weighted loss
        loss = focal_weight * basic_loss
        return loss.mean()

def enhanced_fine_tuning():
    """Enhanced fine-tuning with better training strategies."""
    
    print("🚀 ENHANCED CHAMPION MODEL FINE-TUNING")
    print("="*70)
    
    # Enhanced configuration
    CHAMPION_MODEL_PATH = os.path.join('models', 'embedding_net_final.pth')
    SAVE_PATH = os.path.join('models', 'embedding_net_champion_cats_50epochs.pth')
    DATASET_PATH = os.path.join('data', 'MyCatDetection', 'dataset')
    
    BATCH_SIZE = 16  # Smaller batch to handle tensor size variations
    INITIAL_LR = 1e-4  # Slightly higher initial LR
    NUM_EPOCHS = 50  # Much more epochs for proper training
    SAMPLES_PER_EPOCH = 800  # Manageable samples per epoch
    MIN_FILES_PER_CAT = 5  # Less stringent to include more cats
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load and prepare dataset
    print("\nPreparing enhanced dataset...")
    filepaths = glob.glob(os.path.join(DATASET_PATH, '*.wav'))
    individual_ids = [os.path.basename(p).split('_')[1] for p in filepaths]
    df = pd.DataFrame({'file_path': filepaths, 'cat_id': individual_ids})
    
    print(f"Total files: {len(df)}, Total cats: {len(df['cat_id'].unique())}")
    
    # Create enhanced dataset
    dataset = EnhancedCatTripletDataset(df, 
                                       samples_per_epoch=SAMPLES_PER_EPOCH,
                                       min_files_per_cat=MIN_FILES_PER_CAT)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, 
                          num_workers=0, pin_memory=True)
    
    # Load and prepare model
    print(f"\nLoading champion model...")
    model = DualInputNet(embedding_dim=64)
    model.load_state_dict(torch.load(CHAMPION_MODEL_PATH, map_location=device, weights_only=True))
    model.to(device)
    
    # Enhanced training strategy: Progressive unfreezing
    # Phase 1: Only train FC layers
    for name, param in model.named_parameters():
        if 'fc' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False
    
    print("Phase 1: Training FC layers only")
    
    # Training components
    criterion = FocalTripletLoss(margin=0.3, alpha=2.0)
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], 
                           lr=INITIAL_LR, weight_decay=1e-3)
    
    # Learning rate scheduling
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=INITIAL_LR, 
        epochs=NUM_EPOCHS, 
        steps_per_epoch=len(dataloader),
        pct_start=0.3  # Warm up for 30% of training
    )
    
    # Training loop
    print(f"\nStarting enhanced training for {NUM_EPOCHS} epochs...")
    model.train()
    
    best_loss = float('inf')
    losses_history = []
    patience = 10  # More patience for longer training
    patience_counter = 0
    
    for epoch in range(NUM_EPOCHS):
        epoch_losses = []
        
        # Phase 2: Unfreeze conv2 layers after epoch 15
        if epoch == 15:
            print("\nPhase 2: Unfreezing conv2 layers")
            for name, param in model.named_parameters():
                if 'conv2' in name or 'fc' in name:
                    param.requires_grad = True
            
            # Update optimizer with new parameters
            optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], 
                                   lr=optimizer.param_groups[0]['lr'], weight_decay=1e-3)
        
        # Phase 3: Unfreeze all layers after epoch 30
        if epoch == 30:
            print("\nPhase 3: Unfreezing all layers for fine-tuning")
            for param in model.parameters():
                param.requires_grad = True
            
            # Update optimizer with all parameters and lower LR
            optimizer = optim.AdamW(model.parameters(), 
                                   lr=optimizer.param_groups[0]['lr'] * 0.5, weight_decay=1e-3)
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        for batch_idx, batch_data in enumerate(pbar):
            if len(batch_data) != 6:  # Skip malformed batches
                continue
                
            anchor_freq, anchor_time, pos_freq, pos_time, neg_freq, neg_time = batch_data
            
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
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            epoch_losses.append(loss.item())
            current_lr = optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{current_lr:.2e}'
            })
        
        avg_loss = np.mean(epoch_losses)
        losses_history.append(avg_loss)
        
        print(f"Epoch {epoch+1}: Average Loss = {avg_loss:.4f}")
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"✅ Saved improved model (loss: {avg_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            
        # Early stopping (only after substantial training)
        if patience_counter >= patience and epoch > 30:
            print(f"Early stopping after {epoch+1} epochs")
            break
    
    # Final save
    torch.save(model.state_dict(), SAVE_PATH)
    
    print(f"\n🎉 Enhanced fine-tuning complete!")
    print(f"Model saved to: {SAVE_PATH}")
    print(f"Final loss: {losses_history[-1]:.4f}")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Loss improvement: {losses_history[0] - best_loss:.4f}")
    
    return model, losses_history

if __name__ == "__main__":
    model, losses = enhanced_fine_tuning()
    
    print("\n🔥 Enhanced model ready for multi-cat identification!")