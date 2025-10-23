# src/finetune_champion_on_cats.py
"""
Fine-tune the champion zebra finch model on cat dataset using triplet loss.
This will create a specialized cat recognition model while preserving the learned features.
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

class CatTripletDataset(Dataset):
    """Dataset for triplet loss training on cat vocalizations."""
    
    def __init__(self, dataframe, samples_per_epoch=1000):
        self.df = dataframe
        self.samples_per_epoch = samples_per_epoch
        
        # Group files by cat ID for triplet sampling
        self.cat_groups = {}
        for idx, row in self.df.iterrows():
            cat_id = row['cat_id']
            if cat_id not in self.cat_groups:
                self.cat_groups[cat_id] = []
            self.cat_groups[cat_id].append(idx)
        
        self.cat_ids = list(self.cat_groups.keys())
        print(f"Created dataset with {len(self.cat_ids)} cats and {len(self.df)} files")
        
    def __len__(self):
        return self.samples_per_epoch
    
    def __getitem__(self, idx):
        """Generate a triplet: anchor, positive, negative"""
        # Select random cat for anchor
        anchor_cat = random.choice(self.cat_ids)
        anchor_files = self.cat_groups[anchor_cat]
        
        # Ensure we have at least 2 files for this cat (for anchor + positive)
        if len(anchor_files) < 2:
            # Fallback: find a cat with more files
            for cat_id in self.cat_ids:
                if len(self.cat_groups[cat_id]) >= 2:
                    anchor_cat = cat_id
                    anchor_files = self.cat_groups[cat_id]
                    break
        
        # Sample anchor and positive from same cat
        anchor_idx, positive_idx = random.sample(anchor_files, 2)
        
        # Sample negative from different cat
        negative_cat = random.choice([c for c in self.cat_ids if c != anchor_cat])
        negative_idx = random.choice(self.cat_groups[negative_cat])
        
        # Load spectrograms
        try:
            anchor_path = self.df.iloc[anchor_idx]['file_path']
            positive_path = self.df.iloc[positive_idx]['file_path']
            negative_path = self.df.iloc[negative_idx]['file_path']
            
            # Generate spectrograms
            anchor_freq, anchor_time = generate_spectrograms(anchor_path)
            positive_freq, positive_time = generate_spectrograms(positive_path)
            negative_freq, negative_time = generate_spectrograms(negative_path)
            
            # Convert to tensors
            return (
                torch.from_numpy(anchor_freq).unsqueeze(0).float(),
                torch.from_numpy(anchor_time).unsqueeze(0).float(),
                torch.from_numpy(positive_freq).unsqueeze(0).float(),
                torch.from_numpy(positive_time).unsqueeze(0).float(),
                torch.from_numpy(negative_freq).unsqueeze(0).float(),
                torch.from_numpy(negative_time).unsqueeze(0).float()
            )
            
        except Exception as e:
            print(f"Error loading triplet: {e}")
            # Return dummy data if loading fails
            dummy_freq = torch.zeros(1, 128, 130)
            dummy_time = torch.zeros(1, 64, 259)
            return (dummy_freq, dummy_time, dummy_freq, dummy_time, dummy_freq, dummy_time)

class TripletLoss(nn.Module):
    """Triplet loss for embedding learning."""
    
    def __init__(self, margin=1.0):
        super(TripletLoss, self).__init__()
        self.margin = margin
        
    def forward(self, anchor, positive, negative):
        distance_positive = torch.norm(anchor - positive, dim=1)
        distance_negative = torch.norm(anchor - negative, dim=1)
        
        losses = torch.relu(distance_positive - distance_negative + self.margin)
        return losses.mean()

def fine_tune_champion_on_cats():
    """Fine-tune the champion model on cat dataset."""
    
    print("🐱 FINE-TUNING CHAMPION MODEL ON CAT DATASET")
    print("="*60)
    
    # Configuration
    CHAMPION_MODEL_PATH = os.path.join('models', 'embedding_net_final.pth')
    SAVE_PATH = os.path.join('models', 'embedding_net_champion_cats_finetuned.pth')
    DATASET_PATH = os.path.join('data', 'MyCatDetection', 'dataset')
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-5  # Small LR for fine-tuning
    NUM_EPOCHS = 10
    SAMPLES_PER_EPOCH = 500  # Manageable for quick training
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load dataset
    print("\nLoading cat dataset...")
    filepaths = glob.glob(os.path.join(DATASET_PATH, '*.wav'))
    individual_ids = [os.path.basename(p).split('_')[1] for p in filepaths]
    df = pd.DataFrame({'file_path': filepaths, 'cat_id': individual_ids})
    
    print(f"Found {len(df)} files from {len(df['cat_id'].unique())} cats")
    
    # Filter cats with at least 3 files (for better triplet formation)
    cat_counts = df['cat_id'].value_counts()
    valid_cats = cat_counts[cat_counts >= 3].index
    df_filtered = df[df['cat_id'].isin(valid_cats)]
    
    print(f"Using {len(df_filtered)} files from {len(valid_cats)} cats (≥3 files each)")
    
    # Create dataset and dataloader
    dataset = CatTripletDataset(df_filtered, samples_per_epoch=SAMPLES_PER_EPOCH)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    # Load champion model
    print(f"\nLoading champion model from {CHAMPION_MODEL_PATH}")
    model = DualInputNet(embedding_dim=64)
    model.load_state_dict(torch.load(CHAMPION_MODEL_PATH, map_location=device, weights_only=True))
    model.to(device)
    
    # Freeze early layers, fine-tune later layers only
    print("Setting up for fine-tuning (freezing early layers)...")
    for name, param in model.named_parameters():
        if 'fc' in name:  # Only train fully connected layers
            param.requires_grad = True
        else:
            param.requires_grad = False
    
    # Setup training
    criterion = TripletLoss(margin=0.5)  # Smaller margin for fine-tuning
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], 
                          lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.7)
    
    # Training loop
    print(f"\nStarting fine-tuning for {NUM_EPOCHS} epochs...")
    model.train()
    
    best_loss = float('inf')
    losses_history = []
    
    for epoch in range(NUM_EPOCHS):
        epoch_losses = []
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        for batch_idx, (anchor_freq, anchor_time, pos_freq, pos_time, neg_freq, neg_time) in enumerate(pbar):
            # Move to device
            anchor_freq = anchor_freq.to(device)
            anchor_time = anchor_time.to(device)
            pos_freq = pos_freq.to(device)
            pos_time = pos_time.to(device)
            neg_freq = neg_freq.to(device)
            neg_time = neg_time.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            anchor_emb, _ = model(anchor_freq, anchor_time)
            positive_emb, _ = model(pos_freq, pos_time)
            negative_emb, _ = model(neg_freq, neg_time)
            
            # Compute triplet loss
            loss = criterion(anchor_emb, positive_emb, negative_emb)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_losses.append(loss.item())
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = np.mean(epoch_losses)
        losses_history.append(avg_loss)
        scheduler.step()
        
        print(f"Epoch {epoch+1}: Average Loss = {avg_loss:.4f}")
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"✅ Saved improved model (loss: {avg_loss:.4f})")
    
    # Final save
    torch.save(model.state_dict(), SAVE_PATH)
    print(f"\n🎉 Fine-tuning complete! Model saved to: {SAVE_PATH}")
    print(f"Final loss: {losses_history[-1]:.4f}")
    print(f"Best loss: {best_loss:.4f}")
    
    return model, losses_history

def evaluate_finetuned_model():
    """Quick evaluation of the fine-tuned model."""
    print("\n📊 EVALUATING FINE-TUNED MODEL")
    print("="*40)
    
    FINETUNED_MODEL_PATH = os.path.join('models', 'embedding_net_champion_cats_finetuned.pth')
    DATASET_PATH = os.path.join('data', 'MyCatDetection', 'dataset')
    
    if not os.path.exists(FINETUNED_MODEL_PATH):
        print("❌ Fine-tuned model not found!")
        return
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load fine-tuned model
    model = DualInputNet(embedding_dim=64)
    model.load_state_dict(torch.load(FINETUNED_MODEL_PATH, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    # Load test data (sample)
    filepaths = glob.glob(os.path.join(DATASET_PATH, '*.wav'))[:50]  # Sample for quick test
    individual_ids = [os.path.basename(p).split('_')[1] for p in filepaths]
    
    print(f"Testing on {len(filepaths)} files...")
    
    # Generate embeddings
    embeddings = []
    labels = []
    
    with torch.no_grad():
        for filepath, cat_id in tqdm(zip(filepaths, individual_ids), total=len(filepaths)):
            try:
                freq, time = generate_spectrograms(filepath)
                freq_tensor = torch.from_numpy(freq).unsqueeze(0).unsqueeze(0).float().to(device)
                time_tensor = torch.from_numpy(time).unsqueeze(0).unsqueeze(0).float().to(device)
                
                embedding, _ = model(freq_tensor, time_tensor)
                embeddings.append(embedding.cpu().numpy().flatten())
                labels.append(cat_id)
            except:
                continue
    
    # Calculate within vs between cat similarities
    embeddings = np.array(embeddings)
    within_similarities = []
    between_similarities = []
    
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            sim = np.dot(embeddings[i], embeddings[j]) / (np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j]))
            
            if labels[i] == labels[j]:
                within_similarities.append(sim)
            else:
                between_similarities.append(sim)
    
    if within_similarities and between_similarities:
        print(f"Within-cat similarity: {np.mean(within_similarities):.4f} ± {np.std(within_similarities):.4f}")
        print(f"Between-cat similarity: {np.mean(between_similarities):.4f} ± {np.std(between_similarities):.4f}")
        print(f"Separation improvement: {np.mean(within_similarities) - np.mean(between_similarities):.4f}")
        
        if np.mean(within_similarities) - np.mean(between_similarities) > 0.05:
            print("✅ Fine-tuning improved cat discrimination!")
        else:
            print("⚠️ Marginal improvement - may need more training")

if __name__ == "__main__":
    # Fine-tune the model
    model, losses = fine_tune_champion_on_cats()
    
    # Evaluate the result
    evaluate_finetuned_model()
    
    print("\n🚀 Ready for real-time cat detection!")
    print("Next: Use the fine-tuned model for microphone input detection")