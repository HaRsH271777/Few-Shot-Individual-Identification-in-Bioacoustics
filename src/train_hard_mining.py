# src/train_hard_mining.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import os
from model import EmbeddingNet
from dataset import TripletSpectrogramDataset # We still use this for validation
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

# --- 1. CONFIGURATION ---
BATCH_SIZE = 32
LEARNING_RATE = 0.0001
RANDOM_EPOCHS = 10
HARD_EPOCHS = 5
EMBEDDING_DIM = 64
MARGIN = 0.2

# --- 2. NEW DATASET CLASS FOR HARD TRIPLETS ---
class HardTripletDataset(Dataset):
    def __init__(self, df, hard_triplet_indices):
        self.df = df
        self.hard_triplets = hard_triplet_indices
        self.spectrograms = self.df['spectrogram_padded'].values

    def __len__(self):
        return len(self.hard_triplets)

    def __getitem__(self, index):
        anchor_idx, positive_idx, negative_idx = self.hard_triplets[index]
        
        anchor_spec = self.spectrograms[anchor_idx]
        positive_spec = self.spectrograms[positive_idx]
        negative_spec = self.spectrograms[negative_idx]
        
        anchor_tensor = torch.from_numpy(anchor_spec).unsqueeze(0).float()
        positive_tensor = torch.from_numpy(positive_spec).unsqueeze(0).float()
        negative_tensor = torch.from_numpy(negative_spec).unsqueeze(0).float()
        
        return anchor_tensor, positive_tensor, negative_tensor

# --- 3. HELPER FUNCTION FOR MINING ---
def mine_hard_negatives(model, df, device):
    print("\n--- Mining for hard negatives ---")
    model.eval()
    all_spectrograms = np.stack(df['spectrogram_padded'].values)
    all_labels = df['label'].values
    
    # Generate embeddings for the entire training set (which is already a DataFrame)
    df_embeddings = []
    with torch.no_grad():
        for spec in tqdm(all_spectrograms, desc="Generating embeddings"):
            spec_tensor = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0).float().to(device)
            df_embeddings.append(model(spec_tensor).cpu().numpy().flatten())
    df_embeddings = np.array(df_embeddings)

    nn = NearestNeighbors(n_neighbors=len(df), metric='cosine')
    nn.fit(df_embeddings)
    
    hard_triplet_indices = []
    # Get the original DataFrame indices
    original_indices = df.index.tolist()
    
    for original_idx in tqdm(original_indices, desc="Finding hard triplets"):
        # Find the positional index for numpy arrays
        positional_idx = df.index.get_loc(original_idx)
        embedding = df_embeddings[positional_idx]
        label = all_labels[positional_idx]
        
        distances, indices = nn.kneighbors(embedding.reshape(1, -1))
        
        positive_idx_pos = -1
        # Find the first positive that isn't the anchor itself
        for i in indices[0]:
            if i != positional_idx and all_labels[i] == label:
                positive_idx_pos = i
                break
        
        negative_idx_pos = -1
        # Find the first negative
        for i in indices[0]:
            if all_labels[i] != label:
                negative_idx_pos = i
                break
        
        if positive_idx_pos != -1 and negative_idx_pos != -1:
            hard_triplet_indices.append((positional_idx, positive_idx_pos, negative_idx_pos))

    print(f"Mined {len(hard_triplet_indices)} hard triplets.")
    return hard_triplet_indices

# --- 4. LOAD DATA ---
print("Loading datasets...")
train_df = pd.read_pickle(os.path.join('data', 'train_dataset.pkl'))
val_df = pd.read_pickle(os.path.join('data', 'val_dataset.pkl'))

# Dataloader for random training and validation
random_train_dataset = TripletSpectrogramDataset(train_df, is_train=True)
val_dataset = TripletSpectrogramDataset(val_df, is_train=False)
random_train_loader = DataLoader(random_train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 5. INITIALIZE MODEL, LOSS, AND OPTIMIZER ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
model = EmbeddingNet(embedding_dim=EMBEDDING_DIM).to(device)
loss_fn = nn.TripletMarginLoss(margin=MARGIN)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 6. TRAINING LOOP ---
best_val_loss = float('inf')
model_path = os.path.join('models', 'embedding_net_hard_mined.pth')
os.makedirs('models', exist_ok=True)

# Phase 1: Random Triplet Training
print(f"\n--- Starting Phase 1: Training on random triplets for {RANDOM_EPOCHS} epochs ---")
# (The rest of the training loop is the same as the working version, so it's omitted for brevity)
# ... The full loop from the previous script goes here ...
for epoch in range(RANDOM_EPOCHS + HARD_EPOCHS):
    # Determine which phase we're in
    if epoch < RANDOM_EPOCHS:
        print(f"\n--- Phase 1: Random Triplet Training ---")
        loader = random_train_loader
        phase_epoch = epoch
        total_epochs = RANDOM_EPOCHS
    else:
        if epoch == RANDOM_EPOCHS: # Mine only once
            hard_triplet_indices = mine_hard_negatives(model, train_df, device)
            hard_dataset = HardTripletDataset(train_df, hard_triplet_indices)
            hard_loader = DataLoader(hard_dataset, batch_size=BATCH_SIZE, shuffle=True)
        
        print(f"\n--- Phase 2: Hard-Mined Triplet Training ---")
        loader = hard_loader
        phase_epoch = epoch - RANDOM_EPOCHS
        total_epochs = HARD_EPOCHS

    # Standard training epoch
    model.train()
    total_train_loss = 0.0
    for anchor, positive, negative in tqdm(loader, desc=f"Epoch {epoch+1}/{RANDOM_EPOCHS+HARD_EPOCHS}"):
        anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
        optimizer.zero_grad()
        anchor_embedding, positive_embedding, negative_embedding = model(anchor), model(positive), model(negative)
        loss = loss_fn(anchor_embedding, positive_embedding, negative_embedding)
        loss.backward()
        optimizer.step()
        total_train_loss += loss.item()
    
    avg_train_loss = total_train_loss / len(loader)

    # Validation
    model.eval()
    total_val_loss = 0.0
    with torch.no_grad():
        for anchor, positive, negative in val_loader:
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
            anchor_embedding, positive_embedding, negative_embedding = model(anchor), model(positive), model(negative)
            loss = loss_fn(anchor_embedding, positive_embedding, negative_embedding)
            total_val_loss += loss.item()
    avg_val_loss = total_val_loss / len(val_loader)

    print(f"Epoch {epoch+1}/{RANDOM_EPOCHS+HARD_EPOCHS} -> Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), model_path)
        print(f"   -> Validation loss improved. Saving model to {model_path}")

print(f"\nTraining complete. Best model saved to {model_path} with final validation loss: {best_val_loss:.4f}")