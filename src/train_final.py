# src/train_final.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import os
from model import DualInputNet
from dataset import TripletSpectrogramDataset
from tqdm import tqdm

# --- 1. CONFIGURATION ---
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 15 # Fine-tune for a few epochs
EMBEDDING_DIM = 64
MARGIN = 0.2
CHAMPION_MODEL_PATH = os.path.join('models', 'embedding_net_balanced.pth')

# --- 2. LOAD DATA & INITIALIZE MODEL ---
print("Loading datasets...")
train_df = pd.read_pickle(os.path.join('data', 'train_dataset.pkl'))
val_df = pd.read_pickle(os.path.join('data', 'val_dataset.pkl'))
train_loader = DataLoader(TripletSpectrogramDataset(train_df, is_train=True), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TripletSpectrogramDataset(val_df, is_train=False), batch_size=BATCH_SIZE, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print(f"Using device: {device}")
model = DualInputNet(embedding_dim=EMBEDDING_DIM).to(device)
model.load_state_dict(torch.load(CHAMPION_MODEL_PATH, map_location=device, weights_only=True), strict=False)    

# --- 3. DEFINE LOSSES AND OPTIMIZER ---
triplet_loss_fn = nn.TripletMarginLoss(margin=MARGIN)
chip_loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 4. FINE-TUNING LOOP ---
best_val_loss = float('inf')
model_path = os.path.join('models', 'embedding_net_final.pth')
print(f"Starting final fine-tuning for {NUM_EPOCHS} epochs...")

for epoch in range(NUM_EPOCHS):
    # Set the lambda for the multi-task loss
    lambda_chip = 0.25 if epoch < 10 else 0.1
    
    model.train()
    total_loss = 0.0
    for anchor_f, anchor_t, pos_f, pos_t, neg_f, neg_t, anchor_chip_label in tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}"):
        anchor_f, anchor_t, pos_f, pos_t, neg_f, neg_t, anchor_chip_label = \
            anchor_f.to(device), anchor_t.to(device), pos_f.to(device), pos_t.to(device), \
            neg_f.to(device), neg_t.to(device), anchor_chip_label.to(device)
        
        optimizer.zero_grad()
        
        # Get both outputs from the model
        anchor_emb, anchor_chip_logits = model(anchor_f, anchor_t)
        pos_emb, _ = model(pos_f, pos_t)
        neg_emb, _ = model(neg_f, neg_t)
        
        # Calculate the two losses
        loss_triplet = triplet_loss_fn(anchor_emb, pos_emb, neg_emb)
        loss_chip = chip_loss_fn(anchor_chip_logits, anchor_chip_label.squeeze())
        
        # Combine them
        loss_total = loss_triplet + lambda_chip * loss_chip
        
        loss_total.backward()
        optimizer.step()
        total_loss += loss_total.item()
    
    avg_train_loss = total_loss / len(train_loader)
    
    # Validation (we only care about the triplet loss for validation)
    model.eval()
    total_val_loss = 0.0
    with torch.no_grad():
        for anchor_f, anchor_t, pos_f, pos_t, neg_f, neg_t, _ in val_loader:
            anchor_f, anchor_t, pos_f, pos_t, neg_f, neg_t = \
                anchor_f.to(device), anchor_t.to(device), pos_f.to(device), pos_t.to(device), neg_f.to(device), neg_t.to(device)
            anchor_emb, _ = model(anchor_f, anchor_t); pos_emb, _ = model(pos_f, pos_t); neg_emb, _ = model(neg_f, neg_t)
            val_loss = triplet_loss_fn(anchor_emb, pos_emb, neg_emb)
            total_val_loss += val_loss.item()
            
    avg_val_loss = total_val_loss / len(val_loader)
    
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} -> Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), model_path)
        print(f"   -> Validation loss improved. Saving model to {model_path}")

print(f"\nFine-tuning complete. Best model saved to {model_path} with final validation loss: {best_val_loss:.4f}")