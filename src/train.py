# src/train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import os
from model import EmbeddingNet
from dataset import TripletSpectrogramDataset

# --- 1. CONFIGURATION ---
BATCH_SIZE = 32
LEARNING_RATE = 0.0001 # <-- THE ONLY CHANGE IS HERE
NUM_EPOCHS = 50
EMBEDDING_DIM = 64

# --- 2. LOAD DATA ---
print("Loading datasets...")
train_df = pd.read_pickle(os.path.join('data', 'train_dataset.pkl'))
val_df = pd.read_pickle(os.path.join('data', 'val_dataset.pkl'))

# Enable augmentation for the training set
train_dataset = TripletSpectrogramDataset(train_df, is_train=True)
# Keep validation set clean (no augmentation)
val_dataset = TripletSpectrogramDataset(val_df, is_train=False)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 3. INITIALIZE MODEL, LOSS, AND OPTIMIZER ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = EmbeddingNet(embedding_dim=EMBEDDING_DIM).to(device)
loss_fn = nn.TripletMarginLoss(margin=1.0)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 4. TRAINING LOOP ---
print(f"Starting training for {NUM_EPOCHS} epochs with LR={LEARNING_RATE}...")
best_val_loss = float('inf')
model_path = os.path.join('models', 'embedding_net_best_tuned.pth') # Save to a new file
os.makedirs('models', exist_ok=True)

for epoch in range(NUM_EPOCHS):
    model.train()
    total_train_loss = 0.0
    for anchor, positive, negative in train_loader:
        anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
        optimizer.zero_grad()
        anchor_embedding = model(anchor)
        positive_embedding = model(positive)
        negative_embedding = model(negative)
        loss = loss_fn(anchor_embedding, positive_embedding, negative_embedding)
        loss.backward()
        optimizer.step()
        total_train_loss += loss.item()
    
    avg_train_loss = total_train_loss / len(train_loader)

    # --- VALIDATION ---
    model.eval()
    total_val_loss = 0.0
    with torch.no_grad():
        for anchor, positive, negative in val_loader:
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
            anchor_embedding = model(anchor)
            positive_embedding = model(positive)
            negative_embedding = model(negative)
            loss = loss_fn(anchor_embedding, positive_embedding, negative_embedding)
            total_val_loss += loss.item()
            
    avg_val_loss = total_val_loss / len(val_loader)
    
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} -> Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
    
    # --- SAVE THE BEST MODEL ---
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), model_path)
        print(f"   -> Validation loss improved. Saving model to {model_path}")

print(f"\nTraining complete. Best model saved to {model_path} with validation loss: {best_val_loss:.4f}")