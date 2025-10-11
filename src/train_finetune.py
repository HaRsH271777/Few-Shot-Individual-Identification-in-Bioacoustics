# src/train_finetune.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import os
import librosa
from model import FinetuneNet # Import our new model
from tqdm import tqdm

# --- 1. CONFIGURATION ---
BATCH_SIZE = 32
LEARNING_RATE = 0.0003
NUM_EPOCHS = 15
EMBEDDING_DIM = 64
MARGIN = 0.2
BACKBONE_PATH = os.path.join('models', 'efficientnet_ssl_pretrained.pth')

# --- 2. DATASET FOR SINGLE-VIEW SPECTROGRAMS ---
# We are going back to a simple, single-view dataset for this model
class SimpleTripletDataset(Dataset):
    def __init__(self, dataframe):
        self.df = dataframe
        self.labels = self.df['label'].values
        self.spectrograms = self.df['spectrogram_padded'].values
        self.label_to_indices = {label: np.where(self.labels == label)[0]
                                 for label in np.unique(self.labels)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        anchor_spec = self.spectrograms[index]
        anchor_label = self.labels[index]

        positive_indices = self.label_to_indices[anchor_label]
        positive_index = np.random.choice(positive_indices)
        positive_spec = self.spectrograms[positive_index]

        negative_label = np.random.choice(list(set(self.label_to_indices.keys()) - {anchor_label}))
        negative_indices = self.label_to_indices[negative_label]
        negative_index = np.random.choice(negative_indices)
        negative_spec = self.spectrograms[negative_index]

        return (torch.from_numpy(anchor_spec).unsqueeze(0).float(),
                torch.from_numpy(positive_spec).unsqueeze(0).float(),
                torch.from_numpy(negative_spec).unsqueeze(0).float())

# --- 3. LOAD DATA & INITIALIZE MODEL ---
print("Loading datasets...")
train_df = pd.read_pickle(os.path.join('data', 'train_dataset.pkl'))
val_df = pd.read_pickle(os.path.join('data', 'val_dataset.pkl'))

train_dataset = SimpleTripletDataset(train_df)
val_dataset = SimpleTripletDataset(val_df)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = FinetuneNet(backbone_path=BACKBONE_PATH, embedding_dim=EMBEDDING_DIM).to(device)
loss_fn = nn.TripletMarginLoss(margin=MARGIN)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 4. TRAINING LOOP ---
best_val_loss = float('inf')
model_path = os.path.join('models', 'embedding_net_finetuned.pth')
print(f"Starting fine-tuning for {NUM_EPOCHS} epochs...")

for epoch in range(NUM_EPOCHS):
    model.train()
    total_train_loss = 0.0
    for anchor, positive, negative in tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}"):
        anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
        optimizer.zero_grad()
        anchor_embedding, positive_embedding, negative_embedding = model(anchor), model(positive), model(negative)
        loss = loss_fn(anchor_embedding, positive_embedding, negative_embedding)
        loss.backward()
        optimizer.step()
        total_train_loss += loss.item()
    
    avg_train_loss = total_train_loss / len(train_loader)

    model.eval()
    total_val_loss = 0.0
    with torch.no_grad():
        for anchor, positive, negative in val_loader:
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
            anchor_embedding, positive_embedding, negative_embedding = model(anchor), model(positive), model(negative)
            loss = loss_fn(anchor_embedding, positive_embedding, negative_embedding)
            total_val_loss += loss.item()
    avg_val_loss = total_val_loss / len(val_loader)

    print(f"Epoch {epoch+1}/{NUM_EPOCHS} -> Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), model_path)
        print(f"   -> Validation loss improved. Saving model to {model_path}")

print(f"\nFine-tuning complete. Best model saved to {model_path} with final validation loss: {best_val_loss:.4f}")