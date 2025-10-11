# src/train_positive_control.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import os
import librosa
from tqdm import tqdm

# --- 1. CONFIGURATION ---
BATCH_SIZE = 32
LEARNING_RATE_HEAD = 0.001 # LR for training the new head
LEARNING_RATE_FINETUNE = 1e-5 # Very low LR for fine-tuning the whole model
FROZEN_EPOCHS = 5
FINETUNE_EPOCHS = 10
EMBEDDING_DIM = 64
MARGIN = 0.2

# --- 2. DATASET FOR SINGLE-VIEW SPECTROGRAMS ---
# We are using a simple, single-view dataset for this standard ResNet model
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
        positive_index = np.random.choice(self.label_to_indices[anchor_label])
        positive_spec = self.spectrograms[positive_index]
        negative_label = np.random.choice(list(set(self.label_to_indices.keys()) - {anchor_label}))
        negative_index = np.random.choice(self.label_to_indices[negative_label])
        negative_spec = self.spectrograms[negative_index]

        # ResNet expects 3 channels, so we repeat our single channel 3 times
        return (torch.from_numpy(np.repeat(anchor_spec[np.newaxis, :, :], 3, axis=0)).float(),
                torch.from_numpy(np.repeat(positive_spec[np.newaxis, :, :], 3, axis=0)).float(),
                torch.from_numpy(np.repeat(negative_spec[np.newaxis, :, :], 3, axis=0)).float())

# --- 3. MODEL DEFINITION ---
class PositiveControlNet(nn.Module):
    def __init__(self, embedding_dim=64):
        super(PositiveControlNet, self).__init__()
        # Load an official pre-trained ResNet-50
        self.backbone = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', pretrained=True)
        # Replace the final layer (the classifier) with our embedding head
        n_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(n_features, embedding_dim)

    def forward(self, x):
        return self.backbone(x)

# --- 4. MAIN SCRIPT ---
if __name__ == '__main__':
    print("Loading datasets...")
    train_df = pd.read_pickle(os.path.join('data', 'train_dataset.pkl'))
    val_df = pd.read_pickle(os.path.join('data', 'val_dataset.pkl'))
    train_dataset = SimpleTripletDataset(train_df)
    val_dataset = SimpleTripletDataset(val_df)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = PositiveControlNet(embedding_dim=EMBEDDING_DIM).to(device)
    loss_fn = nn.TripletMarginLoss(margin=MARGIN)

    # --- PHASE 1: TRAIN ONLY THE HEAD ---
    print("\n--- Phase 1: Training only the new embedding head ---")
    # Freeze all layers in the backbone
    for param in model.backbone.parameters():
        param.requires_grad = False
    # Unfreeze the final layer (our embedding head)
    for param in model.backbone.fc.parameters():
        param.requires_grad = True
        
    optimizer = optim.Adam(model.backbone.fc.parameters(), lr=LEARNING_RATE_HEAD)
    
    for epoch in range(FROZEN_EPOCHS):
        model.train()
        total_loss = 0.0
        for anchor, positive, negative in tqdm(train_loader, desc=f"Epoch {epoch+1}/{FROZEN_EPOCHS}"):
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
            optimizer.zero_grad()
            anchor_emb, pos_emb, neg_emb = model(anchor), model(positive), model(negative)
            loss = loss_fn(anchor_emb, pos_emb, neg_emb)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/{FROZEN_EPOCHS} complete.")

    # Save the frozen-trained model
    frozen_path = os.path.join('models', 'resnet50_frozen.pth')
    torch.save(model.state_dict(), frozen_path)
    print(f"Model with trained head saved to {frozen_path}")
    
    # --- PHASE 2: FINE-TUNE THE ENTIRE MODEL ---
    print("\n--- Phase 2: Fine-tuning the entire model ---")
    # Unfreeze all layers
    for param in model.backbone.parameters():
        param.requires_grad = True
        
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE_FINETUNE) # Use a very low learning rate
    best_val_loss = float('inf')
    finetuned_path = os.path.join('models', 'resnet50_finetuned.pth')

    for epoch in range(FINETUNE_EPOCHS):
        model.train()
        total_train_loss = 0.0
        for anchor, positive, negative in tqdm(train_loader, desc=f"Epoch {epoch+1+FROZEN_EPOCHS}/{FINETUNE_EPOCHS+FROZEN_EPOCHS}"):
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
            optimizer.zero_grad()
            anchor_emb, pos_emb, neg_emb = model(anchor), model(positive), model(negative)
            loss = loss_fn(anchor_emb, pos_emb, neg_emb)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
        
        avg_train_loss = total_train_loss / len(train_loader)
        
        # Validation
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for anchor, positive, negative in val_loader:
                anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
                anchor_emb, pos_emb, neg_emb = model(anchor), model(positive), model(negative)
                val_loss = loss_fn(anchor_emb, pos_emb, neg_emb)
                total_val_loss += val_loss.item()
        avg_val_loss = total_val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1+FROZEN_EPOCHS}/{FINETUNE_EPOCHS+FROZEN_EPOCHS} -> Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), finetuned_path)
            print(f"   -> Val loss improved. Saving best fine-tuned model.")
    
    print(f"\nFine-tuning complete. Best model saved to {finetuned_path} with val loss: {best_val_loss:.4f}")