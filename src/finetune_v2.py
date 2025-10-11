# src/finetune_v2.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import os
from model import DualInputNet # Import our dual-input model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# --- 1. CONFIGURATION ---
BATCH_SIZE = 32
LEARNING_RATE = 1e-4 # Low learning rate for fine-tuning
NUM_EPOCHS = 3
EMBEDDING_DIM = 64
MARGIN = 0.2
DATASET_CSV = os.path.join('data', 'dataset_v2.csv')

# --- 2. DATASET FOR PREPROCESSED NPZ FILES ---
class PreprocessedTripletDataset(Dataset):
    def __init__(self, df, max_len_lin=128, max_len_mel=128):
        self.df = df
        self.labels = self.df['label'].values
        self.file_paths = self.df['file_path'].values
        self.max_len_lin = max_len_lin
        self.max_len_mel = max_len_mel
        
        self.label_to_indices = {label: np.where(self.labels == label)[0]
                                 for label in np.unique(self.labels)}

    def __len__(self):
        return len(self.df)

    def _load_and_pad(self, file_path):
        with np.load(file_path) as data:
            spec_lin = data['linear']
            spec_mel = data['mel']
        
        # Pad/Truncate Linear
        if spec_lin.shape[1] > self.max_len_lin:
            spec_lin = spec_lin[:, :self.max_len_lin]
        else:
            pad_width = self.max_len_lin - spec_lin.shape[1]
            spec_lin = np.pad(spec_lin, ((0, 0), (0, pad_width)), mode='constant', constant_values=spec_lin.min())
            
        # Pad/Truncate Mel
        if spec_mel.shape[1] > self.max_len_mel:
            spec_mel = spec_mel[:, :self.max_len_mel]
        else:
            pad_width = self.max_len_mel - spec_mel.shape[1]
            spec_mel = np.pad(spec_mel, ((0, 0), (0, pad_width)), mode='constant', constant_values=spec_mel.min())
            
        return spec_lin, spec_mel

    def __getitem__(self, index):
        anchor_path = self.file_paths[index]
        anchor_label = self.labels[index]
        
        positive_indices = self.label_to_indices[anchor_label]
        positive_index = np.random.choice(positive_indices)
        positive_path = self.file_paths[positive_index]

        negative_label = np.random.choice(list(set(self.label_to_indices.keys()) - {anchor_label}))
        negative_indices = self.label_to_indices[negative_label]
        negative_index = np.random.choice(negative_indices)
        negative_path = self.file_paths[negative_index]

        anchor_lin, anchor_mel = self._load_and_pad(anchor_path)
        positive_lin, positive_mel = self._load_and_pad(positive_path)
        negative_lin, negative_mel = self._load_and_pad(negative_path)
        
        return (torch.from_numpy(anchor_lin).unsqueeze(0).float(),
                torch.from_numpy(anchor_mel).unsqueeze(0).float(),
                torch.from_numpy(positive_lin).unsqueeze(0).float(),
                torch.from_numpy(positive_mel).unsqueeze(0).float(),
                torch.from_numpy(negative_lin).unsqueeze(0).float(),
                torch.from_numpy(negative_mel).unsqueeze(0).float())

# --- 3. LOAD DATA AND INITIALIZE MODEL ---
print("Loading new preprocessed dataset...")
df = pd.read_csv(DATASET_CSV)

# Encode labels
label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['bird_id'])

# Split data
train_ids, test_ids = train_test_split(df['bird_id'].unique(), test_size=0.3, random_state=42)
train_df = df[df['bird_id'].isin(train_ids)]
val_df = df[df['bird_id'].isin(test_ids)] # Using test set as validation for this short run

train_dataset = PreprocessedTripletDataset(train_df)
val_dataset = PreprocessedTripletDataset(val_df)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
model = DualInputNet(embedding_dim=EMBEDDING_DIM).to(device)
loss_fn = nn.TripletMarginLoss(margin=MARGIN)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 4. FINE-TUNING LOOP ---
best_val_loss = float('inf')
model_path = os.path.join('models', 'embedding_net_tail_cleaned.pth')
print(f"Starting fine-tuning for {NUM_EPOCHS} epochs...")

for epoch in range(NUM_EPOCHS):
    model.train()
    total_train_loss = 0.0
    for anchor_lin, anchor_mel, pos_lin, pos_mel, neg_lin, neg_mel in tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}"):
        anchor_lin, anchor_mel = anchor_lin.to(device), anchor_mel.to(device)
        pos_lin, pos_mel = pos_lin.to(device), pos_mel.to(device)
        neg_lin, neg_mel = neg_lin.to(device), neg_mel.to(device)
        
        optimizer.zero_grad()
        anchor_embedding = model(anchor_lin, anchor_mel)
        positive_embedding = model(pos_lin, pos_mel)
        negative_embedding = model(neg_lin, neg_mel)
        
        loss = loss_fn(anchor_embedding, positive_embedding, negative_embedding)
        loss.backward()
        optimizer.step()
        total_train_loss += loss.item()
    
    avg_train_loss = total_train_loss / len(train_loader)

    model.eval()
    total_val_loss = 0.0
    with torch.no_grad():
        for anchor_lin, anchor_mel, pos_lin, pos_mel, neg_lin, neg_mel in val_loader:
            anchor_lin, anchor_mel = anchor_lin.to(device), anchor_mel.to(device)
            pos_lin, pos_mel = pos_lin.to(device), pos_mel.to(device)
            neg_lin, neg_mel = neg_lin.to(device), neg_mel.to(device)
            anchor_embedding = model(anchor_lin, anchor_mel)
            positive_embedding = model(pos_lin, pos_mel)
            negative_embedding = model(neg_lin, neg_mel)
            loss = loss_fn(anchor_embedding, positive_embedding, negative_embedding)
            total_val_loss += loss.item()
    avg_val_loss = total_val_loss / len(val_loader)

    print(f"Epoch {epoch+1}/{NUM_EPOCHS} -> Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), model_path)
        print(f"   -> Validation loss improved. Saving model to {model_path}")

print(f"\nFine-tuning complete. Best model saved to {model_path} with final validation loss: {best_val_loss:.4f}")