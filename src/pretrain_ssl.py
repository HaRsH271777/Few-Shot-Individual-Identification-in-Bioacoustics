# src/pretrain_ssl.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import os
import timm
from tqdm import tqdm
import librosa
import random

# --- 1. CONFIGURATION ---
BATCH_SIZE = 32
LEARNING_RATE = 0.0003
NUM_EPOCHS = 30 # SSL requires a good number of epochs
EMBEDDING_DIM = 64 # The final dimension of the backbone output
PROJECTION_DIM = 128 # The dimension of the projection head output

# --- 2. DATASET FOR CONTRASTIVE LEARNING ---
# This dataset returns two different, augmented views of the same spectrogram
class ContrastiveDataset(Dataset):
    def __init__(self, df):
        self.file_paths = df['file_path'].values
        
    def __len__(self):
        return len(self.file_paths)

    def _augment(self, spectrogram):
        # Apply a chain of augmentations
        if random.random() < 0.5: # Add Noise
            noise = np.random.randn(*spectrogram.shape)
            spectrogram = spectrogram + noise * 0.02
        
        if random.random() < 0.5: # Time Masking
            num_time_steps = spectrogram.shape[1]
            t_zero = int(np.random.uniform(0, num_time_steps - 30))
            spectrogram[:, t_zero:t_zero + 30] = 0

        if random.random() < 0.5: # Freq Masking
            num_mel_channels = spectrogram.shape[0]
            f_zero = int(np.random.uniform(0, num_mel_channels - 30))
            spectrogram[f_zero:f_zero + 30, :] = 0
            
        return spectrogram

    def __getitem__(self, index):
        file_path = self.file_paths[index]
        
        # Load and pad/truncate to a fixed length
        y, sr = librosa.load(file_path, sr=22050)
        fixed_length_samples = int(2.94 * sr)
        if len(y) > fixed_length_samples: y = y[:fixed_length_samples]
        else: y = np.pad(y, (0, fixed_length_samples - len(y)), mode='constant')
        
        # Create the base spectrogram
        s = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=512)
        s_db = librosa.power_to_db(s, ref=np.max)
        
        # Create two augmented views
        view1 = self._augment(s_db.copy())
        view2 = self._augment(s_db.copy())
        
        return (torch.from_numpy(view1).unsqueeze(0).float(),
                torch.from_numpy(view2).unsqueeze(0).float())

# --- 3. MODEL WITH PROJECTION HEAD ---
class SSLModel(nn.Module):
    def __init__(self):
        super(SSLModel, self).__init__()
        self.backbone = timm.create_model('efficientnet_b0', pretrained=False, in_chans=1)
        n_features = self.backbone.classifier.in_features
        # Replace classifier with a projection head for SSL
        self.backbone.classifier = nn.Sequential(
            nn.Linear(n_features, n_features),
            nn.ReLU(),
            nn.Linear(n_features, PROJECTION_DIM)
        )
    def forward(self, x):
        return self.backbone(x)

# --- 4. CONTRASTIVE LOSS (NT-Xent) ---
class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.5):
        super(NTXentLoss, self).__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()
        self.similarity_f = nn.CosineSimilarity(dim=2)

    def forward(self, z_i, z_j):
        batch_size = z_i.shape[0]
        z = torch.cat([z_i, z_j], dim=0)
        sim = self.similarity_f(z.unsqueeze(1), z.unsqueeze(0)) / self.temperature
        
        sim_i_j = torch.diag(sim, batch_size)
        sim_j_i = torch.diag(sim, -batch_size)
        
        positive_samples = torch.cat([sim_i_j, sim_j_i], dim=0).reshape(2 * batch_size, 1)
        mask = torch.ones((2 * batch_size, 2 * batch_size), dtype=bool).fill_diagonal_(0)
        negative_samples = sim[mask].reshape(2 * batch_size, -1)
        
        labels = torch.zeros(2 * batch_size).to(positive_samples.device).long()
        logits = torch.cat([positive_samples, negative_samples], dim=1)
        return self.criterion(logits, labels)

# --- 5. MAIN SCRIPT ---
if __name__ == '__main__':
    # We can use all our data for self-supervised learning, as we don't need labels
    print("Loading all data files...")
    train_df = pd.read_pickle(os.path.join('data', 'train_dataset.pkl'))
    val_df = pd.read_pickle(os.path.join('data', 'val_dataset.pkl'))
    test_df = pd.read_pickle(os.path.join('data', 'test_dataset.pkl'))
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    dataset = ContrastiveDataset(all_df)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = SSLModel().to(device)
    loss_fn = NTXentLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Starting self-supervised pre-training for {NUM_EPOCHS} epochs...")
    for epoch in range(NUM_EPOCHS):
        total_loss = 0
        for view1, view2 in tqdm(loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}"):
            view1, view2 = view1.to(device), view2.to(device)
            optimizer.zero_grad()
            
            z1 = model(view1)
            z2 = model(view2)
            
            loss = loss_fn(z1, z2)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} -> Avg. Loss: {total_loss / len(loader):.4f}")

    # --- 6. SAVE THE PRE-TRAINED BACKBONE ---
    print("Pre-training complete. Saving backbone weights...")
    backbone_path = os.path.join('models', 'efficientnet_ssl_pretrained.pth')
    os.makedirs('models', exist_ok=True)
    # We only save the state of the backbone part of the model
    torch.save(model.backbone.state_dict(), backbone_path)
    print(f"Pre-trained backbone saved to {backbone_path}")