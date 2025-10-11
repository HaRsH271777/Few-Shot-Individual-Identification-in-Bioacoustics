# src/train_prototypical.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import os
from model import DualInputNet
from dataset import generate_spectrograms, TripletSpectrogramDataset # Import the original dataset
from tqdm import tqdm
import random

# --- 1. CONFIGURATION ---
N_WAY = 5
K_SHOT = 5
N_QUERY = 5
NUM_EPISODES = 1000
LEARNING_RATE = 3e-5
EMBEDDING_DIM = 64
CHAMPION_MODEL_PATH = os.path.join('models', 'embedding_net_balanced.pth')

# --- 2. EPISODIC DATASET for TRAINING ---
class EpisodicDataset(Dataset):
    def __init__(self, df):
        self.df = df
        class_counts = self.df['label'].value_counts()
        valid_classes = class_counts[class_counts >= (K_SHOT + N_QUERY)].index
        self.labels = valid_classes.tolist()
        if len(self.labels) < N_WAY:
            raise ValueError(f"Not enough classes with {K_SHOT + N_QUERY} samples to form {N_WAY}-way episodes.")

    def __len__(self):
        return NUM_EPISODES

    def __getitem__(self, index):
        episode_classes = random.sample(self.labels, N_WAY)
        support_specs_freq, support_specs_time, support_labels = [], [], []
        query_specs_freq, query_specs_time, query_labels = [], [], []

        for i, class_label in enumerate(episode_classes):
            class_samples = self.df[self.df['label'] == class_label]['file_path'].values
            selected_paths = np.random.choice(class_samples, K_SHOT + N_QUERY, replace=False)
            
            for path in selected_paths[:K_SHOT]:
                spec_f, spec_t = generate_spectrograms(path)
                support_specs_freq.append(torch.from_numpy(spec_f).unsqueeze(0).float())
                support_specs_time.append(torch.from_numpy(spec_t).unsqueeze(0).float())
                support_labels.append(i)
            
            for path in selected_paths[K_SHOT:]:
                spec_f, spec_t = generate_spectrograms(path)
                query_specs_freq.append(torch.from_numpy(spec_f).unsqueeze(0).float())
                query_specs_time.append(torch.from_numpy(spec_t).unsqueeze(0).float())
                query_labels.append(i)

        return (torch.stack(support_specs_freq), torch.stack(support_specs_time), torch.LongTensor(support_labels),
                torch.stack(query_specs_freq), torch.stack(query_specs_time), torch.LongTensor(query_labels))

# --- 3. PROTOTYPICAL LOSS ---
def prototypical_loss(model, support_f, support_t, query_f, query_t, query_y, device):
    support_f, support_t, query_f, query_t, query_y = support_f.to(device), support_t.to(device), query_f.to(device), query_t.to(device), query_y.to(device)
    
    support_embeddings = model(support_f, support_t)
    query_embeddings = model(query_f, query_t)

    prototypes = []
    support_y_indices = torch.arange(N_WAY).repeat_interleave(K_SHOT)
    for i in range(N_WAY):
        prototypes.append(support_embeddings[support_y_indices == i].mean(dim=0))
    prototypes = torch.stack(prototypes)

    dists = torch.cdist(query_embeddings, prototypes)
    log_p_y = (-dists).log_softmax(dim=1)
    loss = -log_p_y.gather(1, query_y.view(-1, 1)).squeeze().mean()
    
    _, y_hat = log_p_y.max(1)
    acc = (y_hat == query_y).float().mean()
    
    return loss, acc

# --- 4. MAIN SCRIPT ---
print("Loading data for episodic training...")
train_df = pd.read_pickle(os.path.join('data', 'train_dataset.pkl'))
val_df = pd.read_pickle(os.path.join('data', 'val_dataset.pkl'))

train_dataset = EpisodicDataset(train_df)
# Use our original TripletSpectrogramDataset for validation
val_dataset = TripletSpectrogramDataset(val_df, is_train=False)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = DualInputNet(embedding_dim=EMBEDDING_DIM).to(device)
model.load_state_dict(torch.load(CHAMPION_MODEL_PATH, map_location=device, weights_only=True))
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
triplet_loss_fn_val = nn.TripletMarginLoss() # Loss function for validation

print("Starting prototypical fine-tuning...")
best_val_loss = float('inf')
model_path = os.path.join('models', 'embedding_net_prototypical.pth')

for episode_idx in range(NUM_EPISODES):
    model.train()
    support_f, support_t, _, query_f, query_t, query_y = train_dataset[episode_idx]
    
    loss, acc = prototypical_loss(model, support_f, support_t, query_f, query_t, query_y, device)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if (episode_idx + 1) % 100 == 0:
        # --- NEW VALIDATION LOOP ---
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for anchor_f, anchor_t, pos_f, pos_t, neg_f, neg_t in val_loader:
                anchor_f, anchor_t = anchor_f.to(device), anchor_t.to(device)
                pos_f, pos_t = pos_f.to(device), pos_t.to(device)
                neg_f, neg_t = neg_f.to(device), neg_t.to(device)
                
                anchor_emb = model(anchor_f, anchor_t)
                pos_emb = model(pos_f, pos_t)
                neg_emb = model(neg_f, neg_t)
                
                val_loss = triplet_loss_fn_val(anchor_emb, pos_emb, neg_emb)
                total_val_loss += val_loss.item()
        
        avg_val_loss = total_val_loss / len(val_loader)
        print(f"Episode {episode_idx+1}/{NUM_EPISODES} -> Train Loss: {loss.item():.4f}, Train Acc: {acc.item():.4f}, Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), model_path)
            print(f"   -> Validation loss improved. Saving model to {model_path}")
            
print(f"\nPrototypical fine-tuning complete. Best model saved with validation loss: {best_val_loss:.4f}")