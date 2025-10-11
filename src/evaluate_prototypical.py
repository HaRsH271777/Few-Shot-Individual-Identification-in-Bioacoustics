# src/evaluate_prototypical.py
import torch
import pandas as pd
import numpy as np
import os
from model import DualInputNet
from dataset import generate_spectrograms
from tqdm import tqdm
import random

# --- 1. CONFIGURATION ---
MODEL_PATH = os.path.join('models', 'embedding_net_prototypical.pth')
TEST_DATA_PATH = os.path.join('data', 'test_dataset.pkl')
EMBEDDING_DIM = 64
# Evaluation episode settings
N_WAY = 5
K_SHOT = 5
N_QUERY = 10
NUM_EVAL_EPISODES = 200

# --- 2. LOAD MODEL AND DATA ---
print("Loading model and test data...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DualInputNet(embedding_dim=EMBEDDING_DIM)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.to(device)
model.eval()

test_df = pd.read_pickle(TEST_DATA_PATH)

# --- 3. EPISODIC EVALUATION ---
print(f"Running evaluation for {NUM_EVAL_EPISODES} episodes...")
episode_accuracies = []

with torch.no_grad():
    for _ in tqdm(range(NUM_EVAL_EPISODES)):
        # --- Create a test episode ---
        episode_classes = random.sample(list(test_df['label'].unique()), N_WAY)
        support_embeddings, query_embeddings, query_labels = [], [], []

        for i, class_label in enumerate(episode_classes):
            class_samples = test_df[test_df['label'] == class_label]
            
            # Ensure class has enough samples, skip if not
            if len(class_samples) < K_SHOT + N_QUERY:
                continue
                
            selected_paths = np.random.choice(class_samples['file_path'].values, K_SHOT + N_QUERY, replace=False)
            
            # Get embeddings for support set
            support_for_class = []
            for path in selected_paths[:K_SHOT]:
                spec_f, spec_t = generate_spectrograms(path)
                sf_tensor = torch.from_numpy(spec_f).unsqueeze(0).unsqueeze(0).float().to(device)
                st_tensor = torch.from_numpy(spec_t).unsqueeze(0).unsqueeze(0).float().to(device)
                support_for_class.append(model(sf_tensor, st_tensor))
            
            # Calculate prototype for this class
            prototype = torch.stack(support_for_class).mean(dim=0)
            support_embeddings.append(prototype)

            # Get embeddings for query set
            for path in selected_paths[K_SHOT:]:
                spec_f, spec_t = generate_spectrograms(path)
                sf_tensor = torch.from_numpy(spec_f).unsqueeze(0).unsqueeze(0).float().to(device)
                st_tensor = torch.from_numpy(spec_t).unsqueeze(0).unsqueeze(0).float().to(device)
                query_embeddings.append(model(sf_tensor, st_tensor))
                query_labels.append(i)

        if len(support_embeddings) < N_WAY: continue # Skip episode if a class was skipped

        prototypes = torch.cat(support_embeddings)
        query_embeddings = torch.cat(query_embeddings)
        query_labels = torch.LongTensor(query_labels).to(device)
        
        # --- Classify query points ---
        dists = torch.cdist(query_embeddings, prototypes)
        _, y_hat = (-dists).softmax(dim=1).max(1)
        
        episode_accuracies.append((y_hat == query_labels).float().mean().item())

final_accuracy = np.mean(episode_accuracies)

print("\n--- PROTOTYPICAL EVALUATION COMPLETE ---")
print(f"Final Test Set Accuracy: {final_accuracy * 100:.2f}%")
print("----------------------------------------")