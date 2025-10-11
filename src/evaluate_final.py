# src/evaluate_final.py
import torch
import pandas as pd
import numpy as np
import os
from model import DualInputNet # Our model now has two outputs
from dataset import generate_spectrograms
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from tqdm import tqdm

# --- 1. CONFIGURATION ---
MODEL_PATH = os.path.join('models', 'embedding_net_final.pth') # <-- The newest model
TEST_DATA_PATH = os.path.join('data', 'test_dataset.pkl')
EMBEDDING_DIM = 64

# --- 2. LOAD MODEL AND DATA ---
print("Loading final model and test data...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DualInputNet(embedding_dim=EMBEDDING_DIM)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.to(device)
model.eval()

test_df = pd.read_pickle(TEST_DATA_PATH)
y_test = test_df['label'].values
file_paths = test_df['file_path'].values

# --- 3. GENERATE EMBEDDINGS FOR THE TEST SET ---
print("Generating embeddings for the test set...")
test_embeddings = []
with torch.no_grad():
    for f_path in tqdm(file_paths):
        spec_freq, spec_time = generate_spectrograms(f_path)
        
        spec_freq_tensor = torch.from_numpy(spec_freq).unsqueeze(0).unsqueeze(0).float().to(device)
        spec_time_tensor = torch.from_numpy(spec_time).unsqueeze(0).unsqueeze(0).float().to(device)
        
        # Get the embedding (we ignore the second output, chip_logits)
        embedding, _ = model(spec_freq_tensor, spec_time_tensor)
        test_embeddings.append(embedding.cpu().numpy().flatten())

test_embeddings = np.array(test_embeddings)

# --- 4. EVALUATE WITH K-NEAREST NEIGHBORS ---
print("Evaluating embeddings with k-Nearest Neighbors (k=5)...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(test_embeddings, y_test)
y_pred = knn.predict(test_embeddings)

accuracy = accuracy_score(y_test, y_pred)

print("\n--- FINAL FINE-TUNING EVALUATION ---")
print(f"Final Test Set Accuracy: {accuracy * 100:.2f}%")
print("------------------------------------")