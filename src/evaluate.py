# src/evaluate.py
import torch
import pandas as pd
import numpy as np
import os
from model import EmbeddingNet
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# --- 1. CONFIGURATION ---
MODEL_PATH = os.path.join('models', 'embedding_net_hard_mined.pth') # <-- UPDATED THIS LINE
TEST_DATA_PATH = os.path.join('data', 'test_dataset.pkl')
EMBEDDING_DIM = 64

# --- 2. LOAD MODEL AND DATA ---
print("Loading model and test data...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = EmbeddingNet(embedding_dim=EMBEDDING_DIM)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.to(device)
model.eval()

test_df = pd.read_pickle(TEST_DATA_PATH)
X_test = np.stack(test_df['spectrogram_padded'].values)
y_test = test_df['label'].values

# --- 3. GENERATE EMBEDDINGS FOR THE TEST SET ---
print("Generating embeddings for the test set...")
test_embeddings = []
with torch.no_grad():
    for spec in X_test:
        spec_tensor = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0).float().to(device)
        embedding = model(spec_tensor)
        test_embeddings.append(embedding.cpu().numpy().flatten())

test_embeddings = np.array(test_embeddings)

# --- 4. EVALUATE WITH K-NEAREST NEIGHBORS ---
print("Evaluating embeddings with k-Nearest Neighbors (k=5)...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(test_embeddings, y_test)
y_pred = knn.predict(test_embeddings)

accuracy = accuracy_score(y_test, y_pred)

print("\n--- FINAL EVALUATION COMPLETE ---")
print(f"Final Test Set Accuracy: {accuracy * 100:.2f}%")
print("---------------------------------")