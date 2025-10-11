# src/evaluate_v2.py
import torch
import pandas as pd
import numpy as np
import os
from model import DualInputNet
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from tqdm import tqdm

# --- 1. CONFIGURATION ---
MODEL_PATH = os.path.join('models', 'embedding_net_tail_cleaned.pth')
DATASET_CSV = os.path.join('data', 'dataset_v2.csv')
EMBEDDING_DIM = 64
MAX_LEN_LIN = 128
MAX_LEN_MEL = 128

# --- 2. LOAD MODEL AND DATA ---
print("Loading model and test data...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DualInputNet(embedding_dim=EMBEDDING_DIM)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.to(device)
model.eval()

df = pd.read_csv(DATASET_CSV)
label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['bird_id'])
le_classes = label_encoder.classes_

# Recreate the exact same test split as in the finetune script
train_ids, test_ids = train_test_split(df['bird_id'].unique(), test_size=0.3, random_state=42)
test_df = df[df['bird_id'].isin(test_ids)].reset_index(drop=True)

y_test = test_df['label'].values
file_paths = test_df['file_path'].values

# --- 3. GENERATE EMBEDDINGS FOR THE TEST SET ---
print("Generating embeddings for the test set...")
test_embeddings = []

def _load_and_pad(file_path):
    with np.load(file_path) as data:
        spec_lin = data['linear']
        spec_mel = data['mel']
    if spec_lin.shape[1] > MAX_LEN_LIN: spec_lin = spec_lin[:, :MAX_LEN_LIN]
    else: spec_lin = np.pad(spec_lin, ((0, 0), (0, MAX_LEN_LIN - spec_lin.shape[1])), mode='constant', constant_values=spec_lin.min())
    if spec_mel.shape[1] > MAX_LEN_MEL: spec_mel = spec_mel[:, :MAX_LEN_MEL]
    else: spec_mel = np.pad(spec_mel, ((0, 0), (0, MAX_LEN_MEL - spec_mel.shape[1])), mode='constant', constant_values=spec_mel.min())
    return spec_lin, spec_mel

with torch.no_grad():
    for f_path in tqdm(file_paths):
        spec_lin, spec_mel = _load_and_pad(f_path)
        
        spec_lin_tensor = torch.from_numpy(spec_lin).unsqueeze(0).unsqueeze(0).float().to(device)
        spec_mel_tensor = torch.from_numpy(spec_mel).unsqueeze(0).unsqueeze(0).float().to(device)
        
        embedding = model(spec_lin_tensor, spec_mel_tensor)
        test_embeddings.append(embedding.cpu().numpy().flatten())

test_embeddings = np.array(test_embeddings)

# --- 4. EVALUATE WITH K-NEAREST NEIGHBORS ---
print("Evaluating embeddings with k-Nearest Neighbors (k=5)...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(test_embeddings, y_test)
y_pred = knn.predict(test_embeddings)

accuracy = accuracy_score(y_test, y_pred)

print("\n--- 'TAIL-CLEAN' EVALUATION COMPLETE ---")
print(f"Final Test Set Accuracy: {accuracy * 100:.2f}%")
print("---------------------------------------")