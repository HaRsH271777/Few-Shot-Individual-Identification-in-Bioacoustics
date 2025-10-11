# src/evaluate_tta.py
import torch
import pandas as pd
import numpy as np
import os
from model import DualInputNet # <-- CORRECTED MODEL IMPORT
from dataset import generate_spectrograms
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from tqdm import tqdm

# --- 1. CONFIGURATION ---
MODEL_PATH = os.path.join('models', 'embedding_net_balanced.pth')
TEST_DATA_PATH = os.path.join('data', 'test_dataset.pkl') # Using the original test set split
EMBEDDING_DIM = 64
NUM_AUGMENTATIONS = 10

# --- 2. AUGMENTATION FUNCTIONS ---
def spec_augment(spectrogram):
    # (Augmentation functions are the same)
    spec_copy = spectrogram.copy()
    num_mel_channels, num_time_steps = spec_copy.shape
    if num_mel_channels > 30 and num_time_steps > 30:
        f_zero = int(np.random.uniform(0, num_mel_channels - 30)); spec_copy[f_zero:f_zero + 30, :] = 0
        t_zero = int(np.random.uniform(0, num_time_steps - 30)); spec_copy[:, t_zero:t_zero + 30] = 0
    return spec_copy

def add_noise(spectrogram):
    noise = np.random.randn(*spectrogram.shape)
    return spectrogram + noise * 0.02

# --- 3. LOAD MODEL AND DATA ---
print("Loading model and test data...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DualInputNet(embedding_dim=EMBEDDING_DIM) # <-- CORRECTED MODEL INSTANTIATION
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.to(device)
model.eval()

test_df = pd.read_pickle(TEST_DATA_PATH)
y_test = test_df['label'].values
file_paths = test_df['file_path'].values

# --- 4. GENERATE EMBEDDINGS WITH TTA ---
print(f"Generating embeddings for the test set with {NUM_AUGMENTATIONS} augmentations per sample...")
test_embeddings_tta = []
with torch.no_grad():
    for f_path in tqdm(file_paths):
        augmented_embeddings = []
        original_spec_freq, original_spec_time = generate_spectrograms(f_path)
        
        spec_freq_tensor = torch.from_numpy(original_spec_freq).unsqueeze(0).unsqueeze(0).float().to(device)
        spec_time_tensor = torch.from_numpy(original_spec_time).unsqueeze(0).unsqueeze(0).float().to(device)
        original_embedding = model(spec_freq_tensor, spec_time_tensor).cpu().numpy()
        augmented_embeddings.append(original_embedding)

        for _ in range(NUM_AUGMENTATIONS - 1):
            aug_spec_freq = spec_augment(original_spec_freq.copy()) if np.random.rand() > 0.5 else add_noise(original_spec_freq.copy())
            aug_spec_time = spec_augment(original_spec_time.copy()) if np.random.rand() > 0.5 else add_noise(original_spec_time.copy())
            
            aug_spec_freq_tensor = torch.from_numpy(aug_spec_freq).unsqueeze(0).unsqueeze(0).float().to(device)
            aug_spec_time_tensor = torch.from_numpy(aug_spec_time).unsqueeze(0).unsqueeze(0).float().to(device)
            aug_embedding = model(aug_spec_freq_tensor, aug_spec_time_tensor).cpu().numpy()
            augmented_embeddings.append(aug_embedding)
        
        final_embedding = np.mean(augmented_embeddings, axis=0).flatten()
        test_embeddings_tta.append(final_embedding)

test_embeddings_tta = np.array(test_embeddings_tta)

# --- 5. EVALUATE ---
print("Evaluating TTA embeddings with k-Nearest Neighbors (k=5)...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(test_embeddings_tta, y_test)
y_pred = knn.predict(test_embeddings_tta)
accuracy = accuracy_score(y_test, y_pred)

print("\n--- TTA EVALUATION COMPLETE ---")
print(f"Final Test Set Accuracy with TTA: {accuracy * 100:.2f}%")
print("---------------------------------")