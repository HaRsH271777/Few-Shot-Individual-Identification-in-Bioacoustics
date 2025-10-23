# src/find_my_cat.py
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import os
from model import DualInputNet
from dataset import generate_spectrograms  # Use the standard spectrogram generation
from sklearn.metrics import classification_report
from tqdm import tqdm
import glob
import librosa
import random

# --- 1. CONFIGURATION ---
MODEL_PATH = os.path.join('models', 'embedding_net_final.pth')
EMBEDDING_DIM = 64
DATASET_PATH = os.path.join('data', 'MyCatDetection', 'dataset')  # Point to extracted dataset
ENROLLED_CAT_ID = 'ANI01'  # Let's choose cat 'ANI01' to be "our cat"
NUM_ENROLL_SAMPLES = 5
SIMILARITY_THRESHOLD = 0.7 # If cosine similarity is > 0.7, we'll say it's a match
WINDOW_SECONDS = 2.94  # Use the same window size as training
HOP_SECONDS = 1.0

# --- 2. LOAD MODEL ---
print("Loading our champion Zebra Finch model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DualInputNet(embedding_dim=EMBEDDING_DIM)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.to(device)
model.eval()

# --- 3. LOAD AND PREPARE DATA ---
print(f"Loading external dataset from: {DATASET_PATH}")
try:
    filepaths = glob.glob(os.path.join(DATASET_PATH, '*.wav'))
    if not filepaths: raise FileNotFoundError
    
    # Extract cat ID from filename pattern: B_ANI01_MC_FN_SIM01_101.wav -> ANI01
    individual_ids = [os.path.basename(p).split('_')[1] for p in filepaths]
    df = pd.DataFrame({'file_path': filepaths, 'cat_id': individual_ids})
    
    # Print available cats for reference
    unique_cats = df['cat_id'].unique()
    print(f"Found {len(unique_cats)} cats: {sorted(unique_cats)[:10]}...")  # Show first 10
    
    # Split data into our enrolled cat vs. all other cats
    enrolled_cat_df = df[df['cat_id'] == ENROLLED_CAT_ID]
    other_cats_df = df[df['cat_id'] != ENROLLED_CAT_ID]
    
    if len(enrolled_cat_df) < NUM_ENROLL_SAMPLES:
        print(f"Warning: Only {len(enrolled_cat_df)} files available for cat {ENROLLED_CAT_ID}, using all of them.")
        NUM_ENROLL_SAMPLES = len(enrolled_cat_df) - 1 if len(enrolled_cat_df) > 1 else 1
    
    # Select enrollment files and create the search pool
    enroll_files = enrolled_cat_df.sample(n=NUM_ENROLL_SAMPLES, random_state=42)
    search_pool_df = pd.concat([
        enrolled_cat_df.drop(enroll_files.index), # The rest of our cat's files
        other_cats_df.sample(n=min(50, len(other_cats_df)), random_state=42) # Sample 50 other cats for faster testing
    ]).sample(frac=1, random_state=42).reset_index(drop=True) # Shuffle the pool

    print(f"Enrolling cat '{ENROLLED_CAT_ID}' using {len(enroll_files)} files.")
    print(f"Created a search pool with {len(search_pool_df)} files to check.")
    
except Exception as e:
    print(f"Error loading or preparing data: {e}")
    exit()

# --- 4. PHASE 1: ENROLLMENT ---
print("\n--- Phase 1: Creating Master Voiceprint for 'My Cat' ---")
enrollment_embeddings = []
with torch.no_grad():
    for f_path in tqdm(enroll_files['file_path'].values, desc="Enrolling"):
        # Use the standard spectrogram generation from dataset.py
        s_db_freq, s_db_time = generate_spectrograms(f_path)
        
        # Convert to tensors
        sf_tensor = torch.from_numpy(s_db_freq).unsqueeze(0).unsqueeze(0).float().to(device)
        st_tensor = torch.from_numpy(s_db_time).unsqueeze(0).unsqueeze(0).float().to(device)
        
        # Get embedding (DualInputNet returns embedding and chip logits)
        embedding, _ = model(sf_tensor, st_tensor)
        enrollment_embeddings.append(embedding.cpu().numpy())

# Average all file embeddings to create one master voiceprint
master_voiceprint = np.mean(enrollment_embeddings, axis=0).flatten()
master_voiceprint_tensor = torch.from_numpy(master_voiceprint).unsqueeze(0)
print("Master voiceprint for 'My Cat' created successfully.")

# --- 5. PHASE 2: MONITORING/SEARCH ---
print("\n--- Phase 2: Searching for 'My Cat' in the Mixed Pool ---")
similarities = []
true_labels = []
with torch.no_grad():
    for idx, row in tqdm(search_pool_df.iterrows(), total=len(search_pool_df), desc="Searching"):
        f_path = row['file_path']
        is_my_cat = 1 if row['cat_id'] == ENROLLED_CAT_ID else 0
        true_labels.append(is_my_cat)
        
        # Use standard spectrogram generation (full file)
        s_db_freq, s_db_time = generate_spectrograms(f_path)
        
        # Convert to tensors
        sf_tensor = torch.from_numpy(s_db_freq).unsqueeze(0).unsqueeze(0).float().to(device)
        st_tensor = torch.from_numpy(s_db_time).unsqueeze(0).unsqueeze(0).float().to(device)
        
        # Get embedding (DualInputNet returns embedding and chip logits)
        embedding, _ = model(sf_tensor, st_tensor)
        embedding = embedding.cpu()
        
        # Compare this file's voiceprint to the master voiceprint
        similarity = F.cosine_similarity(embedding, master_voiceprint_tensor).item()
        similarities.append(similarity)

# --- 6. SIMILARITY ANALYSIS ---
print("\n--- Analyzing Similarity Distribution ---")
my_cat_similarities = [s for s, t in zip(similarities, true_labels) if t == 1]
other_cat_similarities = [s for s, t in zip(similarities, true_labels) if t == 0]

print(f"My cat similarities: mean={np.mean(my_cat_similarities):.3f}, min={np.min(my_cat_similarities):.3f}, max={np.max(my_cat_similarities):.3f}")
print(f"Other cats similarities: mean={np.mean(other_cat_similarities):.3f}, min={np.min(other_cat_similarities):.3f}, max={np.max(other_cat_similarities):.3f}")

# Find optimal threshold
thresholds = np.arange(0.5, 1.0, 0.05)
best_threshold = SIMILARITY_THRESHOLD
best_f1 = 0

print("\nTesting different thresholds:")
for thresh in thresholds:
    predictions = [1 if s > thresh else 0 for s in similarities]
    tp = sum([p == 1 and t == 1 for p, t in zip(predictions, true_labels)])
    fp = sum([p == 1 and t == 0 for p, t in zip(predictions, true_labels)])
    fn = sum([p == 0 and t == 1 for p, t in zip(predictions, true_labels)])
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"Threshold {thresh:.2f}: Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}")
    
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = thresh

print(f"\nBest threshold: {best_threshold:.2f} (F1={best_f1:.3f})")

# Use best threshold for final predictions
predictions = [1 if s > best_threshold else 0 for s in similarities]

# --- 6. CALCULATE METRICS ---
print("\n--- 'FIND MY CAT' EXPERIMENT COMPLETE ---")
target_names = ['Other Cat', 'My Cat']
print(classification_report(true_labels, predictions, target_names=target_names))

# Additional analysis
true_positives = sum([p == 1 and t == 1 for p, t in zip(predictions, true_labels)])
false_positives = sum([p == 1 and t == 0 for p, t in zip(predictions, true_labels)])
true_negatives = sum([p == 0 and t == 0 for p, t in zip(predictions, true_labels)])
false_negatives = sum([p == 0 and t == 1 for p, t in zip(predictions, true_labels)])

print("\n--- DETAILED RESULTS ---")
print(f"True Positives (correctly identified my cat): {true_positives}")
print(f"False Positives (other cats mistaken as mine): {false_positives}")
print(f"True Negatives (correctly identified other cats): {true_negatives}")
print(f"False Negatives (my cat missed): {false_negatives}")
print(f"\nOptimal similarity threshold: {best_threshold:.2f} (was {SIMILARITY_THRESHOLD})")
print(f"Target cat: {ENROLLED_CAT_ID}")
print("-----------------------------------------")
print("'precision' = Of all the alerts, how many were correct?")
print("'recall' = Of all the times 'My Cat' was present, how many did we find?")
