# src/evaluate_external.py
import torch
import pandas as pd
import numpy as np
import os
from model import EmbeddingNet
from dataset import generate_spectrograms
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
import glob

# --- 1. CONFIGURATION ---
MODEL_PATH = os.path.join('models', 'embedding_net_balanced.pth')
EMBEDDING_DIM = 64

# --- CORRECTED PATHS AND NAMES ---
EXTERNAL_DATA_PATH = os.path.join('data', 'external')
AUDIO_FOLDER = os.path.join(EXTERNAL_DATA_PATH, 'littleowl-fg', 'wav', 'littleowl-fg')  # Fixed path
METADATA_CSV = os.path.join(EXTERNAL_DATA_PATH, 'csv', 'csv', 'littleowl-acrossyear-fg-tst.csv')  # Fixed path

# --- CORRECTED COLUMN NAMES ---
FILENAME_COLUMN = 'wavfilename'  # Fixed column name

# --- 2. LOAD MODEL ---
print("Loading our champion Zebra Finch model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EmbeddingNet(embedding_dim=EMBEDDING_DIM)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.to(device)
model.eval()

# --- 3. LOAD AND PREPARE EXTERNAL DATASET ---
print(f"Loading external dataset from: {METADATA_CSV}")
try:
    df = pd.read_csv(METADATA_CSV)
    
    # The CSV format has individual IDs as column headers with 1s indicating which individual each file belongs to
    # We need to melt the dataframe to get individual labels
    individual_columns = [col for col in df.columns if col != FILENAME_COLUMN]
    
    # Melt the dataframe to get individual-file pairs
    df_melted = df.melt(id_vars=[FILENAME_COLUMN], value_vars=individual_columns,
                        var_name='individual', value_name='belongs_to_individual')
    
    # Keep only rows where belongs_to_individual == 1
    df_melted = df_melted[df_melted['belongs_to_individual'] == 1].drop('belongs_to_individual', axis=1)
    
    # Construct the full file path
    df_melted['file_path'] = df_melted.apply(lambda row: os.path.join(AUDIO_FOLDER, row[FILENAME_COLUMN]), axis=1)
    
    # Filter for files that actually exist
    df_melted = df_melted[df_melted['file_path'].apply(os.path.exists)].reset_index(drop=True)

    label_encoder = LabelEncoder()
    df_melted['label'] = label_encoder.fit_transform(df_melted['individual'])
    
    print(f"Found {len(df_melted)} valid files from {len(df_melted['individual'].unique())} unique Little Owls.")
    df = df_melted  # Use the processed dataframe
    
except Exception as e:
    print(f"Error loading or parsing the dataset: {e}")
    print("Please make sure the paths and column names in the script are correct.")
    exit()

y_test = df['label'].values

# --- 4. GENERATE EMBEDDINGS ---
print("Generating embeddings for the external dataset...")
test_embeddings = []
with torch.no_grad():
    for f_path in tqdm(df['file_path'].values):
        try:
            spec_freq, spec_time = generate_spectrograms(f_path)
            spec_freq_tensor = torch.from_numpy(spec_freq).unsqueeze(0).unsqueeze(0).float().to(device)
            spec_time_tensor = torch.from_numpy(spec_time).unsqueeze(0).unsqueeze(0).float().to(device)
            embedding = model(spec_freq_tensor, spec_time_tensor)  # EmbeddingNet returns single embedding
            test_embeddings.append(embedding.cpu().numpy().flatten())
        except Exception as e:
            print(f"Skipping file {f_path} due to error: {e}")
            test_embeddings.append(None)

valid_indices = [i for i, emb in enumerate(test_embeddings) if emb is not None]
test_embeddings = np.array([test_embeddings[i] for i in valid_indices])
y_test = y_test[valid_indices]

# --- 5. EVALUATE ---
if len(test_embeddings) > 0:
    print("Evaluating embeddings with k-Nearest Neighbors (k=5)...")
    n_neighbors = min(5, min(pd.Series(y_test).value_counts()))
    if n_neighbors < 1: n_neighbors = 1
    
    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn.fit(test_embeddings, y_test)
    y_pred = knn.predict(test_embeddings)

    accuracy = accuracy_score(y_test, y_pred)
    num_classes = len(np.unique(y_test))
    random_chance = 1 / num_classes if num_classes > 0 else 0

    print("\n--- EXTERNAL VALIDATION COMPLETE ---")
    print(f"Accuracy on Little Owl Dataset: {accuracy * 100:.2f}%")
    print(f"Random Chance for this dataset: {random_chance * 100:.2f}%")
    print("------------------------------------")
else:
    print("No valid embeddings were generated. Evaluation cannot proceed.")