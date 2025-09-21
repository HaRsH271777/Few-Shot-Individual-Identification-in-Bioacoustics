# src/visualize_neighbors.py
import torch
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import librosa
import librosa.display
from model import EmbeddingNet
from sklearn.neighbors import NearestNeighbors

# --- 1. CONFIGURATION ---
MODEL_PATH = os.path.join('models', 'embedding_net_best_tuned.pth')
TEST_DATA_PATH = os.path.join('data', 'test_dataset.pkl')
CLASSES_PATH = os.path.join('data', 'label_encoder_classes.npy')
EMBEDDING_DIM = 64
BIRD_TO_INSPECT = 'WhiLbl0010'

# --- 2. LOAD MODEL, DATA, AND GENERATE EMBEDDINGS ---
print("Loading resources and generating embeddings...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = EmbeddingNet(embedding_dim=EMBEDDING_DIM)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.to(device)
model.eval()

test_df = pd.read_pickle(TEST_DATA_PATH)
le_classes = np.load(CLASSES_PATH, allow_pickle=True)

spectrograms = np.stack(test_df['spectrogram_padded'].values)
embeddings = []
with torch.no_grad():
    for spec in spectrograms:
        spec_tensor = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0).float().to(device)
        embeddings.append(model(spec_tensor).cpu().numpy().flatten())
embeddings = np.array(embeddings)

# --- 3. FIND A SAMPLE AND ITS NEIGHBORS ---
try:
    # Find the integer label for our target bird
    target_label_int = np.where(le_classes == BIRD_TO_INSPECT)[0][0]
    
    # Get the original DataFrame index for the first matching bird
    original_df_index = test_df[test_df['label'] == target_label_int].index[0]
    
    # Get the positional index (0 to 874) for our NumPy arrays
    query_positional_index = test_df.index.get_loc(original_df_index)
    
except (IndexError, KeyError):
    print(f"Error: Bird ID '{BIRD_TO_INSPECT}' not found in the test set. Please check the ID.")
    exit()

# Use the positional index for NumPy arrays
query_embedding = embeddings[query_positional_index].reshape(1, -1)
query_spectrogram = spectrograms[query_positional_index]
# Use the original index for the Pandas DataFrame
query_bird_id = test_df.loc[original_df_index, 'bird_id']

print(f"Finding 5 nearest neighbors for a call from bird: {query_bird_id}")

nn = NearestNeighbors(n_neighbors=6, metric='cosine')
nn.fit(embeddings)
distances, indices = nn.kneighbors(query_embedding)

neighbor_positional_indices = indices[0][1:]

# --- 4. VISUALIZE THE RESULTS ---
fig, axes = plt.subplots(1, 6, figsize=(20, 4))
fig.suptitle(f"Nearest Neighbors for a call from '{query_bird_id}'", fontsize=16)

# Plot the query spectrogram
librosa.display.specshow(query_spectrogram, ax=axes[0], x_axis='time', y_axis='mel')
axes[0].set_title(f"Query Call\nID: {query_bird_id}")

# Plot the 5 neighbors
for i, neighbor_pos_idx in enumerate(neighbor_positional_indices):
    neighbor_spectrogram = spectrograms[neighbor_pos_idx]
    # Get the original index to look up the bird ID in the DataFrame
    neighbor_original_index = test_df.index[neighbor_pos_idx]
    neighbor_bird_id = test_df.loc[neighbor_original_index, 'bird_id']
    
    librosa.display.specshow(neighbor_spectrogram, ax=axes[i+1], x_axis='time', y_axis='mel')
    axes[i+1].set_title(f"Neighbor {i+1}\nID: {neighbor_bird_id}")
    if neighbor_bird_id != query_bird_id:
        axes[i+1].title.set_color('red')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()