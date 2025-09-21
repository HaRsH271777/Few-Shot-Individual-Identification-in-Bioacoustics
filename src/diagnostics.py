# src/diagnostics.py
import torch
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from model import EmbeddingNet
from sklearn.manifold import TSNE

# --- 1. CONFIGURATION ---
MODEL_PATH = os.path.join('models', 'embedding_net_best_tuned.pth')
TEST_DATA_PATH = os.path.join('data', 'test_dataset.pkl')
CLASSES_PATH = os.path.join('data', 'label_encoder_classes.npy')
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
le_classes = np.load(CLASSES_PATH, allow_pickle=True)

# --- 3. GENERATE EMBEDDINGS FOR THE TEST SET ---
print("Generating embeddings for the test set...")
test_embeddings = []
with torch.no_grad():
    for spec in X_test:
        spec_tensor = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0).float().to(device)
        embedding = model(spec_tensor)
        test_embeddings.append(embedding.cpu().numpy().flatten())
test_embeddings = np.array(test_embeddings)

# --- 4. APPLY T-SNE ---
print("Running t-SNE... (this can take a minute)")
# THE ONLY CHANGE IS HERE: n_iter is now max_iter
tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42)
embeddings_2d = tsne.fit_transform(test_embeddings)

# --- 5. PLOT THE RESULTS ---
print("Plotting results...")
plot_df = pd.DataFrame({
    'tsne_1': embeddings_2d[:, 0],
    'tsne_2': embeddings_2d[:, 1],
    'bird_id': [le_classes[label] for label in y_test]
})

plt.figure(figsize=(16, 10))
sns.scatterplot(
    x="tsne_1", y="tsne_2",
    hue="bird_id",
    palette=sns.color_palette("hsv", n_colors=len(le_classes)),
    data=plot_df,
    legend="full",
    alpha=0.8
)
plt.title('t-SNE Visualization of Test Set Embeddings')
plt.xlabel('t-SNE Dimension 1')
plt.ylabel('t-SNE Dimension 2')
plt.legend(title='Bird ID', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()