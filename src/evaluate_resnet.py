# src/evaluate_resnet.py
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from tqdm import tqdm

# --- 1. MODEL DEFINITION ---
# This must be the same architecture as used in the training script
class PositiveControlNet(nn.Module):
    def __init__(self, embedding_dim=64):
        super(PositiveControlNet, self).__init__()
        self.backbone = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', pretrained=False) # Load architecture, not weights
        n_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(n_features, embedding_dim)

    def forward(self, x):
        return self.backbone(x)

# --- 2. EVALUATION FUNCTION ---
def evaluate_model(model_path, test_df, device):
    print(f"\n--- Evaluating model: {os.path.basename(model_path)} ---")
    
    # Load model
    model = PositiveControlNet(embedding_dim=64)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    # Prepare data
    X_test = np.stack(test_df['spectrogram_padded'].values)
    y_test = test_df['label'].values

    # Generate embeddings
    test_embeddings = []
    with torch.no_grad():
        for spec in tqdm(X_test, desc="Generating embeddings"):
            # Repeat single channel to create 3-channel input for ResNet
            spec_3_channel = np.repeat(spec[np.newaxis, :, :], 3, axis=0)
            spec_tensor = torch.from_numpy(spec_3_channel).unsqueeze(0).float().to(device)
            embedding = model(spec_tensor)
            test_embeddings.append(embedding.cpu().numpy().flatten())
    test_embeddings = np.array(test_embeddings)

    # Evaluate with k-NN
    print("Evaluating with k-NN...")
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(test_embeddings, y_test)
    y_pred = knn.predict(test_embeddings)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"--> Accuracy: {accuracy * 100:.2f}%")
    return accuracy

# --- 3. MAIN SCRIPT ---
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    test_df = pd.read_pickle(os.path.join('data', 'test_dataset.pkl'))
    
    # Paths to the two models we just trained
    frozen_model_path = os.path.join('models', 'resnet50_frozen.pth')
    finetuned_model_path = os.path.join('models', 'resnet50_finetuned.pth')
    
    # Evaluate both models
    acc_frozen = evaluate_model(frozen_model_path, test_df, device)
    acc_finetuned = evaluate_model(finetuned_model_path, test_df, device)
    
    print("\n--- POSITIVE CONTROL RESULTS ---")
    print(f"Frozen Backbone Accuracy:   {acc_frozen * 100:.2f}%")
    print(f"Fine-Tuned Backbone Accuracy: {acc_finetuned * 100:.2f}%")
    print("--------------------------------")