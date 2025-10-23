# src/champion_model.py
"""
Champion model architecture - the older single-branch model that achieved best performance.
This recreates the architecture that matches embedding_net_best.pth
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ChampionEmbeddingNet(nn.Module):
    """
    The champion model architecture - single branch CNN with good performance.
    This matches the structure found in embedding_net_best.pth
    """
    def __init__(self, embedding_dim=64):
        super(ChampionEmbeddingNet, self).__init__()
        
        # Single branch convolutional layers (as found in the champion model)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Pooling layers
        self.pool = nn.MaxPool2d(2, 2)
        
        # Fully connected layers (matching the saved model dimensions)
        self.fc1 = nn.Linear(32768, 256)  # Input matches the champion model
        self.fc2 = nn.Linear(256, embedding_dim)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x_freq, x_time=None):
        """
        Forward pass. For compatibility with dual-input interface, 
        we'll use the frequency spectrogram and ignore time spectrogram.
        """
        # Use frequency spectrogram (ignore time input for this architecture)
        x = x_freq
        
        # Convolutional layers with pooling
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        
        # Flatten for fully connected layers
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        embedding = self.fc2(x)
        
        return embedding  # Single output (no chip classifier)

def load_champion_model(model_path, embedding_dim=64, device='cpu'):
    """
    Load the champion model with proper architecture matching.
    """
    model = ChampionEmbeddingNet(embedding_dim=embedding_dim)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    return model