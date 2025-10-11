# src/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DualInputNet(nn.Module):
    def __init__(self, embedding_dim=64):
        super(DualInputNet, self).__init__()
        # (The convolutional branches are the same as before)
        self.conv1_freq = nn.Conv2d(1, 32, kernel_size=(7, 3), padding=(3, 1)); self.pool1_freq = nn.MaxPool2d(2, 2)
        self.conv2_freq = nn.Conv2d(32, 64, kernel_size=(5, 3), padding=(2, 1)); self.pool2_freq = nn.MaxPool2d(2, 2)
        self.conv1_time = nn.Conv2d(1, 32, kernel_size=(3, 7), padding=(1, 3)); self.pool1_time = nn.MaxPool2d(2, 2)
        self.conv2_time = nn.Conv2d(32, 64, kernel_size=(3, 5), padding=(1, 2)); self.pool2_time = nn.MaxPool2d(2, 2)
        
        self.fc1 = nn.Linear(128000, 512)
        self.fc2 = nn.Linear(512, embedding_dim)
        
        # --- NEW: Auxiliary head for chip classification ---
        self.chip_classifier_head = nn.Sequential(
            nn.Linear(512, 64),
            nn.ReLU(),
            nn.Linear(64, 2) # 2 classes: 0 (chip) and 1 (other)
        )

    def forward(self, x_freq, x_time):
        out_freq = self.pool1_freq(F.relu(self.conv1_freq(x_freq)))
        out_freq = self.pool2_freq(F.relu(self.conv2_freq(out_freq)))
        out_freq = out_freq.view(out_freq.size(0), -1)

        out_time = self.pool1_time(F.relu(self.conv1_time(x_time)))
        out_time = self.pool2_time(F.relu(self.conv2_time(out_time)))
        out_time = out_time.view(out_time.size(0), -1)
        
        combined = torch.cat((out_freq, out_time), dim=1)
        
        features = F.relu(self.fc1(combined))
        embedding = self.fc2(features)
        
        # --- NEW: Get output from the auxiliary head ---
        chip_logits = self.chip_classifier_head(features)
        
        return embedding, chip_logits # Return both outputs

class EmbeddingNet(nn.Module):
    """Original EmbeddingNet class for backward compatibility"""
    def __init__(self, embedding_dim=64):
        super(EmbeddingNet, self).__init__()
        
        # Branch 1: Optimized for Frequency Resolution
        self.conv1_freq = nn.Conv2d(1, 32, kernel_size=(7, 3), padding=(3, 1))
        self.pool1_freq = nn.MaxPool2d(2, 2)
        self.conv2_freq = nn.Conv2d(32, 64, kernel_size=(5, 3), padding=(2, 1))
        self.pool2_freq = nn.MaxPool2d(2, 2)

        # Branch 2: Optimized for Time Resolution
        self.conv1_time = nn.Conv2d(1, 32, kernel_size=(3, 7), padding=(1, 3))
        self.pool1_time = nn.MaxPool2d(2, 2)
        self.conv2_time = nn.Conv2d(32, 64, kernel_size=(3, 5), padding=(1, 2))
        self.pool2_time = nn.MaxPool2d(2, 2)
        
        # Combined layers
        # The actual flattened size after convolutions and pooling is 128000.
        # We correct the input size for the linear layer here.
        self.fc1 = nn.Linear(128000, 512)
        self.fc2 = nn.Linear(512, embedding_dim)

    def forward(self, x_freq, x_time):
        # Process through frequency branch
        out_freq = self.pool1_freq(F.relu(self.conv1_freq(x_freq)))
        out_freq = self.pool2_freq(F.relu(self.conv2_freq(out_freq)))
        out_freq = out_freq.view(out_freq.size(0), -1) # Flatten

        # Process through time branch
        out_time = self.pool1_time(F.relu(self.conv1_time(x_time)))
        out_time = self.pool2_time(F.relu(self.conv2_time(out_time)))
        out_time = out_time.view(out_time.size(0), -1) # Flatten
        
        # Concatenate the outputs of the two branches
        combined = torch.cat((out_freq, out_time), dim=1)
        
        # Final embedding layers
        combined = F.relu(self.fc1(combined))
        embedding = self.fc2(combined)
        
        return embedding