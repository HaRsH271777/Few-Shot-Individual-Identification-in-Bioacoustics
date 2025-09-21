# src/dataset.py
import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd

def spec_augment(spectrogram, time_masking_param=30, freq_masking_param=30):
    """Applies Time and Frequency masking to a spectrogram."""
    spec_copy = spectrogram.copy()
    num_mel_channels, num_time_steps = spec_copy.shape

    # Frequency Masking
    f_zero = int(np.random.uniform(0, num_mel_channels - freq_masking_param))
    spec_copy[f_zero:f_zero + freq_masking_param, :] = 0

    # Time Masking
    t_zero = int(np.random.uniform(0, num_time_steps - time_masking_param))
    spec_copy[:, t_zero:t_zero + time_masking_param] = 0

    return spec_copy

def add_noise(spectrogram, noise_factor=0.02):
    """Adds random noise to a spectrogram."""
    noise = np.random.randn(*spectrogram.shape)
    augmented_spectrogram = spectrogram + noise * noise_factor
    return augmented_spectrogram


class TripletSpectrogramDataset(Dataset):
    def __init__(self, dataframe, is_train=False):
        self.df = dataframe
        self.is_train = is_train # Flag to control augmentation
        self.labels = self.df['label'].values
        self.spectrograms = self.df['spectrogram_padded'].values
        
        # Create a dictionary to easily find indices for each label
        self.label_to_indices = {label: np.where(self.labels == label)[0]
                                 for label in np.unique(self.labels)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        # Get anchor sample
        anchor_spec = self.spectrograms[index]
        anchor_label = self.labels[index]

        # Get a positive sample
        positive_indices = self.label_to_indices[anchor_label]
        positive_index = np.random.choice(positive_indices)
        positive_spec = self.spectrograms[positive_index]

        # Get a negative sample
        negative_label = np.random.choice(list(set(self.label_to_indices.keys()) - {anchor_label}))
        negative_indices = self.label_to_indices[negative_label]
        negative_index = np.random.choice(negative_indices)
        negative_spec = self.spectrograms[negative_index]

        # --- APPLY AUGMENTATION ONLY TO TRAINING DATA ---
        if self.is_train:
            # Apply augmentations with a 50% probability
            if np.random.rand() < 0.5:
                anchor_spec = spec_augment(anchor_spec)
            if np.random.rand() < 0.5:
                positive_spec = add_noise(positive_spec)
            if np.random.rand() < 0.5:
                negative_spec = spec_augment(negative_spec)

        # Add a channel dimension and convert to torch tensors
        anchor_tensor = torch.from_numpy(anchor_spec).unsqueeze(0).float()
        positive_tensor = torch.from_numpy(positive_spec).unsqueeze(0).float()
        negative_tensor = torch.from_numpy(negative_spec).unsqueeze(0).float()

        return anchor_tensor, positive_tensor, negative_tensor