# src/dataset.py
import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import librosa
import os

# (All spectrogram generation functions remain the same)
SAMPLING_RATE = 22050; FIXED_LENGTH_SECONDS = 2.94
N_MELS_FREQ = 128; HOP_LENGTH_FREQ = 512; N_FFT_FREQ = 2048
N_MELS_TIME = 64; HOP_LENGTH_TIME = 256; N_FFT_TIME = 1024
def generate_spectrograms(file_path):
    y, sr = librosa.load(file_path, sr=SAMPLING_RATE)
    fixed_length_samples = int(FIXED_LENGTH_SECONDS * sr)
    if len(y) > fixed_length_samples: y = y[:fixed_length_samples]
    else: y = np.pad(y, (0, fixed_length_samples - len(y)), mode='constant')
    s_freq = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS_FREQ, n_fft=N_FFT_FREQ, hop_length=HOP_LENGTH_FREQ)
    s_db_freq = librosa.power_to_db(s_freq, ref=np.max)
    s_time = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS_TIME, n_fft=N_FFT_TIME, hop_length=HOP_LENGTH_TIME)
    s_db_time = librosa.power_to_db(s_time, ref=np.max)
    return s_db_freq, s_db_time

class TripletSpectrogramDataset(Dataset):
    def __init__(self, dataframe, is_train=False):
        self.df = dataframe
        self.is_train = is_train
        self.labels = self.df['label'].values
        self.file_paths = self.df['file_path'].values
        self.label_to_indices = {label: np.where(self.labels == label)[0]
                                 for label in np.unique(self.labels)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        # (Triplet selection logic is the same)
        anchor_path = self.file_paths[index]; anchor_label = self.labels[index]
        positive_indices = self.label_to_indices[anchor_label]; positive_index = np.random.choice(positive_indices)
        positive_path = self.file_paths[positive_index]
        negative_label = np.random.choice(list(set(self.label_to_indices.keys()) - {anchor_label}))
        negative_indices = self.label_to_indices[negative_label]; negative_index = np.random.choice(negative_indices)
        negative_path = self.file_paths[negative_index]

        # Generate spectrograms
        anchor_freq, anchor_time = generate_spectrograms(anchor_path)
        positive_freq, positive_time = generate_spectrograms(positive_path)
        negative_freq, negative_time = generate_spectrograms(negative_path)
        
        # --- NEW: Generate chip label ---
        # 1 if complex call (e.g. Song), 0 if simple call (e.g. DC, Tet)
        def get_chip_label(path):
            filename = os.path.basename(path)
            return 0 if ('-DC-' in filename or '-Tet-' in filename) else 1
            
        anchor_chip_label = get_chip_label(anchor_path)

        return (
            torch.from_numpy(anchor_freq).unsqueeze(0).float(), torch.from_numpy(anchor_time).unsqueeze(0).float(),
            torch.from_numpy(positive_freq).unsqueeze(0).float(), torch.from_numpy(positive_time).unsqueeze(0).float(),
            torch.from_numpy(negative_freq).unsqueeze(0).float(), torch.from_numpy(negative_time).unsqueeze(0).float(),
            torch.LongTensor([anchor_chip_label]) # Return the new label
        )