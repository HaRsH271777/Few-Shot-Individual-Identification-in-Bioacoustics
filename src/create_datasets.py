import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --- 1. LOAD THE PROCESSED DATA ---
processed_data_path = os.path.join('data', 'processed_adult_vocalizations.pkl')
print(f"Loading processed data from {processed_data_path}...")
df = pd.read_pickle(processed_data_path)

# --- 2. ENCODE THE BIRD ID LABELS ---
# Convert string labels (e.g., 'HPiHPi4748') into integers (e.g., 0, 1, 2...)
print("Encoding labels...")
label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['bird_id'])

# --- 3. SPLIT DATASET BY BIRD ID ---
# This is a critical step. We split based on the birds, not the calls.
# This ensures that a bird in the test set has never been seen during training.
bird_ids = df['bird_id'].unique()
train_ids, test_ids = train_test_split(bird_ids, test_size=0.2, random_state=42)
train_ids, val_ids = train_test_split(train_ids, test_size=0.15, random_state=42) # 0.15 * 0.8 = 0.12

# Create the final dataframes
train_df = df[df['bird_id'].isin(train_ids)]
val_df = df[df['bird_id'].isin(val_ids)]
test_df = df[df['bird_id'].isin(test_ids)]

print("\nDataset split complete:")
print(f"Training samples:   {len(train_df)} ({len(train_ids)} birds)")
print(f"Validation samples: {len(val_df)} ({len(val_ids)} birds)")
print(f"Testing samples:    {len(test_df)} ({len(test_ids)} birds)")

# --- 4. PAD/TRUNCATE SPECTROGRAMS TO A FIXED LENGTH ---
# Neural networks require inputs of the same size. We'll pad shorter calls and
# truncate longer ones to a fixed number of time steps.
FIXED_LENGTH = 128 # This is a reasonable length for many calls

def pad_spectrogram(spectrogram, fixed_length):
    """Pads or truncates a spectrogram to a fixed length."""
    current_length = spectrogram.shape[1]
    if current_length > fixed_length:
        # Truncate if longer
        return spectrogram[:, :fixed_length]
    elif current_length < fixed_length:
        # Pad with the minimum value (silence) if shorter
        pad_width = fixed_length - current_length
        return np.pad(spectrogram, pad_width=((0, 0), (0, pad_width)), mode='constant', constant_values=spectrogram.min())
    else:
        return spectrogram

print("\nPadding/truncating spectrograms to a fixed length...")
train_df['spectrogram_padded'] = train_df['spectrogram'].apply(lambda x: pad_spectrogram(x, FIXED_LENGTH))
val_df['spectrogram_padded'] = val_df['spectrogram'].apply(lambda x: pad_spectrogram(x, FIXED_LENGTH))
test_df['spectrogram_padded'] = test_df['spectrogram'].apply(lambda x: pad_spectrogram(x, FIXED_LENGTH))

# --- 5. SAVE THE FINAL DATASETS ---
# We'll save these final, clean dataframes to be used by the model
output_dir = 'data'
train_df.to_pickle(os.path.join(output_dir, 'train_dataset.pkl'))
val_df.to_pickle(os.path.join(output_dir, 'val_dataset.pkl'))
test_df.to_pickle(os.path.join(output_dir, 'test_dataset.pkl'))
np.save(os.path.join(output_dir, 'label_encoder_classes.npy'), label_encoder.classes_)


print("\nFinal datasets created and saved!")
print(f"Shape of a processed spectrogram: {train_df['spectrogram_padded'].iloc[0].shape}")