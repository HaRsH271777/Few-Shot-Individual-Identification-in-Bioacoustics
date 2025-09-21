import os
import glob
import pandas as pd
import librosa
import numpy as np
from tqdm import tqdm

# --- 1. DEFINE PATHS AND PARAMETERS ---
# Path to the directory containing the Adult and Chick vocalization folders
base_data_path = os.path.join('data', '11905533')
# We'll focus on the adult vocalizations for now
adult_vocal_path = os.path.join(base_data_path, 'AdultVocalizations')

# Audio processing parameters
SAMPLING_RATE = 22050 # Standard for many audio tasks
N_MELS = 128          # Number of Mel bands
FMAX = SAMPLING_RATE / 2 # Max frequency

# --- 2. FUNCTION TO PROCESS A SINGLE FILE ---
def process_file(file_path):
    """Loads an audio file, creates a mel spectrogram, and extracts the bird ID."""
    try:
        # Extract the bird ID from the filename (e.g., 'BlaBla0506')
        filename = os.path.basename(file_path)
        bird_id = filename.split('_')[0]

        # Load audio and create spectrogram
        y, sr = librosa.load(file_path, sr=SAMPLING_RATE)
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS, fmax=FMAX)
        S_db = librosa.power_to_db(S, ref=np.max)
        
        return {
            "bird_id": bird_id,
            "spectrogram": S_db,
            "file_path": file_path
        }
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# --- 3. PROCESS ALL FILES IN THE DIRECTORY ---
# Find all .wav files in the adult vocalizations folder
wav_files = glob.glob(os.path.join(adult_vocal_path, '*.wav'))

print(f"Found {len(wav_files)} .wav files to process in {adult_vocal_path}.")

# Loop through all files with a progress bar
all_data = [process_file(f) for f in tqdm(wav_files)]
# Filter out any files that failed to process
all_data = [item for item in all_data if item is not None]

# --- 4. CREATE A PANDAS DATAFRAME ---
# This table is our final, structured dataset
dataset_df = pd.DataFrame(all_data)

print("\n--- Dataset processing complete! ---")
print("\nFirst 5 rows of the new DataFrame:")
print(dataset_df.head())

print("\nNumber of calls per individual bird (top 10):")
print(dataset_df['bird_id'].value_counts().head(10))

# Optional: Save the processed data to a file so we don't have to re-run this
output_path = os.path.join('data', 'processed_adult_vocalizations.pkl')
dataset_df.to_pickle(output_path)
print(f"\nProcessed dataset saved to: {output_path}")