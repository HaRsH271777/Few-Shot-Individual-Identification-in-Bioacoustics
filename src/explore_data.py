import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import os

# --- 1. SET THE FILE PATH ---
# This relative path works because we will run the script from the root folder 
# 'ML - Zebra Finches'.
file_path = os.path.join('data', '11905533', 'AdultVocalizations', 'BlaBla0506_110302-DC-01.wav')

# --- 2. LOAD AND VISUALIZE THE AUDIO ---
try:
    print(f"Loading audio file: {file_path}")
    
    # Load the audio time series (y) and sampling rate (sr)
    y, sr = librosa.load(file_path)

    # Compute the Mel Spectrogram
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)

    # Create the plot
    plt.figure(figsize=(12, 5))
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel')
    
    plt.colorbar(format='%+2.0f dB')
    plt.title(f'Mel Spectrogram\nFile: {os.path.basename(file_path)}')
    plt.tight_layout()
    plt.show()

except Exception as e:
    print(f"An error occurred: {e}")