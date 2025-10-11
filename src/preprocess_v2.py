# src/preprocess_v2.py
import os
import glob
import pandas as pd
import librosa
import numpy as np
from scipy.signal import medfilt
from tqdm import tqdm

# --- 1. CONFIGURATION ---
INPUT_DATA_DIR = os.path.join('data', '11905533')
OUTPUT_DIR = os.path.join('data', 'processed_v2')
OUTPUT_CSV = os.path.join('data', 'dataset_v2.csv')
SAMPLING_RATE = 22050

# --- 2. PREPROCESSING FUNCTIONS ---

def adaptive_segment(y, sr, top_db=15, median_filter_ms=6):
    """Segments audio based on energy."""
    # Apply median filter to the envelope to suppress spikes
    hop_length = int(sr * 0.01) # 10ms hop
    envelope = librosa.feature.rms(y=y, hop_length=hop_length)
    filter_len = int((median_filter_ms / 1000) * (sr / hop_length))
    if filter_len % 2 == 0: filter_len += 1 # must be odd
    envelope_filtered = medfilt(envelope[0], kernel_size=filter_len)
    
    # Find the peak and set the trimming threshold
    peak_db = np.max(librosa.amplitude_to_db(envelope_filtered))
    threshold = peak_db - top_db
    
    # Get intervals below the threshold
    non_silent_intervals = librosa.effects.split(y, top_db=threshold, frame_length=hop_length*4, hop_length=hop_length)
    if len(non_silent_intervals) > 0:
        # Return the longest non-silent segment
        longest_interval = max(non_silent_intervals, key=lambda interval: interval[1] - interval[0])
        return y[longest_interval[0]:longest_interval[1]]
    return y # Return original if no silence is detected

def create_dual_spectrograms(y, sr):
    """Creates a linear and a mel spectrogram."""
    # Linear spectrogram for chips
    spec_linear = librosa.stft(y, n_fft=1024, hop_length=256)
    spec_linear_db = librosa.amplitude_to_db(np.abs(spec_linear), ref=np.max)
    
    # Mel spectrogram for general features
    spec_mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=512, n_mels=128)
    spec_mel_db = librosa.power_to_db(spec_mel, ref=np.max)
    
    return spec_linear_db, spec_mel_db

def apply_vad_mask(spec):
    """Applies a soft Voice Activity Detection (VAD) mask."""
    spec_copy = spec.copy()
    spectral_centroid = librosa.feature.spectral_centroid(S=librosa.db_to_power(spec))[0]
    spectral_rolloff = librosa.feature.spectral_rolloff(S=librosa.db_to_power(spec))[0]
    
    # Identify noise frames
    noise_frames = (spectral_centroid < 1000) & (spectral_rolloff < 2000)
    
    # Zero out the noise frames
    spec_copy[:, noise_frames] = spec.min() # Set to minimum dB value (silence)
    return spec_copy

# --- 3. MAIN PROCESSING LOOP ---
if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    all_files = glob.glob(os.path.join(INPUT_DATA_DIR, '**', '*.wav'), recursive=True)
    processed_data = []
    
    print(f"Starting preprocessing for {len(all_files)} files...")
    for f_path in tqdm(all_files):
        try:
            bird_id = os.path.basename(f_path).split('_')[0]
            
            y, sr = librosa.load(f_path, sr=SAMPLING_RATE)
            
            # 1. Adaptive Segmentation
            y_segmented = adaptive_segment(y, sr)
            if len(y_segmented) < 1024: continue # Skip if too short
            
            # 2. Dual Spectrograms
            spec_lin, spec_mel = create_dual_spectrograms(y_segmented, sr)
            
            # 3. VAD Masking
            spec_lin = apply_vad_mask(spec_lin)
            spec_mel = apply_vad_mask(spec_mel)
            
            # Save the processed data
            output_filename = os.path.basename(f_path).replace('.wav', '.npz')
            output_path = os.path.join(OUTPUT_DIR, output_filename)
            np.savez_compressed(output_path, linear=spec_lin, mel=spec_mel)
            
            processed_data.append({'bird_id': bird_id, 'file_path': output_path})
            
        except Exception as e:
            print(f"Skipping {f_path} due to error: {e}")
            
    # Save the new dataset CSV
    df = pd.DataFrame(processed_data)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nPreprocessing complete. {len(df)} files processed and saved.")
    print(f"New dataset manifest saved to {OUTPUT_CSV}")