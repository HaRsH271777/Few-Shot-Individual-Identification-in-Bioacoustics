# src/debug_dataset.py
"""Debug script to test dataset loading and check tensor shapes"""
import torch
import pandas as pd
import os
import glob
from dataset import generate_spectrograms
import numpy as np

def debug_dataset():
    """Debug the dataset loading and spectrogram generation."""
    
    DATASET_PATH = os.path.join('..', 'data', 'MyCatDetection', 'dataset')
    
    print("🔍 DEBUGGING DATASET AND SPECTROGRAMS")
    print("="*60)
    
    # Load files
    filepaths = glob.glob(os.path.join(DATASET_PATH, '*.wav'))
    
    # Extract cat IDs
    individual_ids = []
    for filepath in filepaths:
        filename = os.path.basename(filepath)
        parts = filename.split('_')
        if len(parts) >= 2:
            individual_ids.append(parts[1])
        else:
            individual_ids.append('UNKNOWN')
    
    df = pd.DataFrame({'file_path': filepaths, 'cat_id': individual_ids})
    print(f"Found {len(df)} files from {len(df['cat_id'].unique())} cats")
    
    # Test first few files
    print("\n🧪 Testing spectrogram generation on sample files:")
    
    for i in range(min(10, len(df))):
        filepath = df.iloc[i]['file_path']
        cat_id = df.iloc[i]['cat_id']
        filename = os.path.basename(filepath)
        
        try:
            freq, time = generate_spectrograms(filepath)
            print(f"✅ {filename} (Cat: {cat_id}) -> Freq: {freq.shape}, Time: {time.shape}")
            
            # Check if shapes are consistent
            if freq.shape != (128, 130):
                print(f"   ⚠️  Freq shape inconsistent: {freq.shape} != (128, 130)")
            if time.shape != (64, 259):
                print(f"   ⚠️  Time shape inconsistent: {time.shape} != (64, 259)")
                
        except Exception as e:
            print(f"❌ {filename} (Cat: {cat_id}) -> Error: {e}")
    
    # Test tensor creation
    print("\n🔧 Testing tensor creation and batching:")
    
    test_files = df.head(3)
    tensors = []
    
    for idx, row in test_files.iterrows():
        try:
            freq, time = generate_spectrograms(row['file_path'])
            
            # Pad/crop to consistent size
            freq = ensure_shape(freq, (128, 130))
            time = ensure_shape(time, (64, 259))
            
            freq_tensor = torch.from_numpy(freq).unsqueeze(0).float()
            time_tensor = torch.from_numpy(time).unsqueeze(0).float()
            
            tensors.append((freq_tensor, time_tensor))
            print(f"✅ Tensor {len(tensors)}: Freq {freq_tensor.shape}, Time {time_tensor.shape}")
            
        except Exception as e:
            print(f"❌ Tensor creation failed: {e}")
    
    # Test batch creation
    if len(tensors) >= 3:
        print("\n📦 Testing batch creation:")
        try:
            # Stack tensors
            freq_batch = torch.stack([t[0] for t in tensors])
            time_batch = torch.stack([t[1] for t in tensors])
            
            print(f"✅ Batch created: Freq {freq_batch.shape}, Time {time_batch.shape}")
            
        except Exception as e:
            print(f"❌ Batch creation failed: {e}")

def ensure_shape(arr, target_shape):
    """Ensure array has exact target shape through cropping/padding."""
    current_shape = arr.shape
    result = arr.copy()
    
    for dim, (current, target) in enumerate(zip(current_shape, target_shape)):
        if current > target:
            # Crop
            if dim == 0:
                result = result[:target, :]
            else:
                result = result[:, :target]
        elif current < target:
            # Pad
            pad_width = [(0, 0)] * len(target_shape)
            pad_width[dim] = (0, target - current)
            result = np.pad(result, pad_width, mode='constant', constant_values=0)
    
    return result

if __name__ == "__main__":
    debug_dataset()