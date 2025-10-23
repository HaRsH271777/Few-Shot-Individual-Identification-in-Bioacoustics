# src/simple_find_my_cat.py
"""
Simple practical "Find My Cat" implementation.
Usage: python simple_find_my_cat.py --target_cat ANI01 --threshold 0.98
"""
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import os
import argparse
from model import DualInputNet
from dataset import generate_spectrograms
from tqdm import tqdm
import glob

def find_my_cat(target_cat_id, similarity_threshold=0.98, num_enroll=3):
    """
    Find instances of a specific cat in a mixed dataset.
    
    Args:
        target_cat_id: ID of the target cat to find
        similarity_threshold: Cosine similarity threshold for detection
        num_enroll: Number of files to use for enrollment
    """
    
    # Configuration
    MODEL_PATH = os.path.join('models', 'embedding_net_final.pth')
    DATASET_PATH = os.path.join('data', 'MyCatDetection', 'dataset')
    EMBEDDING_DIM = 64
    
    print(f"🐱 FINDING CAT: {target_cat_id}")
    print(f"📊 Similarity threshold: {similarity_threshold}")
    print("="*50)
    
    # Load model
    print("Loading zebra finch model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualInputNet(embedding_dim=EMBEDDING_DIM)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    # Load data
    filepaths = glob.glob(os.path.join(DATASET_PATH, '*.wav'))
    individual_ids = [os.path.basename(p).split('_')[1] for p in filepaths]
    df = pd.DataFrame({'file_path': filepaths, 'cat_id': individual_ids})
    
    # Check if target cat exists
    if target_cat_id not in df['cat_id'].values:
        available_cats = sorted(df['cat_id'].unique())
        print(f"❌ Cat '{target_cat_id}' not found!")
        print(f"Available cats: {available_cats}")
        return
    
    target_files = df[df['cat_id'] == target_cat_id]
    other_files = df[df['cat_id'] != target_cat_id]
    
    print(f"Found {len(target_files)} files of target cat {target_cat_id}")
    print(f"Found {len(other_files)} files of other cats")
    
    # Enrollment phase
    print(f"\n📝 ENROLLMENT (using {num_enroll} files)")
    enroll_files = target_files.sample(n=min(num_enroll, len(target_files)), random_state=42)
    
    enrollment_embeddings = []
    with torch.no_grad():
        for _, row in tqdm(enroll_files.iterrows(), desc="Enrolling", total=len(enroll_files)):
            s_db_freq, s_db_time = generate_spectrograms(row['file_path'])
            sf_tensor = torch.from_numpy(s_db_freq).unsqueeze(0).unsqueeze(0).float().to(device)
            st_tensor = torch.from_numpy(s_db_time).unsqueeze(0).unsqueeze(0).float().to(device)
            
            embedding, _ = model(sf_tensor, st_tensor)
            enrollment_embeddings.append(embedding.cpu().numpy().flatten())
    
    # Create master voiceprint
    master_voiceprint = np.mean(enrollment_embeddings, axis=0)
    master_voiceprint_tensor = torch.from_numpy(master_voiceprint).unsqueeze(0)
    
    print("✅ Master voiceprint created")
    
    # Search phase
    remaining_target = target_files.drop(enroll_files.index)
    search_files = pd.concat([remaining_target, other_files.sample(n=20, random_state=42)])  # Sample for demo
    search_files = search_files.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle
    
    print(f"\n🔍 SEARCHING ({len(search_files)} files)")
    
    detections = []
    with torch.no_grad():
        for idx, row in tqdm(search_files.iterrows(), desc="Searching", total=len(search_files)):
            s_db_freq, s_db_time = generate_spectrograms(row['file_path'])
            sf_tensor = torch.from_numpy(s_db_freq).unsqueeze(0).unsqueeze(0).float().to(device)
            st_tensor = torch.from_numpy(s_db_time).unsqueeze(0).unsqueeze(0).float().to(device)
            
            embedding, _ = model(sf_tensor, st_tensor)
            similarity = F.cosine_similarity(embedding.cpu(), master_voiceprint_tensor).item()
            
            is_target = row['cat_id'] == target_cat_id
            detected = similarity > similarity_threshold
            
            detections.append({
                'filename': os.path.basename(row['file_path']),
                'actual_cat': row['cat_id'],
                'similarity': similarity,
                'detected': detected,
                'correct': detected == is_target
            })
    
    # Results
    print(f"\n📊 RESULTS")
    print("="*50)
    
    true_positives = sum(d['detected'] and d['actual_cat'] == target_cat_id for d in detections)
    false_positives = sum(d['detected'] and d['actual_cat'] != target_cat_id for d in detections)
    false_negatives = sum(not d['detected'] and d['actual_cat'] == target_cat_id for d in detections)
    true_negatives = sum(not d['detected'] and d['actual_cat'] != target_cat_id for d in detections)
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    
    print(f"✅ Correct detections: {true_positives}/{true_positives + false_negatives} ({recall:.1%})")
    print(f"❌ False alarms: {false_positives}")
    print(f"🎯 Precision: {precision:.1%}")
    print(f"📈 Recall: {recall:.1%}")
    
    # Show some example detections
    print(f"\n🔍 DETECTION EXAMPLES:")
    detected_files = [d for d in detections if d['detected']][:5]
    for d in detected_files:
        status = "✅" if d['correct'] else "❌"
        print(f"{status} {d['filename']}: {d['actual_cat']} (sim: {d['similarity']:.3f})")
    
    if precision < 0.3:
        print(f"\n⚠️  LOW PRECISION: Consider increasing threshold to {similarity_threshold + 0.01:.3f}")
    if recall < 0.7:
        print(f"\n⚠️  LOW RECALL: Consider decreasing threshold to {similarity_threshold - 0.01:.3f}")
    
    print(f"\n💡 TIP: Experiment with different thresholds between 0.97-0.99 for better results")

def main():
    parser = argparse.ArgumentParser(description='Find My Cat using zebra finch model')
    parser.add_argument('--target_cat', default='ANI01', help='Target cat ID to find')
    parser.add_argument('--threshold', type=float, default=0.98, help='Similarity threshold')
    parser.add_argument('--enroll', type=int, default=3, help='Number of enrollment files')
    
    args = parser.parse_args()
    find_my_cat(args.target_cat, args.threshold, args.enroll)

if __name__ == "__main__":
    main()