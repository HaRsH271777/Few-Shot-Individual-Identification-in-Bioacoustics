# src/enhanced_find_my_cat.py
"""
Enhanced "Find My Cat" implementation with better analysis and recommendations.
This script demonstrates the strengths and limitations of using a cross-species model.
"""
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import os
from model import DualInputNet
from dataset import generate_spectrograms
from sklearn.metrics import classification_report
from tqdm import tqdm
import glob
import random

# --- 1. CONFIGURATION ---
MODEL_PATH = os.path.join('models', 'embedding_net_final.pth')
EMBEDDING_DIM = 64
DATASET_PATH = os.path.join('data', 'MyCatDetection', 'dataset')
NUM_ENROLL_SAMPLES = 5
ENROLLED_CAT_ID = 'ANI01'  # Our target cat

def analyze_cross_species_performance():
    """Comprehensive analysis of cross-species model performance on cat data."""
    print("="*70)
    print("ENHANCED 'FIND MY CAT' ANALYSIS")
    print("Testing zebra finch model on cat vocalizations")
    print("="*70)
    
    # Load model
    print("\nLoading zebra finch model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualInputNet(embedding_dim=EMBEDDING_DIM)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    # Load data
    print(f"\nLoading cat dataset from: {DATASET_PATH}")
    filepaths = glob.glob(os.path.join(DATASET_PATH, '*.wav'))
    individual_ids = [os.path.basename(p).split('_')[1] for p in filepaths]
    df = pd.DataFrame({'file_path': filepaths, 'cat_id': individual_ids})
    
    unique_cats = df['cat_id'].unique()
    print(f"Found {len(unique_cats)} cats with {len(filepaths)} total vocalizations")
    
    # Sample a subset for analysis (to save time)
    analysis_cats = sorted(unique_cats)[:5]  # Take first 5 cats
    analysis_df = df[df['cat_id'].isin(analysis_cats)]
    
    print(f"\nAnalyzing {len(analysis_cats)} cats: {analysis_cats}")
    
    # Generate embeddings for all analysis files
    print("\nGenerating embeddings...")
    embeddings = []
    labels = []
    
    with torch.no_grad():
        for idx, row in tqdm(analysis_df.iterrows(), total=len(analysis_df), desc="Processing"):
            try:
                s_db_freq, s_db_time = generate_spectrograms(row['file_path'])
                sf_tensor = torch.from_numpy(s_db_freq).unsqueeze(0).unsqueeze(0).float().to(device)
                st_tensor = torch.from_numpy(s_db_time).unsqueeze(0).unsqueeze(0).float().to(device)
                
                embedding, _ = model(sf_tensor, st_tensor)
                embeddings.append(embedding.cpu().numpy().flatten())
                labels.append(row['cat_id'])
            except Exception as e:
                print(f"Failed to process {row['file_path']}: {e}")
    
    embeddings = np.array(embeddings)
    
    # Calculate similarity matrices
    print("\n--- SIMILARITY ANALYSIS ---")
    
    # Within-cat vs between-cat similarities
    within_cat_similarities = []
    between_cat_similarities = []
    
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            sim = np.dot(embeddings[i], embeddings[j]) / (np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j]))
            
            if labels[i] == labels[j]:
                within_cat_similarities.append(sim)
            else:
                between_cat_similarities.append(sim)
    
    print(f"Within-cat similarities: mean={np.mean(within_cat_similarities):.4f} ± {np.std(within_cat_similarities):.4f}")
    print(f"Between-cat similarities: mean={np.mean(between_cat_similarities):.4f} ± {np.std(between_cat_similarities):.4f}")
    print(f"Separation: {np.mean(within_cat_similarities) - np.mean(between_cat_similarities):.4f}")
    
    # Test individual cat recognition
    print(f"\n--- INDIVIDUAL CAT RECOGNITION TEST ---")
    
    results = []
    for target_cat in analysis_cats:
        cat_df = analysis_df[analysis_df['cat_id'] == target_cat]
        other_df = analysis_df[analysis_df['cat_id'] != target_cat]
        
        if len(cat_df) < 2:
            continue
            
        # Split target cat data for enrollment vs testing
        enroll_files = cat_df.sample(n=min(2, len(cat_df)//2), random_state=42)
        test_files = cat_df.drop(enroll_files.index)
        
        # Create enrollment template
        enroll_embeddings = []
        for _, row in enroll_files.iterrows():
            idx = list(analysis_df['file_path']).index(row['file_path'])
            enroll_embeddings.append(embeddings[idx])
        
        template = np.mean(enroll_embeddings, axis=0)
        
        # Test against remaining target cat files and other cats
        test_similarities = []
        test_labels = []
        
        # Test remaining target cat files
        for _, row in test_files.iterrows():
            idx = list(analysis_df['file_path']).index(row['file_path'])
            sim = np.dot(template, embeddings[idx]) / (np.linalg.norm(template) * np.linalg.norm(embeddings[idx]))
            test_similarities.append(sim)
            test_labels.append(1)  # True positive
        
        # Test against other cats (sample to balance)
        other_sample = other_df.sample(n=min(len(test_files) * 3, len(other_df)), random_state=42)
        for _, row in other_sample.iterrows():
            idx = list(analysis_df['file_path']).index(row['file_path'])
            sim = np.dot(template, embeddings[idx]) / (np.linalg.norm(template) * np.linalg.norm(embeddings[idx]))
            test_similarities.append(sim)
            test_labels.append(0)  # False positive
        
        # Find best threshold for this cat
        best_f1 = 0
        best_threshold = 0.5
        
        for threshold in np.arange(0.7, 1.0, 0.01):
            predictions = [1 if s > threshold else 0 for s in test_similarities]
            tp = sum([p == 1 and t == 1 for p, t in zip(predictions, test_labels)])
            fp = sum([p == 1 and t == 0 for p, t in zip(predictions, test_labels)])
            fn = sum([p == 0 and t == 1 for p, t in zip(predictions, test_labels)])
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        results.append({
            'cat': target_cat,
            'f1_score': best_f1,
            'threshold': best_threshold,
            'n_target': len(test_files),
            'n_other': len(other_sample)
        })
        
        print(f"Cat {target_cat}: F1={best_f1:.3f}, Threshold={best_threshold:.3f}")
    
    # Overall assessment
    print(f"\n--- OVERALL ASSESSMENT ---")
    avg_f1 = np.mean([r['f1_score'] for r in results])
    print(f"Average F1 score across cats: {avg_f1:.3f}")
    
    if avg_f1 > 0.5:
        print("✅ GOOD: The zebra finch model shows useful cross-species generalization for cat ID!")
    elif avg_f1 > 0.3:
        print("⚠ MODERATE: Some individual cat recognition is possible, but improvements needed.")
    else:
        print("❌ LIMITED: The model shows minimal individual cat discrimination.")
        
    print(f"\n--- RECOMMENDATIONS ---")
    if avg_f1 < 0.5:
        print("🔧 IMPROVEMENTS TO TRY:")
        print("1. Fine-tune the model on a small cat dataset with triplet loss")
        print("2. Use domain adaptation techniques")
        print("3. Collect more diverse enrollment data per cat")
        print("4. Try different similarity metrics (e.g., Euclidean distance)")
        print("5. Use more sophisticated enrollment (e.g., multiple templates)")
    
    print("\n🔬 SCIENTIFIC INSIGHTS:")
    print("- Cross-species acoustic models can transfer some features")
    print("- Individual recognition across species is challenging")
    print("- Bird-to-mammal transfer shows both promise and limitations")
    
    return results

if __name__ == "__main__":
    results = analyze_cross_species_performance()