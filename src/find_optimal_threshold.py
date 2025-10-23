# src/find_optimal_threshold.py
"""
Find the optimal threshold for cat identification by testing various thresholds.
"""
import torch
import numpy as np
import os
import glob
import pandas as pd
import random
from model import DualInputNet
from dataset import generate_spectrograms

def find_optimal_threshold():
    """Find the best threshold for cat identification."""
    
    print("🎯 FINDING OPTIMAL THRESHOLD FOR CAT IDENTIFICATION")
    print("="*60)
    
    # Load enhanced model
    model_path = os.path.join('models', 'embedding_net_champion_cats_enhanced.pth')
    if not os.path.exists(model_path):
        print("❌ Enhanced model not found!")
        return
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = DualInputNet(embedding_dim=64)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    # Load dataset
    dataset_path = os.path.join('data', 'MyCatDetection', 'dataset')
    filepaths = glob.glob(os.path.join(dataset_path, '*.wav'))
    individual_ids = [os.path.basename(p).split('_')[1] for p in filepaths]
    df = pd.DataFrame({'file_path': filepaths, 'cat_id': individual_ids})
    
    # Filter cats with sufficient files
    min_files_per_cat = 8
    cat_counts = df['cat_id'].value_counts()
    valid_cats = cat_counts[cat_counts >= min_files_per_cat].index
    df_filtered = df[df['cat_id'].isin(valid_cats)]
    
    print(f"Using {len(valid_cats)} cats with ≥{min_files_per_cat} files each")
    
    # Create enrollments
    print("Creating enrollments...")
    cat_voiceprints = {}
    
    with torch.no_grad():
        for cat_id in valid_cats:
            cat_files = df_filtered[df_filtered['cat_id'] == cat_id]['file_path'].tolist()
            n_enroll = min(max(3, len(cat_files) // 3), 8)
            enroll_files = random.sample(cat_files, n_enroll)
            
            embeddings = []
            for filepath in enroll_files:
                try:
                    freq, time = generate_spectrograms(filepath)
                    freq_tensor = torch.from_numpy(freq).unsqueeze(0).unsqueeze(0).float().to(device)
                    time_tensor = torch.from_numpy(time).unsqueeze(0).unsqueeze(0).float().to(device)
                    
                    embedding, _ = model(freq_tensor, time_tensor)
                    embeddings.append(embedding.cpu().numpy().flatten())
                except:
                    continue
            
            if embeddings:
                cat_voiceprints[cat_id] = np.mean(embeddings, axis=0)
    
    print(f"Enrolled {len(cat_voiceprints)} cats")
    
    # Collect similarity data
    print("\\nCollecting similarity data...")
    within_cat_similarities = []
    between_cat_similarities = []
    
    # Sample test files
    test_files = []
    for cat_id in valid_cats:
        cat_files = df_filtered[df_filtered['cat_id'] == cat_id]['file_path'].tolist()
        # Use files not in enrollment
        remaining = [f for f in cat_files if f not in random.sample(cat_files, min(8, len(cat_files)//3))]
        if remaining:
            test_files.extend([(f, cat_id) for f in random.sample(remaining, min(3, len(remaining)))])
    
    print(f"Testing on {len(test_files)} files...")
    
    with torch.no_grad():
        for test_file, true_cat in test_files[:50]:  # Limit to 50 for speed
            try:
                # Generate embedding for test file
                freq, time = generate_spectrograms(test_file)
                freq_tensor = torch.from_numpy(freq).unsqueeze(0).unsqueeze(0).float().to(device)
                time_tensor = torch.from_numpy(time).unsqueeze(0).unsqueeze(0).float().to(device)
                
                embedding, _ = model(freq_tensor, time_tensor)
                test_embedding = embedding.cpu().numpy().flatten()
                
                # Compare against all voiceprints
                for cat_id, voiceprint in cat_voiceprints.items():
                    similarity = np.dot(test_embedding, voiceprint) / (
                        np.linalg.norm(test_embedding) * np.linalg.norm(voiceprint)
                    )
                    
                    if cat_id == true_cat:
                        within_cat_similarities.append(similarity)
                    else:
                        between_cat_similarities.append(similarity)
                        
            except Exception as e:
                continue
    
    # Analyze similarities
    print(f"\\n📊 SIMILARITY ANALYSIS:")
    print(f"Within-cat similarities: {len(within_cat_similarities)} samples")
    print(f"  Mean: {np.mean(within_cat_similarities):.4f}")
    print(f"  Std:  {np.std(within_cat_similarities):.4f}")
    print(f"  Min:  {np.min(within_cat_similarities):.4f}")
    print(f"  Max:  {np.max(within_cat_similarities):.4f}")
    
    print(f"\\nBetween-cat similarities: {len(between_cat_similarities)} samples")
    print(f"  Mean: {np.mean(between_cat_similarities):.4f}")
    print(f"  Std:  {np.std(between_cat_similarities):.4f}")
    print(f"  Min:  {np.min(between_cat_similarities):.4f}")
    print(f"  Max:  {np.max(between_cat_similarities):.4f}")
    
    separation = np.mean(within_cat_similarities) - np.mean(between_cat_similarities)
    print(f"\\nSeparation: {separation:.4f}")
    
    # Find optimal threshold
    print(f"\\n🔍 FINDING OPTIMAL THRESHOLD:")
    
    # Test different thresholds
    thresholds = np.arange(0.975, 0.999, 0.001)
    
    best_f1 = 0
    best_threshold = 0.99
    results = []
    
    for threshold in thresholds:
        tp = sum([1 for s in within_cat_similarities if s > threshold])
        fp = sum([1 for s in between_cat_similarities if s > threshold])
        fn = len(within_cat_similarities) - tp
        tn = len(between_cat_similarities) - fp
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        results.append((threshold, precision, recall, f1))
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    # Show top results
    print("Top 10 thresholds:")
    sorted_results = sorted(results, key=lambda x: x[3], reverse=True)[:10]
    
    for threshold, precision, recall, f1 in sorted_results:
        print(f"  {threshold:.3f}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")
    
    print(f"\\n🎯 OPTIMAL THRESHOLD: {best_threshold:.4f}")
    print(f"   Best F1 Score: {best_f1:.3f}")
    
    # Expected accuracy at optimal threshold
    if best_f1 > 0:
        expected_accuracy = (best_f1 * len(within_cat_similarities)) / (len(within_cat_similarities) + len(between_cat_similarities))
        print(f"   Expected Accuracy: ~{expected_accuracy:.1%}")
    
    return best_threshold, best_f1

if __name__ == "__main__":
    optimal_threshold, best_f1 = find_optimal_threshold()
    
    print(f"\\n🚀 RECOMMENDATION:")
    print(f"Use threshold {optimal_threshold:.4f} for best performance")
    print(f"Expected F1 score: {best_f1:.3f}")
    
    if best_f1 > 0.5:
        print("✅ Good separation found - the enhanced model is working well!")
    elif best_f1 > 0.3:
        print("⚠️ Moderate separation - may need more training")
    else:
        print("❌ Poor separation - need significant improvements")