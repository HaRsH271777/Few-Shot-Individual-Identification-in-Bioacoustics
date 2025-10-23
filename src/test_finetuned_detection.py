# src/test_finetuned_detection.py
"""
Test the fine-tuned model on cat detection using dataset files as simulated microphone input.
This validates our model before real-time microphone testing.
"""
import torch
import torch.nn.functional as F
import numpy as np
import os
import glob
import pandas as pd
from model import DualInputNet
from dataset import generate_spectrograms
from tqdm import tqdm
import random

def test_finetuned_cat_detection():
    """Test fine-tuned model performance on cat detection task."""
    
    print("🐱 TESTING FINE-TUNED CAT DETECTION MODEL")
    print("="*60)
    
    # Configuration
    FINETUNED_MODEL_PATH = os.path.join('models', 'embedding_net_champion_cats_finetuned.pth')
    ORIGINAL_MODEL_PATH = os.path.join('models', 'embedding_net_final.pth')
    DATASET_PATH = os.path.join('data', 'MyCatDetection', 'dataset')
    TARGET_CAT = 'BLE01'  # Choose a cat with many files
    NUM_ENROLLMENT = 3
    SIMILARITY_THRESHOLD = 0.95
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load dataset
    filepaths = glob.glob(os.path.join(DATASET_PATH, '*.wav'))
    individual_ids = [os.path.basename(p).split('_')[1] for p in filepaths]
    df = pd.DataFrame({'file_path': filepaths, 'cat_id': individual_ids})
    
    print(f"Dataset: {len(df)} files from {len(df['cat_id'].unique())} cats")
    print(f"Target cat: {TARGET_CAT}")
    
    # Check if target cat exists
    target_files = df[df['cat_id'] == TARGET_CAT]
    if len(target_files) < NUM_ENROLLMENT + 2:
        print(f"❌ Not enough files for cat {TARGET_CAT}")
        return
    
    print(f"Found {len(target_files)} files for target cat {TARGET_CAT}")
    
    def test_model(model_path, model_name):
        """Test a specific model."""
        print(f"\\n--- Testing {model_name} ---")
        
        # Load model
        model = DualInputNet(embedding_dim=64)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.to(device)
        model.eval()
        
        # Create enrollment
        enrollment_files = target_files.sample(n=NUM_ENROLLMENT, random_state=42)
        
        print(f"Enrolling with {NUM_ENROLLMENT} files...")
        enrollment_embeddings = []
        
        with torch.no_grad():
            for _, row in enrollment_files.iterrows():
                freq, time = generate_spectrograms(row['file_path'])
                freq_tensor = torch.from_numpy(freq).unsqueeze(0).unsqueeze(0).float().to(device)
                time_tensor = torch.from_numpy(time).unsqueeze(0).unsqueeze(0).float().to(device)
                
                embedding, _ = model(freq_tensor, time_tensor)
                enrollment_embeddings.append(embedding.cpu().numpy().flatten())
        
        master_voiceprint = np.mean(enrollment_embeddings, axis=0)
        
        # Test on remaining files
        test_target_files = target_files.drop(enrollment_files.index)
        test_other_files = df[df['cat_id'] != TARGET_CAT].sample(n=min(20, len(test_target_files)), random_state=42)
        
        test_files = pd.concat([test_target_files, test_other_files]).sample(frac=1, random_state=42)
        
        print(f"Testing on {len(test_files)} files ({len(test_target_files)} target, {len(test_other_files)} others)")
        
        # Run detection
        detections = []
        similarities = []
        true_labels = []
        
        with torch.no_grad():
            for _, row in tqdm(test_files.iterrows(), total=len(test_files), desc="Testing"):
                freq, time = generate_spectrograms(row['file_path'])
                freq_tensor = torch.from_numpy(freq).unsqueeze(0).unsqueeze(0).float().to(device)
                time_tensor = torch.from_numpy(time).unsqueeze(0).unsqueeze(0).float().to(device)
                
                embedding, _ = model(freq_tensor, time_tensor)
                embedding_np = embedding.cpu().numpy().flatten()
                
                # Calculate similarity
                similarity = np.dot(embedding_np, master_voiceprint) / (
                    np.linalg.norm(embedding_np) * np.linalg.norm(master_voiceprint)
                )
                
                similarities.append(similarity)
                detections.append(1 if similarity > SIMILARITY_THRESHOLD else 0)
                true_labels.append(1 if row['cat_id'] == TARGET_CAT else 0)
        
        # Calculate metrics
        tp = sum([d == 1 and t == 1 for d, t in zip(detections, true_labels)])
        fp = sum([d == 1 and t == 0 for d, t in zip(detections, true_labels)])
        fn = sum([d == 0 and t == 1 for d, t in zip(detections, true_labels)])
        tn = sum([d == 0 and t == 0 for d, t in zip(detections, true_labels)])
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        target_similarities = [s for s, t in zip(similarities, true_labels) if t == 1]
        other_similarities = [s for s, t in zip(similarities, true_labels) if t == 0]
        
        print(f"Results for {model_name}:")
        print(f"  Precision: {precision:.3f} ({tp}/{tp + fp})")
        print(f"  Recall: {recall:.3f} ({tp}/{tp + fn})")
        print(f"  F1 Score: {f1:.3f}")
        print(f"  Target cat similarities: {np.mean(target_similarities):.3f} ± {np.std(target_similarities):.3f}")
        print(f"  Other cats similarities: {np.mean(other_similarities):.3f} ± {np.std(other_similarities):.3f}")
        print(f"  Separation: {np.mean(target_similarities) - np.mean(other_similarities):.4f}")
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'target_sim_mean': np.mean(target_similarities),
            'other_sim_mean': np.mean(other_similarities),
            'separation': np.mean(target_similarities) - np.mean(other_similarities)
        }
    
    # Test both models
    if os.path.exists(ORIGINAL_MODEL_PATH):
        original_results = test_model(ORIGINAL_MODEL_PATH, "Original Champion Model")
    else:
        print("⚠️ Original model not found, skipping comparison")
        original_results = None
    
    if os.path.exists(FINETUNED_MODEL_PATH):
        finetuned_results = test_model(FINETUNED_MODEL_PATH, "Fine-tuned Cat Model")
    else:
        print("❌ Fine-tuned model not found!")
        return
    
    # Compare results
    print(f"\n{'='*60}")
    print("COMPARISON SUMMARY")
    print(f"{'='*60}")
    
    if original_results:
        print(f"Original Model:   F1={original_results['f1']:.3f}, Separation={original_results['separation']:.4f}")
        print(f"Fine-tuned Model: F1={finetuned_results['f1']:.3f}, Separation={finetuned_results['separation']:.4f}")
        
        if finetuned_results['f1'] > original_results['f1']:
            improvement = finetuned_results['f1'] - original_results['f1']
            print(f"\n✅ Fine-tuning IMPROVED performance by {improvement:.3f} F1 points!")
        elif finetuned_results['separation'] > original_results['separation']:
            print(f"\n⚠️ Fine-tuning improved separation but not overall F1")
        else:
            print(f"\n❌ Fine-tuning didn't improve performance significantly")
    else:
        print(f"Fine-tuned Model: F1={finetuned_results['f1']:.3f}, Separation={finetuned_results['separation']:.4f}")
    
    print(f"\n🎯 Ready for real-time detection with threshold {SIMILARITY_THRESHOLD}!")
    print(f"Expected precision: ~{finetuned_results['precision']:.1%}")
    print(f"Expected recall: ~{finetuned_results['recall']:.1%}")

def simulate_microphone_test():
    """Simulate playing a cat sound file as if it came from microphone."""
    print("\n" + "="*60)
    print("SIMULATED MICROPHONE TEST")
    print("="*60)
    
    FINETUNED_MODEL_PATH = os.path.join('models', 'embedding_net_champion_cats_finetuned.pth')
    DATASET_PATH = os.path.join('data', 'MyCatDetection', 'dataset')
    TARGET_CAT = 'BLE01'
    
    if not os.path.exists(FINETUNED_MODEL_PATH):
        print("❌ Fine-tuned model not found!")
        return
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = DualInputNet(embedding_dim=64)
    model.load_state_dict(torch.load(FINETUNED_MODEL_PATH, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    # Load dataset
    filepaths = glob.glob(os.path.join(DATASET_PATH, '*.wav'))
    target_files = [f for f in filepaths if TARGET_CAT in os.path.basename(f)]
    
    if len(target_files) < 5:
        print(f"❌ Not enough files for {TARGET_CAT}")
        return
    
    # Enroll with first 3 files
    enrollment_files = target_files[:3]
    test_file = target_files[3]  # Use 4th file as "microphone input"
    
    print(f"🎤 Simulating microphone detection for cat {TARGET_CAT}")
    print(f"📝 Enrollment files: {len(enrollment_files)}")
    print(f"🔍 Test file (simulated mic): {os.path.basename(test_file)}")
    
    # Create enrollment
    enrollment_embeddings = []
    with torch.no_grad():
        for filepath in enrollment_files:
            freq, time = generate_spectrograms(filepath)
            freq_tensor = torch.from_numpy(freq).unsqueeze(0).unsqueeze(0).float().to(device)
            time_tensor = torch.from_numpy(time).unsqueeze(0).unsqueeze(0).float().to(device)
            
            embedding, _ = model(freq_tensor, time_tensor)
            enrollment_embeddings.append(embedding.cpu().numpy().flatten())
            print(f"✓ Enrolled: {os.path.basename(filepath)}")
    
    master_voiceprint = np.mean(enrollment_embeddings, axis=0)
    
    # Test the "microphone input"
    print(f"\n🎤 Processing 'microphone input' file: {os.path.basename(test_file)}")
    
    with torch.no_grad():
        freq, time = generate_spectrograms(test_file)
        freq_tensor = torch.from_numpy(freq).unsqueeze(0).unsqueeze(0).float().to(device)
        time_tensor = torch.from_numpy(time).unsqueeze(0).unsqueeze(0).float().to(device)
        
        embedding, _ = model(freq_tensor, time_tensor)
        embedding_np = embedding.cpu().numpy().flatten()
        
        similarity = np.dot(embedding_np, master_voiceprint) / (
            np.linalg.norm(embedding_np) * np.linalg.norm(master_voiceprint)
        )
    
    threshold = 0.95
    detected = similarity > threshold
    
    print(f"📊 Similarity score: {similarity:.4f}")
    print(f"📏 Detection threshold: {threshold}")
    
    if detected:
        print(f"🐱 ✅ CAT {TARGET_CAT} DETECTED! (Similarity: {similarity:.3f})")
        print("🎉 The model successfully recognized the cat from 'microphone input'!")
    else:
        print(f"❌ Cat not detected (similarity {similarity:.3f} < threshold {threshold})")
        print("⚠️ You may need to adjust the threshold or improve enrollment data")

if __name__ == "__main__":
    # Run comprehensive test
    test_finetuned_cat_detection()
    
    # Run simulated microphone test
    simulate_microphone_test()
