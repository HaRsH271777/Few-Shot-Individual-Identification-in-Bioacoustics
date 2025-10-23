# src/test_random_cat_identification.py
"""
Test the multi-cat identification system by randomly selecting files and seeing if it identifies them correctly.
"""
import torch
import torch.nn.functional as F
import numpy as np
import os
import glob
import pandas as pd
import random
from model import DualInputNet
from dataset import generate_spectrograms
from collections import Counter

def test_random_identification(num_tests=10, model_path=None):
    """Test random cat file identification."""
    
    print("🎯 RANDOM CAT IDENTIFICATION TEST")
    print("="*50)
    
    # Use enhanced model if available
    if model_path is None:
        enhanced_model_path = os.path.join('models', 'embedding_net_champion_cats_enhanced.pth')
        regular_model_path = os.path.join('models', 'embedding_net_champion_cats_finetuned.pth')
        
        if os.path.exists(enhanced_model_path):
            model_path = enhanced_model_path
            print("Using ENHANCED fine-tuned model 🔥")
        elif os.path.exists(regular_model_path):
            model_path = regular_model_path
            print("Using regular fine-tuned model")
        else:
            print("❌ No fine-tuned model found!")
            return
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    print(f"\nLoading model from {model_path}...")
    model = DualInputNet(embedding_dim=64)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    print("✅ Model loaded successfully")
    
    # Load dataset
    dataset_path = os.path.join('data', 'MyCatDetection', 'dataset')
    filepaths = glob.glob(os.path.join(dataset_path, '*.wav'))
    individual_ids = [os.path.basename(p).split('_')[1] for p in filepaths]
    df = pd.DataFrame({'file_path': filepaths, 'cat_id': individual_ids})
    
    # Filter cats with sufficient files (same as the multi-cat system)
    min_files_per_cat = 8
    cat_counts = df['cat_id'].value_counts()
    valid_cats = cat_counts[cat_counts >= min_files_per_cat].index
    df_filtered = df[df['cat_id'].isin(valid_cats)]
    
    print(f"Dataset: {len(df_filtered)} files from {len(valid_cats)} valid cats")
    print(f"Valid cats: {sorted(list(valid_cats))}")
    
    # Create enrollments for all valid cats (same as multi-cat system)
    print("\n📝 Creating cat enrollments...")
    cat_voiceprints = {}
    cat_info = {}
    
    with torch.no_grad():
        for cat_id in valid_cats:
            cat_files = df_filtered[df_filtered['cat_id'] == cat_id]['file_path'].tolist()
            
            # Sample files for enrollment (30% of files, min 3, max 8)
            n_enroll = min(max(3, len(cat_files) // 3), 8)
            enroll_files = random.sample(cat_files, n_enroll)
            
            # Generate embeddings for enrollment
            embeddings = []
            for filepath in enroll_files:
                try:
                    freq, time = generate_spectrograms(filepath)
                    freq_tensor = torch.from_numpy(freq).unsqueeze(0).unsqueeze(0).float().to(device)
                    time_tensor = torch.from_numpy(time).unsqueeze(0).unsqueeze(0).float().to(device)
                    
                    embedding, _ = model(freq_tensor, time_tensor)
                    embeddings.append(embedding.cpu().numpy().flatten())
                except Exception as e:
                    continue
            
            if embeddings:
                master_voiceprint = np.mean(embeddings, axis=0)
                cat_voiceprints[cat_id] = master_voiceprint
                cat_info[cat_id] = {
                    'total_files': len(cat_files),
                    'enrolled_files': len(embeddings),
                    'remaining_files': [f for f in cat_files if f not in enroll_files]
                }
                print(f"✓ Enrolled cat {cat_id}: {len(embeddings)} files")
    
    print(f"✅ Enrolled {len(cat_voiceprints)} cats")
    
    # Run random tests
    print(f"\n🎲 Running {num_tests} random identification tests...")
    print("="*60)
    
    results = []
    
    for test_num in range(num_tests):
        # Randomly select a cat and one of its non-enrolled files
        test_cat = random.choice(list(cat_voiceprints.keys()))
        remaining_files = cat_info[test_cat]['remaining_files']
        
        if not remaining_files:
            # If no remaining files, use any file from this cat
            remaining_files = df_filtered[df_filtered['cat_id'] == test_cat]['file_path'].tolist()
        
        test_file = random.choice(remaining_files)
        
        print(f"\n🧪 Test {test_num + 1}/{num_tests}")
        print(f"🎵 File: {os.path.basename(test_file)}")
        print(f"🏷️ True cat: {test_cat}")
        
        # Process the test file
        try:
            with torch.no_grad():
                freq, time = generate_spectrograms(test_file)
                freq_tensor = torch.from_numpy(freq).unsqueeze(0).unsqueeze(0).float().to(device)
                time_tensor = torch.from_numpy(time).unsqueeze(0).unsqueeze(0).float().to(device)
                
                embedding, _ = model(freq_tensor, time_tensor)
                embedding_np = embedding.cpu().numpy().flatten()
            
            # Compare against all cat voiceprints
            similarities = {}
            for cat_id, voiceprint in cat_voiceprints.items():
                similarity = np.dot(embedding_np, voiceprint) / (
                    np.linalg.norm(embedding_np) * np.linalg.norm(voiceprint)
                )
                similarities[cat_id] = similarity
            
            # Find best match
            best_cat = max(similarities, key=similarities.get)
            best_similarity = similarities[best_cat]
            
            # Apply optimal threshold (0.994 from analysis)
            optimal_threshold = 0.994
            above_threshold = best_similarity > optimal_threshold
            
            # Check if correct (must be above threshold AND correct cat)
            correct = (best_cat == test_cat) and above_threshold
            
            print(f"🤖 Predicted: {best_cat}")
            print(f"📊 Similarity: {best_similarity:.4f}")
            print(f"🚪 Above threshold (0.994): {above_threshold}")
            print(f"✅ Result: {'CORRECT' if correct else 'INCORRECT'}")
            
            # Show top 3 candidates
            top_3 = sorted(similarities.items(), key=lambda x: x[1], reverse=True)[:3]
            print(f"🏆 Top 3: {[(cat, f'{sim:.3f}') for cat, sim in top_3]}")
            
            results.append({
                'test_num': test_num + 1,
                'true_cat': test_cat,
                'predicted_cat': best_cat,
                'similarity': best_similarity,
                'correct': correct,
                'file': os.path.basename(test_file)
            })
            
        except Exception as e:
            print(f"❌ Error processing file: {e}")
            continue
    
    # Summary
    print(f"\n" + "="*60)
    print("📊 IDENTIFICATION TEST RESULTS")
    print("="*60)
    
    if results:
        correct_count = sum(r['correct'] for r in results)
        accuracy = correct_count / len(results)
        avg_similarity = np.mean([r['similarity'] for r in results])
        
        print(f"Total tests: {len(results)}")
        print(f"Correct identifications: {correct_count}")
        print(f"Accuracy: {accuracy:.1%}")
        print(f"Average similarity: {avg_similarity:.4f}")
        
        # Show incorrect predictions
        incorrect_results = [r for r in results if not r['correct']]
        if incorrect_results:
            print(f"\n❌ Incorrect predictions ({len(incorrect_results)}):")
            for r in incorrect_results:
                print(f"  {r['file']}: {r['true_cat']} → {r['predicted_cat']} ({r['similarity']:.3f})")
        
        # Show accuracy by cat
        cat_results = {}
        for r in results:
            if r['true_cat'] not in cat_results:
                cat_results[r['true_cat']] = {'correct': 0, 'total': 0}
            cat_results[r['true_cat']]['total'] += 1
            if r['correct']:
                cat_results[r['true_cat']]['correct'] += 1
        
        print(f"\n📈 Accuracy by cat:")
        for cat_id in sorted(cat_results.keys()):
            stats = cat_results[cat_id]
            cat_accuracy = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
            print(f"  {cat_id}: {cat_accuracy:.1%} ({stats['correct']}/{stats['total']})")
        
        # Overall assessment
        print(f"\n🎯 ASSESSMENT:")
        if accuracy >= 0.8:
            print("🔥 EXCELLENT: The multi-cat identification system works very well!")
        elif accuracy >= 0.6:
            print("✅ GOOD: The system shows solid cat identification capabilities!")
        elif accuracy >= 0.4:
            print("⚠️ MODERATE: The system has some identification ability but needs improvement.")
        else:
            print("❌ POOR: The system needs significant improvement for reliable identification.")
        
        return results
    else:
        print("❌ No successful tests completed")
        return []

if __name__ == "__main__":
    print("🧪 Testing random cat identification...")
    
    # Run tests
    test_results = test_random_identification(num_tests=15)
    
    if test_results:
        print(f"\n🎉 Testing complete! Your enhanced model achieved:")
        correct_count = sum(r['correct'] for r in test_results)
        accuracy = correct_count / len(test_results)
        print(f"🎯 {accuracy:.1%} accuracy on random cat identification!")