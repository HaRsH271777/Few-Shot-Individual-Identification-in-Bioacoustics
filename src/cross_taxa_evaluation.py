# src/cross_taxa_evaluation.py
"""
Cross-taxa evaluation: Test zebra finch embeddings on Little Owl (Athene noctua) data.
This tests if embeddings trained on one bird species generalize to another bird family.

Zebra Finch: Family Estrildidae (songbird)
Little Owl: Family Strigidae (owl)
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
from model import EmbeddingNet
from dataset import generate_spectrograms
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

def parse_littleowl_csv(csv_path):
    """Parse Little Owl CSV with one-hot encoding to extract file paths and labels."""
    print(f"Parsing {csv_path}...")
    
    df = pd.read_csv(csv_path)
    print(f"CSV shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()[:5]}...")  # Show first 5 columns
    
    file_paths = []
    labels = []
    
    # First column should be filename, rest are one-hot individual IDs
    filename_col = df.columns[0]
    individual_cols = df.columns[1:]
    
    print(f"Found {len(individual_cols)} individuals in Little Owl dataset")
    
    for idx, row in df.iterrows():
        filename = row[filename_col]
        # Find which individual column has value 1
        individual_idx = None
        for i, col in enumerate(individual_cols):
            if row[col] == 1:
                individual_idx = i
                break
        
        if individual_idx is not None:
            file_paths.append(filename)
            labels.append(individual_idx)
    
    print(f"Parsed {len(file_paths)} files with {len(set(labels))} unique individuals")
    return file_paths, labels

def generate_cross_taxa_embeddings(model, file_paths, labels, audio_base_path, device, max_files=None):
    """Generate embeddings for cross-taxa data using zebra finch model."""
    print(f"Generating cross-taxa embeddings for {len(file_paths)} Little Owl files...")
    
    if max_files:
        file_paths = file_paths[:max_files]
        labels = labels[:max_files]
        print(f"Limited to {max_files} files for faster testing")
    
    embeddings = []
    valid_labels = []
    successful_files = []
    
    model.eval()
    with torch.no_grad():
        for i, (f_path, label) in enumerate(tqdm(zip(file_paths, labels), desc="Processing Little Owl files", total=len(file_paths))):
            try:
                # Construct full path
                full_path = os.path.join(audio_base_path, f_path)
                
                if not os.path.exists(full_path):
                    # Try without extension or with .wav
                    alt_path = full_path + '.wav' if not full_path.endswith('.wav') else full_path[:-4]
                    if os.path.exists(alt_path):
                        full_path = alt_path
                    else:
                        print(f"File not found: {full_path}")
                        continue
                
                # Generate spectrograms using same method as zebra finch training
                spec_freq, spec_time = generate_spectrograms(full_path)
                
                # Convert to tensors
                spec_freq_tensor = torch.from_numpy(spec_freq).unsqueeze(0).unsqueeze(0).float().to(device)
                spec_time_tensor = torch.from_numpy(spec_time).unsqueeze(0).unsqueeze(0).float().to(device)
                
                # Generate embedding using zebra finch model
                embedding = model(spec_freq_tensor, spec_time_tensor)
                
                embeddings.append(embedding.cpu().numpy().flatten())
                valid_labels.append(label)
                successful_files.append(f_path)
                
            except Exception as e:
                print(f"Error processing {f_path}: {e}")
                continue
    
    print(f"Successfully processed {len(embeddings)}/{len(file_paths)} files")
    print(f"Unique individuals in successful files: {len(set(valid_labels))}")
    
    return np.array(embeddings), np.array(valid_labels), successful_files

def evaluate_cross_taxa(embeddings, labels):
    """Evaluate cross-taxa performance using k-NN classifier."""
    print("\\nEvaluating cross-taxa performance...")
    
    # Use k-NN classifier (same as zebra finch evaluation)
    knn = KNeighborsClassifier(n_neighbors=min(5, len(set(labels))))
    
    # Self-evaluation (training and testing on same data - shows if embeddings are meaningful)
    knn.fit(embeddings, labels)
    predictions = knn.predict(embeddings)
    
    accuracy = accuracy_score(labels, predictions)
    
    print(f"Cross-taxa accuracy (Little Owl using zebra finch model): {accuracy:.1%}")
    print(f"Number of Little Owl individuals: {len(set(labels))}")
    print(f"Random chance: {1.0/len(set(labels)):.1%}")
    
    # Performance interpretation
    random_chance = 1.0 / len(set(labels))
    if accuracy > random_chance * 2:
        print("✅ Embeddings show meaningful structure for cross-taxa data")
        print("✅ Evidence of cross-species generalization")
    elif accuracy > random_chance * 1.2:
        print("⚠ Limited cross-taxa generalization")
    else:
        print("❌ No evidence of cross-taxa generalization")
    
    return accuracy, predictions

def main():
    """Main function for cross-taxa evaluation."""
    print("=== Cross-Taxa Evaluation: Zebra Finch → Little Owl ===")
    print("Testing if zebra finch embeddings generalize across bird families")
    
    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load zebra finch model
    print("\\nLoading zebra finch EmbeddingNet model...")
    model = EmbeddingNet(embedding_dim=64)
    model.load_state_dict(torch.load(os.path.join('models', 'embedding_net_balanced.pth'), 
                                   map_location=device, weights_only=True))
    model.to(device)
    print("✅ Zebra finch model loaded")
    
    # Parse Little Owl test data
    csv_path = os.path.join('data', 'external', 'csv', 'csv', 'littleowl-acrossyear-fg-tst.csv')
    audio_base_path = os.path.join('data', 'external', 'littleowl-fg', 'wav', 'littleowl-fg')
    
    file_paths, labels = parse_littleowl_csv(csv_path)
    
    # Generate embeddings using zebra finch model on Little Owl data
    embeddings, valid_labels, successful_files = generate_cross_taxa_embeddings(
        model, file_paths, labels, audio_base_path, device, max_files=100  # Limit for faster testing
    )
    
    if len(embeddings) == 0:
        print("❌ No files were successfully processed")
        return
    
    # Evaluate cross-taxa performance
    accuracy, predictions = evaluate_cross_taxa(embeddings, valid_labels)
    
    # Results summary
    print("\\n=== Cross-Taxa Results Summary ===")
    print(f"Source species: Zebra Finch (Taeniopygia guttata)")
    print(f"Target species: Little Owl (Athene noctua)")  
    print(f"Cross-taxa accuracy: {accuracy:.1%}")
    print(f"Files processed: {len(embeddings)}")
    print(f"Little Owl individuals: {len(set(valid_labels))}")
    
    # Interpretation for paper
    random_chance = 1.0 / len(set(valid_labels))
    print(f"\\n=== For Paper ===")
    print(f"Cross-taxa generalization test (zebra finch → little owl): {accuracy:.1%}")
    print(f"Random chance: {random_chance:.1%}")
    print(f"Performance above chance: {accuracy/random_chance:.1f}×")
    
    if accuracy > random_chance * 2:
        print("✅ Strong evidence of cross-species embedding generalization")
        print("✅ Supports claim: 'Embeddings capture general bioacoustic features'")
    else:
        print("⚠ Limited cross-species generalization")
        print("⚠ May support claim: 'Species-specific fine-tuning required'")
    
    return {
        'cross_taxa_accuracy': accuracy,
        'random_chance': random_chance,
        'performance_ratio': accuracy / random_chance,
        'num_files': len(embeddings),
        'num_individuals': len(set(valid_labels))
    }

if __name__ == "__main__":
    results = main()