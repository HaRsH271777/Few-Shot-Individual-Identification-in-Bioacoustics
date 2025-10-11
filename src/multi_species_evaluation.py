# src/multi_species_evaluation.py
"""
Multi-species cross-taxa evaluation: Test zebra finch embeddings on 3 bird species.
Tests generalization across different bird families and vocal types.

Target Species:
1. Little Owl (Athene noctua) - Family Strigidae (raptor, simple hoots)  
2. Chiffchaff (Phylloscopus collybita) - Family Phylloscopidae (songbird, repetitive calls)
3. Tree Pipit (Anthus trivialis) - Family Motacillidae (songbird, complex songs)
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
from model import EmbeddingNet
from dataset import generate_spectrograms
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class MultiSpeciesEvaluator:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.results = {}
        
    def parse_species_csv(self, csv_path, species_name):
        """Parse CSV with one-hot encoding to extract file paths and labels."""
        print(f"\\nParsing {species_name} CSV: {csv_path}")
        
        try:
            df = pd.read_csv(csv_path)
            print(f"CSV shape: {df.shape}")
            
            file_paths = []
            labels = []
            
            # First column is filename, rest are individual IDs
            filename_col = df.columns[0]
            individual_cols = df.columns[1:]
            
            print(f"Found {len(individual_cols)} individuals in {species_name} dataset")
            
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
            return file_paths, labels, individual_cols
            
        except Exception as e:
            print(f"Error parsing {species_name} CSV: {e}")
            return [], [], []
    
    def find_audio_file(self, filename, audio_base_path, species_name):
        """Try to find the actual audio file with various naming conventions."""
        # Try exact filename
        full_path = os.path.join(audio_base_path, filename)
        if os.path.exists(full_path):
            return full_path
        
        # Try with .wav extension if missing
        if not filename.endswith('.wav'):
            alt_path = full_path + '.wav'
            if os.path.exists(alt_path):
                return alt_path
        
        # For some species, try alternative naming patterns
        base_name = os.path.splitext(filename)[0]
        
        # Try different prefixes/patterns based on species
        alternatives = []
        if species_name == "chiffchaff":
            alternatives = [
                f"cutted_day1_{base_name.replace('cutted_fgy_', '')}.wav",
                f"{base_name.replace('cutted_fgy_', 'cutted_day1_')}.wav"
            ]
        elif species_name == "pipit":
            alternatives = [
                f"{base_name.replace('pipit2017fg_years_', 'pipit2017fg_more_')}.wav"
            ]
        
        for alt in alternatives:
            alt_path = os.path.join(audio_base_path, alt)
            if os.path.exists(alt_path):
                return alt_path
        
        return None
    
    def evaluate_species(self, species_name, csv_path, audio_base_path, max_files=100):
        """Evaluate zebra finch model on a specific species."""
        print(f"\\n{'='*60}")
        print(f"EVALUATING: {species_name.upper()}")
        print(f"{'='*60}")
        
        # Parse CSV
        file_paths, labels, individual_names = self.parse_species_csv(csv_path, species_name)
        if not file_paths:
            print(f"❌ No data found for {species_name}")
            return None
        
        # Limit files for faster evaluation
        if max_files and len(file_paths) > max_files:
            file_paths = file_paths[:max_files]
            labels = labels[:max_files]
            print(f"Limited to {max_files} files for faster testing")
        
        # Generate embeddings
        print(f"Generating cross-taxa embeddings for {len(file_paths)} {species_name} files...")
        
        embeddings = []
        valid_labels = []
        successful_files = []
        failed_files = []
        
        self.model.eval()
        with torch.no_grad():
            for i, (f_path, label) in enumerate(tqdm(zip(file_paths, labels), desc=f"Processing {species_name}", total=len(file_paths))):
                try:
                    # Find actual audio file
                    full_path = self.find_audio_file(f_path, audio_base_path, species_name)
                    
                    if full_path is None:
                        failed_files.append(f_path)
                        continue
                    
                    # Generate spectrograms using zebra finch method
                    spec_freq, spec_time = generate_spectrograms(full_path)
                    
                    # Convert to tensors
                    spec_freq_tensor = torch.from_numpy(spec_freq).unsqueeze(0).unsqueeze(0).float().to(self.device)
                    spec_time_tensor = torch.from_numpy(spec_time).unsqueeze(0).unsqueeze(0).float().to(self.device)
                    
                    # Generate embedding using FROZEN zebra finch model
                    embedding = self.model(spec_freq_tensor, spec_time_tensor)
                    
                    embeddings.append(embedding.cpu().numpy().flatten())
                    valid_labels.append(label)
                    successful_files.append(f_path)
                    
                except Exception as e:
                    failed_files.append(f_path)
                    continue
        
        print(f"Successfully processed: {len(embeddings)}/{len(file_paths)} files")
        print(f"Failed files: {len(failed_files)}")
        
        if len(embeddings) == 0:
            print(f"❌ No files successfully processed for {species_name}")
            return None
        
        # Evaluate with k-NN
        embeddings = np.array(embeddings)
        unique_individuals = len(set(valid_labels))
        
        print(f"Unique individuals in successful files: {unique_individuals}")
        
        if unique_individuals < 2:
            print(f"⚠ Only {unique_individuals} individual(s) found - skipping evaluation")
            return None
        
        # k-NN evaluation
        knn = KNeighborsClassifier(n_neighbors=min(5, unique_individuals))
        knn.fit(embeddings, valid_labels)
        predictions = knn.predict(embeddings)
        
        accuracy = accuracy_score(valid_labels, predictions)
        random_chance = 1.0 / unique_individuals
        performance_ratio = accuracy / random_chance
        
        # Results
        print(f"\\n=== {species_name.upper()} RESULTS ===")
        print(f"Cross-taxa accuracy: {accuracy:.1%}")
        print(f"Random chance: {random_chance:.1%}")
        print(f"Performance above chance: {performance_ratio:.1f}×")
        
        # Interpretation
        if accuracy > random_chance * 2:
            print("✅ Strong evidence of cross-species generalization")
        elif accuracy > random_chance * 1.2:
            print("⚠ Limited cross-species generalization") 
        else:
            print("❌ No evidence of cross-species generalization")
        
        # Store results
        results = {
            'species': species_name,
            'accuracy': accuracy,
            'random_chance': random_chance,
            'performance_ratio': performance_ratio,
            'num_files': len(embeddings),
            'num_individuals': unique_individuals,
            'individual_names': [individual_names[i] for i in set(valid_labels)],
            'failed_files': len(failed_files)
        }
        
        self.results[species_name] = results
        return results
    
    def print_summary(self):
        """Print comprehensive summary of all species evaluations."""
        print(f"\\n{'='*80}")
        print("MULTI-SPECIES CROSS-TAXA EVALUATION SUMMARY")
        print(f"{'='*80}")
        
        if not self.results:
            print("❌ No successful evaluations")
            return
        
        # Summary table
        print(f"\\n{'Species':<15} {'Accuracy':<10} {'vs Chance':<10} {'Individuals':<12} {'Files':<8}")
        print("-" * 65)
        
        for species, result in self.results.items():
            print(f"{species.capitalize():<15} {result['accuracy']:<9.1%} "
                  f"{result['performance_ratio']:<9.1f}× {result['num_individuals']:<12} "
                  f"{result['num_files']:<8}")
        
        # Interpretation
        print(f"\\n=== SCIENTIFIC INTERPRETATION ===")
        
        successful_species = [s for s, r in self.results.items() if r['performance_ratio'] > 2.0]
        limited_species = [s for s, r in self.results.items() if 1.2 < r['performance_ratio'] <= 2.0]
        failed_species = [s for s, r in self.results.items() if r['performance_ratio'] <= 1.2]
        
        if successful_species:
            print(f"✅ Strong cross-species generalization: {', '.join(successful_species)}")
        if limited_species:
            print(f"⚠ Limited cross-species generalization: {', '.join(limited_species)}")
        if failed_species:
            print(f"❌ No cross-species generalization: {', '.join(failed_species)}")
        
        # For paper
        print(f"\\n=== FOR PAPER ===")
        print("Cross-taxa generalization results (zebra finch → target species):")
        
        for species, result in self.results.items():
            print(f"• {species.capitalize()}: {result['accuracy']:.1%} "
                  f"({result['performance_ratio']:.1f}× above chance)")

def main():
    """Main function for multi-species cross-taxa evaluation."""
    print("=== MULTI-SPECIES CROSS-TAXA EVALUATION ===")
    print("Testing zebra finch embeddings on Little Owl, Chiffchaff, and Tree Pipit")
    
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
    
    # Initialize evaluator
    evaluator = MultiSpeciesEvaluator(model, device)
    
    # Species configurations
    species_configs = [
        {
            'name': 'little_owl',
            'csv_path': os.path.join('data', 'external', 'csv', 'csv', 'littleowl-acrossyear-fg-tst.csv'),
            'audio_path': os.path.join('data', 'external', 'littleowl-fg', 'wav', 'littleowl-fg')
        },
        {
            'name': 'chiffchaff', 
            'csv_path': os.path.join('data', 'external', 'csv', 'csv', 'chiffchaff-acrossyear-fg-tst.csv'),
            'audio_path': os.path.join('data', 'external', 'chiffchaff-fg', 'wav', 'chiffchaff-fg')
        },
        {
            'name': 'tree_pipit',
            'csv_path': os.path.join('data', 'external', 'csv', 'csv', 'pipit-acrossyear-fg-tst.csv'),
            'audio_path': os.path.join('data', 'external', 'pipit-fg', 'wav', 'pipit-fg')
        }
    ]
    
    # Evaluate each species
    for config in species_configs:
        try:
            evaluator.evaluate_species(
                config['name'], 
                config['csv_path'], 
                config['audio_path'], 
                max_files=100  # Limit for faster evaluation
            )
        except Exception as e:
            print(f"❌ Error evaluating {config['name']}: {e}")
    
    # Print comprehensive summary
    evaluator.print_summary()
    
    return evaluator.results

if __name__ == "__main__":
    results = main()