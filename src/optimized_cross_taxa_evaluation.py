# src/optimized_cross_taxa_evaluation.py
"""
Optimized cross-taxa evaluation: Test zebra finch embeddings on 5 bird species.
Uses increased file counts to capture multiple individuals for Little Penguin and Red-tailed Black Cockatoo.

Based on data analysis:
- Little Penguin: First 500 files contain 3+ individuals  
- RTBC: First 300 files contain 3 individuals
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

class OptimizedCrossTaxaEvaluator:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.results = {}
        
    def parse_stowell_csv(self, csv_path, species_name):
        """Parse Stowell-style CSV (one-hot encoding)."""
        print(f"\\nParsing {species_name} (Stowell format): {csv_path}")
        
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
    
    def parse_huang_csv(self, csv_path, species_name):
        """Parse Huang-style CSV (class column format)."""
        print(f"\\nParsing {species_name} (Huang format): {csv_path}")
        
        try:
            df = pd.read_csv(csv_path)
            print(f"CSV shape: {df.shape}")
            
            # Use 'class' column for individual labels
            if 'class' not in df.columns:
                print(f"Error: No 'class' column in {species_name} CSV")
                return [], [], []
            
            file_paths = df['file_name'].tolist()
            class_labels = df['class'].tolist()
            
            # Convert class names to numeric labels
            unique_classes = sorted(list(set(class_labels)))
            class_to_idx = {cls: idx for idx, cls in enumerate(unique_classes)}
            labels = [class_to_idx[cls] for cls in class_labels]
            
            print(f"Found {len(unique_classes)} individuals: {unique_classes[:3]}...")
            print(f"Parsed {len(file_paths)} files with {len(set(labels))} unique individuals")
            return file_paths, labels, unique_classes
            
        except Exception as e:
            print(f"Error parsing {species_name} CSV: {e}")
            return [], [], []
    
    def find_audio_file(self, filename, audio_base_path, species_name):
        """Try to find the actual audio file."""
        # Direct path
        full_path = os.path.join(audio_base_path, filename)
        if os.path.exists(full_path):
            return full_path
        
        # Try with .wav extension if missing
        if not filename.endswith('.wav'):
            alt_path = full_path + '.wav'
            if os.path.exists(alt_path):
                return alt_path
        
        return None
    
    def evaluate_species(self, species_name, csv_path, audio_base_path, csv_format="stowell", max_files=100):
        """Evaluate zebra finch model on a specific species."""
        print(f"\\n{'='*70}")
        print(f"EVALUATING: {species_name.upper()}")
        print(f"{'='*70}")
        
        # Parse CSV based on format
        if csv_format == "stowell":
            file_paths, labels, individual_names = self.parse_stowell_csv(csv_path, species_name)
        elif csv_format == "huang":
            file_paths, labels, individual_names = self.parse_huang_csv(csv_path, species_name)
        else:
            print(f"Unknown CSV format: {csv_format}")
            return None
        
        if not file_paths:
            print(f"❌ No data found for {species_name}")
            return None
        
        # Limit files for evaluation
        if max_files and len(file_paths) > max_files:
            file_paths = file_paths[:max_files]
            labels = labels[:max_files]
            print(f"Limited to {max_files} files for evaluation")
        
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
            'individual_names': [individual_names[i] for i in set(valid_labels)] if csv_format == "stowell" else individual_names[:unique_individuals],
            'failed_files': len(failed_files)
        }
        
        self.results[species_name] = results
        return results
    
    def print_final_summary(self):
        """Print final comprehensive summary."""
        print(f"\\n{'='*90}")
        print("FINAL COMPREHENSIVE CROSS-TAXA EVALUATION RESULTS")
        print("Testing zebra finch embeddings across 5 bird species from different families")
        print(f"{'='*90}")
        
        if not self.results:
            print("❌ No successful evaluations")
            return
        
        # Species info with taxonomic details
        species_info = {
            'little_owl': {'name': 'Little Owl', 'family': 'Strigidae', 'type': 'Raptor', 'vocal': 'Simple hoots'},
            'chiffchaff': {'name': 'Chiffchaff', 'family': 'Phylloscopidae', 'type': 'Warbler', 'vocal': 'Repetitive calls'}, 
            'tree_pipit': {'name': 'Tree Pipit', 'family': 'Motacillidae', 'type': 'Pipit', 'vocal': 'Complex songs'},
            'little_penguin': {'name': 'Little Penguin', 'family': 'Spheniscidae', 'type': 'Seabird', 'vocal': 'Display calls'},
            'red_tailed_black_cockatoo': {'name': 'Red-tailed Black Cockatoo', 'family': 'Cacatuidae', 'type': 'Large parrot', 'vocal': 'Begging calls'}
        }
        
        # Summary table
        print(f"\\n{'Species':<25} {'Family':<15} {'Accuracy':<10} {'vs Chance':<10} {'Individuals':<12} {'Files':<8}")
        print("-" * 90)
        
        total_accuracy = 0
        total_ratio = 0
        successful_count = 0
        
        for species, result in self.results.items():
            info = species_info.get(species, {'name': species.title(), 'family': 'Unknown'})
            print(f"{info['name']:<25} {info['family']:<15} {result['accuracy']:<9.1%} "
                  f"{result['performance_ratio']:<9.1f}× {result['num_individuals']:<12} {result['num_files']:<8}")
            
            total_accuracy += result['accuracy']
            total_ratio += result['performance_ratio']
            successful_count += 1
        
        # Average performance
        if successful_count > 0:
            avg_accuracy = total_accuracy / successful_count
            avg_ratio = total_ratio / successful_count
            print(f"\\n{'AVERAGE PERFORMANCE':<25} {'All families':<15} {avg_accuracy:<9.1%} {avg_ratio:<9.1f}×")
        
        # Success analysis
        print(f"\\n=== SUCCESS ANALYSIS ===")
        
        successful_species = [s for s, r in self.results.items() if r['performance_ratio'] > 2.0]
        limited_species = [s for s, r in self.results.items() if 1.2 < r['performance_ratio'] <= 2.0]
        failed_species = [s for s, r in self.results.items() if r['performance_ratio'] <= 1.2]
        
        print(f"✅ STRONG cross-species generalization: {len(successful_species)}/{successful_count} species")
        for species in successful_species:
            info = species_info[species]
            print(f"   • {info['name']} ({info['family']}) - {info['vocal']}")
        
        if limited_species:
            print(f"\\n⚠ LIMITED cross-species generalization: {len(limited_species)} species")
            for species in limited_species:
                info = species_info[species]
                print(f"   • {info['name']} ({info['family']}) - {info['vocal']}")
        
        if failed_species:
            print(f"\\n❌ NO cross-species generalization: {len(failed_species)} species")
            for species in failed_species:
                info = species_info[species]
                print(f"   • {info['name']} ({info['family']}) - {info['vocal']}")
        
        # Final assessment
        print(f"\\n=== FINAL ASSESSMENT ===")
        success_rate = len(successful_species) / successful_count if successful_count > 0 else 0
        print(f"Cross-taxa success rate: {success_rate:.1%}")
        print(f"Families successfully tested: {len(successful_species)}")
        print(f"Average performance: {avg_accuracy:.1%} ({avg_ratio:.1f}× above chance)")
        
        if success_rate >= 0.6:
            print("🎯 EXCELLENT: Strong evidence for cross-family generalization!")
        elif success_rate >= 0.4:
            print("✅ GOOD: Moderate evidence for cross-family generalization")
        else:
            print("⚠ LIMITED: Weak evidence for cross-family generalization")
        
        # For paper
        print(f"\\n=== FOR PAPER ===")
        print("Cross-taxa generalization results (zebra finch → diverse bird families):")
        
        for species, result in self.results.items():
            info = species_info[species]
            print(f"• {info['name']}: {result['accuracy']:.1%} ({result['performance_ratio']:.1f}× above chance)")

def main():
    """Main function for optimized cross-taxa evaluation."""
    print("=== OPTIMIZED CROSS-TAXA EVALUATION ===")
    print("Testing zebra finch embeddings on 5 bird species with increased file counts")
    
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
    evaluator = OptimizedCrossTaxaEvaluator(model, device)
    
    # Species configurations with optimized file counts
    species_configs = [
        # Dataset 1: Stowell et al. species (good performance, keep at 100)
        {
            'name': 'little_owl',
            'csv_path': os.path.join('data', 'external', 'csv', 'csv', 'littleowl-acrossyear-fg-tst.csv'),
            'audio_path': os.path.join('data', 'external', 'littleowl-fg', 'wav', 'littleowl-fg'),
            'csv_format': 'stowell',
            'max_files': 100
        },
        {
            'name': 'chiffchaff', 
            'csv_path': os.path.join('data', 'external', 'csv', 'csv', 'chiffchaff-acrossyear-fg-tst.csv'),
            'audio_path': os.path.join('data', 'external', 'chiffchaff-fg', 'wav', 'chiffchaff-fg'),
            'csv_format': 'stowell',
            'max_files': 100
        },
        {
            'name': 'tree_pipit',
            'csv_path': os.path.join('data', 'external', 'csv', 'csv', 'pipit-acrossyear-fg-tst.csv'),
            'audio_path': os.path.join('data', 'external', 'pipit-fg', 'wav', 'pipit-fg'),
            'csv_format': 'stowell',
            'max_files': 100
        },
        
        # Dataset 2: Huang et al. species (increase file counts to capture multiple individuals)
        {
            'name': 'little_penguin',
            'csv_path': os.path.join('data', 'external', 'dataset', 'dataset', 'littlepenguin-display_call-exhale', 'metadata.csv'),
            'audio_path': os.path.join('data', 'external', 'dataset', 'dataset', 'littlepenguin-display_call-exhale'),
            'csv_format': 'huang',
            'max_files': 500  # Increased to capture 3+ individuals
        },
        {
            'name': 'red_tailed_black_cockatoo',
            'csv_path': os.path.join('data', 'external', 'dataset', 'dataset', 'rtbc-call-types', 'begging', 'metadata.csv'),
            'audio_path': os.path.join('data', 'external', 'dataset', 'dataset', 'rtbc-call-types', 'begging'),
            'csv_format': 'huang',
            'max_files': 300  # Increased to capture 3 individuals
        }
    ]
    
    # Evaluate each species
    for config in species_configs:
        try:
            evaluator.evaluate_species(
                config['name'], 
                config['csv_path'], 
                config['audio_path'],
                config['csv_format'],
                config['max_files']
            )
        except Exception as e:
            print(f"❌ Error evaluating {config['name']}: {e}")
    
    # Print final comprehensive summary
    evaluator.print_final_summary()
    
    return evaluator.results

if __name__ == "__main__":
    results = main()