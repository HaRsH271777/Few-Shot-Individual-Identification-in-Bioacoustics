# src/minimal_cross_taxa_evaluation.py
"""
Minimal data cross-taxa evaluation: Test zebra finch embeddings with very small sample sizes.
Uses only 20-50 files per species to test if cross-taxa generalization works with minimal data.

This is scientifically interesting because it shows whether just a few examples 
per individual can enable cross-species identification.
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

class MinimalCrossTaxaEvaluator:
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
    
    def evaluate_species(self, species_name, csv_path, audio_base_path, csv_format="stowell", max_files=20):
        """Evaluate zebra finch model on a specific species with minimal data."""
        print(f"\\n{'='*70}")
        print(f"EVALUATING: {species_name.upper()} (MINIMAL DATA)")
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
        
        # Use minimal files
        if max_files and len(file_paths) > max_files:
            file_paths = file_paths[:max_files]
            labels = labels[:max_files]
            print(f"🔬 MINIMAL DATA: Using only {max_files} files")
        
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
        
        # k-NN evaluation with appropriate k for small data
        k_neighbors = min(3, unique_individuals, len(embeddings) // 2)  # Adjust k for small data
        knn = KNeighborsClassifier(n_neighbors=k_neighbors)
        knn.fit(embeddings, valid_labels)
        predictions = knn.predict(embeddings)
        
        accuracy = accuracy_score(valid_labels, predictions)
        random_chance = 1.0 / unique_individuals
        performance_ratio = accuracy / random_chance
        
        # Results
        print(f"\\n=== {species_name.upper()} MINIMAL DATA RESULTS ===")
        print(f"Cross-taxa accuracy: {accuracy:.1%}")
        print(f"Random chance: {random_chance:.1%}")
        print(f"Performance above chance: {performance_ratio:.1f}×")
        print(f"Files per individual (avg): {len(embeddings) / unique_individuals:.1f}")
        
        # Interpretation
        if accuracy > random_chance * 2:
            print("✅ Strong evidence of cross-species generalization WITH MINIMAL DATA!")
        elif accuracy > random_chance * 1.2:
            print("⚠ Limited cross-species generalization with minimal data") 
        else:
            print("❌ No evidence of cross-species generalization with minimal data")
        
        # Store results
        results = {
            'species': species_name,
            'accuracy': accuracy,
            'random_chance': random_chance,
            'performance_ratio': performance_ratio,
            'num_files': len(embeddings),
            'num_individuals': unique_individuals,
            'files_per_individual': len(embeddings) / unique_individuals,
            'k_neighbors': k_neighbors,
            'individual_names': [individual_names[i] for i in set(valid_labels)] if csv_format == "stowell" else individual_names[:unique_individuals],
            'failed_files': len(failed_files)
        }
        
        self.results[species_name] = results
        return results
    
    def print_minimal_data_summary(self):
        """Print summary focused on minimal data performance."""
        print(f"\\n{'='*90}")
        print("MINIMAL DATA CROSS-TAXA EVALUATION SUMMARY")
        print("Testing zebra finch embeddings with VERY SMALL sample sizes (20-50 files)")
        print(f"{'='*90}")
        
        if not self.results:
            print("❌ No successful evaluations")
            return
        
        # Species info with taxonomic details
        species_info = {
            'little_owl': {'name': 'Little Owl', 'family': 'Strigidae', 'type': 'Raptor'},
            'chiffchaff': {'name': 'Chiffchaff', 'family': 'Phylloscopidae', 'type': 'Warbler'}, 
            'tree_pipit': {'name': 'Tree Pipit', 'family': 'Motacillidae', 'type': 'Pipit'},
            'little_penguin': {'name': 'Little Penguin', 'family': 'Spheniscidae', 'type': 'Seabird'},
            'red_tailed_black_cockatoo': {'name': 'Red-tailed Black Cockatoo', 'family': 'Cacatuidae', 'type': 'Large parrot'}
        }
        
        # Summary table
        print(f"\\n{'Species':<25} {'Files':<6} {'Indiv':<6} {'Files/Ind':<9} {'Accuracy':<10} {'vs Chance':<10}")
        print("-" * 80)
        
        total_accuracy = 0
        total_ratio = 0
        successful_count = 0
        
        for species, result in self.results.items():
            info = species_info.get(species, {'name': species.title(), 'family': 'Unknown'})
            print(f"{info['name']:<25} {result['num_files']:<6} {result['num_individuals']:<6} "
                  f"{result['files_per_individual']:<9.1f} {result['accuracy']:<9.1%} {result['performance_ratio']:<9.1f}×")
            
            total_accuracy += result['accuracy']
            total_ratio += result['performance_ratio']
            successful_count += 1
        
        # Average performance
        if successful_count > 0:
            avg_accuracy = total_accuracy / successful_count
            avg_ratio = total_ratio / successful_count
            avg_files = sum(r['num_files'] for r in self.results.values()) / successful_count
            print(f"\\n{'AVERAGE':<25} {avg_files:<6.0f} {'-':<6} {'-':<9} {avg_accuracy:<9.1%} {avg_ratio:<9.1f}×")
        
        # Minimal data analysis
        print(f"\\n=== MINIMAL DATA ANALYSIS ===")
        
        # Check how many files per individual on average
        avg_files_per_ind = sum(r['files_per_individual'] for r in self.results.values()) / len(self.results)
        print(f"Average files per individual: {avg_files_per_ind:.1f}")
        
        if avg_files_per_ind < 10:
            print("🔬 EXCELLENT: Cross-taxa works with <10 files per individual!")
        elif avg_files_per_ind < 20:
            print("✅ GOOD: Cross-taxa works with minimal data per individual")
        else:
            print("⚠ Moderate data requirements for cross-taxa generalization")
        
        # Success analysis
        successful_species = [s for s, r in self.results.items() if r['performance_ratio'] > 2.0]
        limited_species = [s for s, r in self.results.items() if 1.2 < r['performance_ratio'] <= 2.0]
        failed_species = [s for s, r in self.results.items() if r['performance_ratio'] <= 1.2]
        
        print(f"\\n✅ STRONG cross-species generalization (minimal data): {len(successful_species)}/{successful_count} species")
        for species in successful_species:
            info = species_info[species]
            result = self.results[species]
            print(f"   • {info['name']}: {result['accuracy']:.1%} with only {result['files_per_individual']:.1f} files/individual")
        
        if limited_species:
            print(f"\\n⚠ LIMITED cross-species generalization: {len(limited_species)} species")
            for species in limited_species:
                info = species_info[species]
                print(f"   • {info['name']}")
        
        if failed_species:
            print(f"\\n❌ NO cross-species generalization: {len(failed_species)} species")
        
        # Final assessment for minimal data
        print(f"\\n=== MINIMAL DATA FINAL ASSESSMENT ===")
        success_rate = len(successful_species) / successful_count if successful_count > 0 else 0
        print(f"Minimal data success rate: {success_rate:.1%}")
        print(f"Average performance with minimal data: {avg_accuracy:.1%} ({avg_ratio:.1f}× above chance)")
        print(f"Data efficiency: {avg_files_per_ind:.1f} files per individual")
        
        if success_rate >= 0.8 and avg_files_per_ind < 15:
            print("🎯 OUTSTANDING: Excellent cross-taxa generalization with minimal data!")
        elif success_rate >= 0.6:
            print("✅ GOOD: Strong cross-taxa generalization even with minimal data")
        else:
            print("⚠ LIMITED: Cross-taxa generalization requires more data")
        
        # Scientific implications
        print(f"\\n=== SCIENTIFIC IMPLICATIONS ===")
        if success_rate >= 0.8:
            print("• Zebra finch embeddings capture universal bioacoustic patterns")
            print("• Individual identification transfers with minimal training examples")
            print("• Practical application: Deploy on new species with <15 examples per individual")
            print("• Theoretical: Fundamental vocal signatures exist across bird families")

def main():
    """Main function for minimal data cross-taxa evaluation."""
    print("=== MINIMAL DATA CROSS-TAXA EVALUATION ===")
    print("Testing zebra finch embeddings with VERY SMALL sample sizes")
    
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
    evaluator = MinimalCrossTaxaEvaluator(model, device)
    
    # Species configurations with VERY SMALL file counts
    species_configs = [
        # All species with minimal data
        {
            'name': 'little_owl',
            'csv_path': os.path.join('data', 'external', 'csv', 'csv', 'littleowl-acrossyear-fg-tst.csv'),
            'audio_path': os.path.join('data', 'external', 'littleowl-fg', 'wav', 'littleowl-fg'),
            'csv_format': 'stowell',
            'max_files': 20  # Very minimal
        },
        {
            'name': 'chiffchaff', 
            'csv_path': os.path.join('data', 'external', 'csv', 'csv', 'chiffchaff-acrossyear-fg-tst.csv'),
            'audio_path': os.path.join('data', 'external', 'chiffchaff-fg', 'wav', 'chiffchaff-fg'),
            'csv_format': 'stowell',
            'max_files': 20  # Very minimal
        },
        {
            'name': 'tree_pipit',
            'csv_path': os.path.join('data', 'external', 'csv', 'csv', 'pipit-acrossyear-fg-tst.csv'),
            'audio_path': os.path.join('data', 'external', 'pipit-fg', 'wav', 'pipit-fg'),
            'csv_format': 'stowell',
            'max_files': 20  # Very minimal
        },
        {
            'name': 'little_penguin',
            'csv_path': os.path.join('data', 'external', 'dataset', 'dataset', 'littlepenguin-display_call-exhale', 'metadata.csv'),
            'audio_path': os.path.join('data', 'external', 'dataset', 'dataset', 'littlepenguin-display_call-exhale'),
            'csv_format': 'huang',
            'max_files': 50  # Slightly more to capture 2+ individuals
        },
        {
            'name': 'red_tailed_black_cockatoo',
            'csv_path': os.path.join('data', 'external', 'dataset', 'dataset', 'rtbc-call-types', 'begging', 'metadata.csv'),
            'audio_path': os.path.join('data', 'external', 'dataset', 'dataset', 'rtbc-call-types', 'begging'),
            'csv_format': 'huang',
            'max_files': 50  # Slightly more to capture 2+ individuals
        }
    ]
    
    # Evaluate each species with minimal data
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
    
    # Print minimal data summary
    evaluator.print_minimal_data_summary()
    
    return evaluator.results

if __name__ == "__main__":
    results = main()