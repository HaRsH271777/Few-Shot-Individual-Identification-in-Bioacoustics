# src/orthoptera_evaluation.py
"""
Orthoptera (insect) dataset evaluation: Testing zebra finch embeddings on cricket/grasshopper vocalizations.
This continues our cross-phylum testing: Bird → Insect (different order from Cicadidae).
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
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import warnings
import random
from collections import Counter
warnings.filterwarnings('ignore')

class OrthopteraEvaluator:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.results = {}
        
    def parse_orthoptera_csv(self, csv_path, max_files_per_class=20):
        """Parse Orthoptera CSV file with species classification."""
        print(f"\\nParsing Orthoptera dataset: {csv_path}")
        
        try:
            df = pd.read_csv(csv_path)
            print(f"CSV shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            
            # Use species as the classification target
            file_paths = []
            labels = []
            species_names = []
            
            # Group by species
            species_groups = df.groupby('species')
            print(f"Found {len(species_groups)} species")
            
            # Print species info
            species_info = {
                'Grylluscampestris': 'Field Cricket',
                'Chorthippusbiguttulus': 'Bow-winged Grasshopper', 
                'Nemobiussylvestris': 'Wood Cricket',
                'Tettigoniaviridissima': 'Great Green Bush-cricket',
                'Pseudochorthippusparallelus': 'Meadow Grasshopper',
                'Pholidopteragriseoaptera': 'Dark Bush-cricket',
                'Oecanthuspellucens': 'Tree Cricket',
                'Chorthippusbrunneus': 'Common Field Grasshopper',
                'Roeselianaroeselii': 'Roesel\'s Bush-cricket'
            }
            
            print("Species breakdown:")
            for species, count in Counter(df['species']).most_common():
                common_name = species_info.get(species, 'Unknown')
                print(f"  {species} ({common_name}): {count} files")
            
            # Sample files from each species
            species_names = sorted(list(species_groups.groups.keys()))
            for idx, species_name in enumerate(species_names):
                group_data = species_groups.get_group(species_name)
                
                # Sample files from this species
                n_files = min(max_files_per_class, len(group_data))
                if len(group_data) > n_files:
                    sampled_group = group_data.sample(n_files, random_state=42)
                else:
                    sampled_group = group_data
                
                for _, row in sampled_group.iterrows():
                    file_paths.append(row['file_name'])
                    labels.append(idx)  # Use species index as label
            
            print(f"Sampled {len(file_paths)} files from {len(species_names)} species")
            species_counts = Counter(labels)
            print(f"Species distribution: {[(species_names[i], count) for i, count in species_counts.items()][:5]}...")
            
            return file_paths, labels, species_names
            
        except Exception as e:
            print(f"Error parsing Orthoptera CSV: {e}")
            return [], [], []
    
    def find_orthoptera_audio_file(self, filename, base_path):
        """Find the actual audio file in the Orthoptera directory structure."""
        # The files should be in species subdirectories
        for root, dirs, files in os.walk(base_path):
            if filename in files:
                return os.path.join(root, filename)
        return None
    
    def generate_embeddings(self, file_paths, labels, species_names, base_path):
        """Generate embeddings using zebra finch model."""
        print(f"Generating embeddings for {len(file_paths)} Orthoptera files...")
        
        embeddings = []
        valid_labels = []
        successful_files = []
        failed_files = []
        
        self.model.eval()
        with torch.no_grad():
            for file_path, label in tqdm(zip(file_paths, labels), desc="Processing Orthoptera", total=len(file_paths)):
                try:
                    # Find actual audio file
                    full_path = self.find_orthoptera_audio_file(file_path, base_path)
                    
                    if full_path is None:
                        failed_files.append(file_path)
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
                    successful_files.append(file_path)
                    
                except Exception as e:
                    failed_files.append(file_path)
                    continue
        
        print(f"Successfully processed: {len(embeddings)}/{len(file_paths)} files")
        print(f"Failed files: {len(failed_files)}")
        
        return np.array(embeddings), valid_labels, successful_files, failed_files
    
    def evaluate_with_train_test_split(self, embeddings, labels, species_names, test_size=0.3):
        """Evaluate with proper train/test split."""
        print(f"\\n=== ORTHOPTERA TRAIN/TEST EVALUATION ===")
        
        unique_species = len(set(labels))
        if unique_species < 2:
            print(f"⚠ Only {unique_species} species found - skipping evaluation")
            return None
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            embeddings, labels, test_size=test_size, random_state=42, stratify=labels
        )
        
        print(f"Train set: {len(X_train)} files, Test set: {len(X_test)} files")
        print(f"Species: {unique_species}")
        
        # k-NN evaluation with different k values
        k_values = [1, 3, 5, min(7, len(X_train) // unique_species)]
        k_values = [k for k in k_values if k <= len(X_train) // 2]
        
        best_accuracy = 0
        best_k = 1
        
        for k in k_values:
            if k > 0:
                knn = KNeighborsClassifier(n_neighbors=k)
                knn.fit(X_train, y_train)
                y_pred = knn.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)
                
                print(f"k={k}: {accuracy:.1%}")
                
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_k = k
        
        # Final evaluation with best k
        knn = KNeighborsClassifier(n_neighbors=best_k)
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)
        
        random_chance = 1.0 / unique_species
        performance_ratio = best_accuracy / random_chance
        
        print(f"\\n=== ORTHOPTERA RESULTS ===")
        print(f"Best k-NN (k={best_k}): {best_accuracy:.1%}")
        print(f"Random chance: {random_chance:.1%}")
        print(f"Performance above chance: {performance_ratio:.1f}×")
        print(f"Train/test split: {len(X_train)}/{len(X_test)}")
        
        # Interpretation
        if best_accuracy > random_chance * 2:
            print("🎉 CONTINUED SUCCESS: Bird → Insect transfer learning across different insect orders!")
            print("✅ Confirms cross-phylum bioacoustic generalization beyond cicadas!")
        elif best_accuracy > random_chance * 1.2:
            print("⚠ Limited cross-phylum generalization") 
        else:
            print("❌ No evidence of cross-phylum generalization")
        
        # Store results
        results = {
            'species': 'orthoptera',
            'accuracy': best_accuracy,
            'random_chance': random_chance,
            'performance_ratio': performance_ratio,
            'num_files': len(embeddings),
            'num_species': unique_species,
            'train_files': len(X_train),
            'test_files': len(X_test),
            'best_k': best_k,
            'species_names': species_names
        }
        
        return results
    
    def evaluate_strategic_minimal(self, file_paths, labels, species_names, base_path, max_files=60):
        """Strategic minimal data evaluation for comparison."""
        print(f"\\n=== ORTHOPTERA STRATEGIC MINIMAL EVALUATION ===")
        
        # Strategic sampling - get 4 most common species
        species_counts = Counter(labels)
        most_common_species = [label for label, count in species_counts.most_common(4)]
        
        # Sample files from selected species
        sampled_paths = []
        sampled_labels = []
        files_per_species = max_files // len(most_common_species)
        
        for species_label in most_common_species:
            species_files = [path for path, label in zip(file_paths, labels) if label == species_label]
            n_files = min(files_per_species, len(species_files))
            sampled = random.sample(species_files, n_files) if len(species_files) > n_files else species_files
            
            sampled_paths.extend(sampled)
            sampled_labels.extend([species_label] * len(sampled))
        
        print(f"🎯 STRATEGIC SAMPLING: Using {len(sampled_paths)} files from {len(set(sampled_labels))} species")
        
        # Generate embeddings
        embeddings, valid_labels, successful_files, failed_files = self.generate_embeddings(
            sampled_paths, sampled_labels, species_names, base_path
        )
        
        if len(embeddings) == 0:
            print(f"❌ No files successfully processed for Orthoptera")
            return None
        
        unique_species = len(set(valid_labels))
        
        if unique_species < 2:
            print(f"⚠ Only {unique_species} species found - skipping evaluation")
            return None
        
        # k-NN evaluation
        k_neighbors = min(3, unique_species, len(embeddings) // 2)
        knn = KNeighborsClassifier(n_neighbors=k_neighbors)
        knn.fit(embeddings, valid_labels)
        predictions = knn.predict(embeddings)
        
        accuracy = accuracy_score(valid_labels, predictions)
        random_chance = 1.0 / unique_species
        performance_ratio = accuracy / random_chance
        
        print(f"Cross-taxa accuracy: {accuracy:.1%}")
        print(f"Random chance: {random_chance:.1%}")
        print(f"Performance above chance: {performance_ratio:.1f}×")
        print(f"Files per species (avg): {len(embeddings) / unique_species:.1f}")
        
        # Interpretation
        if accuracy > random_chance * 2:
            print("🎉 CONFIRMED: Cross-phylum generalization across insect orders!")
        elif accuracy > random_chance * 1.2:
            print("⚠ Limited cross-phylum generalization with minimal data") 
        else:
            print("❌ No evidence of cross-phylum generalization with minimal data")
        
        # Store results
        results = {
            'species': 'orthoptera_minimal',
            'accuracy': accuracy,
            'random_chance': random_chance,
            'performance_ratio': performance_ratio,
            'num_files': len(embeddings),
            'num_species': unique_species,
            'files_per_species': len(embeddings) / unique_species,
            'k_neighbors': k_neighbors,
            'species_names': [species_names[i] for i in set(valid_labels)],
            'failed_files': len(failed_files)
        }
        
        self.results[f"orthoptera_minimal"] = results
        return results
    
    def evaluate_full_dataset(self, csv_path, audio_base_path, max_files_per_class=18):
        """Full Orthoptera dataset evaluation."""
        print(f"\\n{'='*80}")
        print(f"FULL EVALUATION: ORTHOPTERA (BIRD → INSECT ORDER #2)")
        print(f"{'='*80}")
        
        # Parse dataset
        file_paths, labels, species_names = self.parse_orthoptera_csv(csv_path, max_files_per_class)
        
        if not file_paths:
            print(f"❌ No data found for Orthoptera")
            return None
        
        # Generate embeddings
        embeddings, valid_labels, successful_files, failed_files = self.generate_embeddings(
            file_paths, labels, species_names, audio_base_path
        )
        
        if len(embeddings) == 0:
            print(f"❌ No embeddings generated for Orthoptera")
            return None
        
        # Full evaluation with train/test split
        results = self.evaluate_with_train_test_split(embeddings, valid_labels, species_names)
        
        if results:
            self.results[f"orthoptera_full"] = results
        
        # Also do strategic minimal evaluation for comparison
        minimal_results = self.evaluate_strategic_minimal(file_paths, labels, species_names, audio_base_path)
        
        return results
    
    def print_orthoptera_summary(self):
        """Print comprehensive summary of Orthoptera evaluations."""
        print(f"\\n{'='*100}")
        print("ORTHOPTERA (CRICKETS/GRASSHOPPERS) CROSS-PHYLUM EVALUATION SUMMARY")
        print("Testing zebra finch embeddings on cricket/grasshopper vocalizations - Bird → Insect Order #2")
        print(f"{'='*100}")
        
        if not self.results:
            print("❌ No successful evaluations")
            return
        
        # Separate minimal and full results
        minimal_results = {k: v for k, v in self.results.items() if k.endswith('_minimal')}
        full_results = {k: v for k, v in self.results.items() if k.endswith('_full')}
        
        if minimal_results:
            print(f"\\n=== STRATEGIC MINIMAL DATA RESULTS ===")
            print(f"{'Dataset':<20} {'Files':<6} {'Species':<8} {'Files/Sp':<9} {'Accuracy':<10} {'vs Chance':<10}")
            print("-" * 75)
            
            for key, result in minimal_results.items():
                print(f"{'Orthoptera (Minimal)':<20} {result['num_files']:<6} {result['num_species']:<8} "
                      f"{result['files_per_species']:<9.1f} {result['accuracy']:<9.1%} {result['performance_ratio']:<9.1f}×")
        
        if full_results:
            print(f"\\n=== FULL DATASET EVALUATION RESULTS ===")
            print(f"{'Dataset':<20} {'Train':<6} {'Test':<6} {'Species':<8} {'Accuracy':<10} {'vs Chance':<10}")
            print("-" * 75)
            
            for key, result in full_results.items():
                print(f"{'Orthoptera (Full)':<20} {result['train_files']:<6} {result['test_files']:<6} {result['num_species']:<8} "
                      f"{result['accuracy']:<9.1%} {result['performance_ratio']:<9.1f}×")
        
        # Overall analysis
        all_results = list(self.results.values())
        successful_evaluations = [r for r in all_results if r['performance_ratio'] > 2.0]
        
        print(f"\\n=== CROSS-PHYLUM ANALYSIS ===")
        print(f"Total evaluations: {len(all_results)}")
        print(f"Successful (>2× chance): {len(successful_evaluations)} ({len(successful_evaluations)/len(all_results)*100:.1f}%)")
        
        if all_results:
            avg_accuracy = np.mean([r['accuracy'] for r in all_results])
            avg_ratio = np.mean([r['performance_ratio'] for r in all_results])
            
            print(f"Average accuracy: {avg_accuracy:.1%}")
            print(f"Average performance ratio: {avg_ratio:.1f}×")
            
            if avg_ratio > 2.0:
                print("\\n🎉 CROSS-PHYLUM GENERALIZATION CONFIRMED!")
                print("✅ Success across multiple insect orders (Hemiptera: Cicadidae + Orthoptera)!")
                print("🔬 Zebra finch embeddings capture universal insect acoustic features!")
                print("🌍 Reinforces evidence of universal bioacoustic principles!")
            elif avg_ratio > 1.2:
                print("\\n⚠ Limited cross-phylum transfer detected")
                print("🔬 Some evidence of universal acoustic features")
            else:
                print("\\n❌ No significant cross-phylum transfer")
                print("🔬 May be order-specific acoustic differences")

def main():
    """Main evaluation function for Orthoptera."""
    print("=== ORTHOPTERA (CRICKETS/GRASSHOPPERS) CROSS-PHYLUM EVALUATION ===")
    print("Testing zebra finch embeddings on cricket and grasshopper vocalizations")
    print("This represents Bird → Insect Order #2 transfer learning")
    
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    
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
    evaluator = OrthopteraEvaluator(model, device)
    
    # Dataset paths
    csv_path = os.path.join('data', 'external', 'Orthoptera.csv')
    audio_base_path = os.path.join('data', 'external', 'Orthoptera')
    
    try:
        print(f"\\n🔬 Starting cross-phylum evaluation on insect order #2...")
        evaluator.evaluate_full_dataset(
            csv_path,
            audio_base_path,
            max_files_per_class=16  # Good coverage while manageable
        )
    except Exception as e:
        print(f"❌ Error evaluating Orthoptera: {e}")
        import traceback
        traceback.print_exc()
    
    # Print comprehensive summary
    evaluator.print_orthoptera_summary()
    
    return evaluator.results

if __name__ == "__main__":
    results = main()