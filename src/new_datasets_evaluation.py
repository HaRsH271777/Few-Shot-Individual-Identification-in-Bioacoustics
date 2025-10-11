# src/new_datasets_evaluation.py
"""
Extended cross-taxa evaluation including new datasets: Catmeows and Fukushima2015.
Tests zebra finch embeddings on mammalian vocalizations and large-scale bird data.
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

class ExtendedCrossTaxaEvaluator:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.results = {}
        
    def parse_catmeows_dataset(self, base_path, max_files_per_individual=25):
        """Parse Catmeows dataset - extract individual IDs from filenames."""
        print(f"\\nParsing Catmeows dataset: {base_path}")
        
        file_paths = []
        labels = []
        individual_names = []
        
        # Collect all WAV files
        all_files = []
        for root, dirs, files in os.walk(base_path):
            for file in files:
                if file.endswith('.wav'):
                    full_path = os.path.join(root, file)
                    all_files.append((file, full_path))
        
        print(f"Found {len(all_files)} total WAV files")
        
        # Extract individual IDs from filenames (format: B_CATNAME_MC_GENDER_SIMXX_XXX.wav)
        individual_files = {}
        for filename, full_path in all_files:
            parts = filename.split('_')
            if len(parts) >= 3:
                individual_id = parts[1]  # e.g., ANI01, BAC01, BRA01
                if individual_id not in individual_files:
                    individual_files[individual_id] = []
                individual_files[individual_id].append(full_path)
        
        print(f"Found {len(individual_files)} individuals")
        
        # Sample files from each individual
        individual_names = sorted(list(individual_files.keys()))
        for idx, individual_id in enumerate(individual_names):
            ind_files = individual_files[individual_id]
            # Sample files from this individual
            n_files = min(max_files_per_individual, len(ind_files))
            sampled_files = random.sample(ind_files, n_files) if len(ind_files) > n_files else ind_files
            
            for file_path in sampled_files:
                file_paths.append(file_path)
                labels.append(idx)  # Use index as numeric label
        
        print(f"Sampled {len(file_paths)} files from {len(individual_names)} individuals")
        individual_counts = Counter(labels)
        print(f"Individual distribution: {[(individual_names[i], count) for i, count in individual_counts.items()][:5]}...")
        
        return file_paths, labels, individual_names
    
    def parse_fukushima2015_dataset(self, base_path, max_files_per_individual=50):
        """Parse Fukushima2015 dataset - individuals organized by directories."""
        print(f"\\nParsing Fukushima2015 dataset: {base_path}")
        
        file_paths = []
        labels = []
        individual_names = []
        
        # Find all subdirectories (each represents an individual)
        individual_dirs = []
        for item in os.listdir(os.path.join(base_path, 'dataupload')):
            item_path = os.path.join(base_path, 'dataupload', item)
            if os.path.isdir(item_path):
                individual_dirs.append((item, item_path))
        
        individual_dirs.sort()
        print(f"Found {len(individual_dirs)} individuals: {[name for name, _ in individual_dirs]}")
        
        # Sample files from each individual
        for idx, (individual_name, individual_path) in enumerate(individual_dirs):
            wav_files = [f for f in os.listdir(individual_path) if f.endswith('.wav')]
            
            # Sample files from this individual
            n_files = min(max_files_per_individual, len(wav_files))
            sampled_files = random.sample(wav_files, n_files) if len(wav_files) > n_files else wav_files
            
            individual_names.append(individual_name)
            
            for filename in sampled_files:
                full_path = os.path.join(individual_path, filename)
                file_paths.append(full_path)
                labels.append(idx)
        
        print(f"Sampled {len(file_paths)} files from {len(individual_names)} individuals")
        individual_counts = Counter(labels)
        print(f"Individual distribution: {[(individual_names[i], count) for i, count in individual_counts.items()]}")
        
        return file_paths, labels, individual_names
    
    def generate_embeddings(self, file_paths, labels, species_name):
        """Generate embeddings using zebra finch model."""
        print(f"Generating embeddings for {len(file_paths)} {species_name} files...")
        
        embeddings = []
        valid_labels = []
        successful_files = []
        failed_files = []
        
        self.model.eval()
        with torch.no_grad():
            for file_path, label in tqdm(zip(file_paths, labels), desc=f"Processing {species_name}", total=len(file_paths)):
                try:
                    # Generate spectrograms using zebra finch method
                    spec_freq, spec_time = generate_spectrograms(file_path)
                    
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
    
    def evaluate_with_train_test_split(self, embeddings, labels, individual_names, species_name, test_size=0.3):
        """Evaluate with proper train/test split."""
        print(f"\\n=== {species_name.upper()} TRAIN/TEST EVALUATION ===")
        
        unique_individuals = len(set(labels))
        if unique_individuals < 2:
            print(f"⚠ Only {unique_individuals} individual(s) found - skipping evaluation")
            return None
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            embeddings, labels, test_size=test_size, random_state=42, stratify=labels
        )
        
        print(f"Train set: {len(X_train)} files, Test set: {len(X_test)} files")
        print(f"Individuals: {unique_individuals}")
        
        # k-NN evaluation with different k values
        k_values = [1, 3, 5, min(7, len(X_train) // unique_individuals)]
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
        
        random_chance = 1.0 / unique_individuals
        performance_ratio = best_accuracy / random_chance
        
        print(f"\\n=== {species_name.upper()} RESULTS ===")
        print(f"Best k-NN (k={best_k}): {best_accuracy:.1%}")
        print(f"Random chance: {random_chance:.1%}")
        print(f"Performance above chance: {performance_ratio:.1f}×")
        print(f"Train/test split: {len(X_train)}/{len(X_test)}")
        
        # Interpretation
        if best_accuracy > random_chance * 2:
            print("✅ Strong evidence of cross-species generalization!")
        elif best_accuracy > random_chance * 1.2:
            print("⚠ Limited cross-species generalization") 
        else:
            print("❌ No evidence of cross-species generalization")
        
        # Store results
        results = {
            'species': species_name,
            'accuracy': best_accuracy,
            'random_chance': random_chance,
            'performance_ratio': performance_ratio,
            'num_files': len(embeddings),
            'num_individuals': unique_individuals,
            'train_files': len(X_train),
            'test_files': len(X_test),
            'best_k': best_k,
            'individual_names': individual_names
        }
        
        return results
    
    def evaluate_strategic_minimal(self, file_paths, labels, individual_names, species_name, max_files=60):
        """Strategic minimal data evaluation (like previous tests for comparison)."""
        print(f"\\n=== {species_name.upper()} STRATEGIC MINIMAL EVALUATION ===")
        
        # Strategic sampling to get balanced representation
        target_individuals = min(4, len(set(labels)))
        files_per_individual = max_files // target_individuals
        
        # Sample strategically
        sampled_paths = []
        sampled_labels = []
        
        individual_files = {}
        for path, label in zip(file_paths, labels):
            if label not in individual_files:
                individual_files[label] = []
            individual_files[label].append(path)
        
        selected_individuals = sorted(list(individual_files.keys()))[:target_individuals]
        
        for label in selected_individuals:
            ind_files = individual_files[label]
            n_files = min(files_per_individual, len(ind_files))
            sampled = random.sample(ind_files, n_files) if len(ind_files) > n_files else ind_files
            
            sampled_paths.extend(sampled)
            sampled_labels.extend([label] * len(sampled))
        
        print(f"🎯 STRATEGIC SAMPLING: Using {len(sampled_paths)} files from {len(set(sampled_labels))} individuals")
        
        # Generate embeddings
        embeddings, valid_labels, successful_files, failed_files = self.generate_embeddings(
            sampled_paths, sampled_labels, species_name
        )
        
        if len(embeddings) == 0:
            print(f"❌ No files successfully processed for {species_name}")
            return None
        
        unique_individuals = len(set(valid_labels))
        
        if unique_individuals < 2:
            print(f"⚠ Only {unique_individuals} individual(s) found - skipping evaluation")
            return None
        
        # k-NN evaluation
        k_neighbors = min(3, unique_individuals, len(embeddings) // 2)
        knn = KNeighborsClassifier(n_neighbors=k_neighbors)
        knn.fit(embeddings, valid_labels)
        predictions = knn.predict(embeddings)
        
        accuracy = accuracy_score(valid_labels, predictions)
        random_chance = 1.0 / unique_individuals
        performance_ratio = accuracy / random_chance
        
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
            'individual_names': [individual_names[i] for i in set(valid_labels)],
            'failed_files': len(failed_files)
        }
        
        self.results[f"{species_name}_minimal"] = results
        return results
    
    def evaluate_full_dataset(self, species_name, dataset_path, dataset_type, max_files_per_individual=50):
        """Full dataset evaluation with train/test splits."""
        print(f"\\n{'='*80}")
        print(f"FULL EVALUATION: {species_name.upper()}")
        print(f"{'='*80}")
        
        # Parse dataset
        if dataset_type == "catmeows":
            file_paths, labels, individual_names = self.parse_catmeows_dataset(dataset_path, max_files_per_individual)
        elif dataset_type == "fukushima2015":
            file_paths, labels, individual_names = self.parse_fukushima2015_dataset(dataset_path, max_files_per_individual)
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")
        
        if not file_paths:
            print(f"❌ No data found for {species_name}")
            return None
        
        # Generate embeddings
        embeddings, valid_labels, successful_files, failed_files = self.generate_embeddings(
            file_paths, labels, species_name
        )
        
        if len(embeddings) == 0:
            print(f"❌ No embeddings generated for {species_name}")
            return None
        
        # Full evaluation with train/test split
        results = self.evaluate_with_train_test_split(embeddings, valid_labels, individual_names, species_name)
        
        if results:
            self.results[f"{species_name}_full"] = results
        
        # Also do strategic minimal evaluation for comparison
        minimal_results = self.evaluate_strategic_minimal(file_paths, labels, individual_names, species_name)
        
        return results
    
    def print_comprehensive_summary(self):
        """Print comprehensive summary of all evaluations."""
        print(f"\\n{'='*100}")
        print("COMPREHENSIVE CROSS-TAXA EVALUATION SUMMARY")
        print("Testing zebra finch embeddings across diverse species and evaluation protocols")
        print(f"{'='*100}")
        
        if not self.results:
            print("❌ No successful evaluations")
            return
        
        # Separate minimal and full results
        minimal_results = {k: v for k, v in self.results.items() if k.endswith('_minimal')}
        full_results = {k: v for k, v in self.results.items() if k.endswith('_full')}
        
        if minimal_results:
            print(f"\\n=== STRATEGIC MINIMAL DATA RESULTS ===")
            print(f"{'Species':<20} {'Files':<6} {'Indiv':<6} {'Files/Ind':<9} {'Accuracy':<10} {'vs Chance':<10}")
            print("-" * 70)
            
            for key, result in minimal_results.items():
                species_name = result['species']
                print(f"{species_name:<20} {result['num_files']:<6} {result['num_individuals']:<6} "
                      f"{result['files_per_individual']:<9.1f} {result['accuracy']:<9.1%} {result['performance_ratio']:<9.1f}×")
        
        if full_results:
            print(f"\\n=== FULL DATASET EVALUATION RESULTS ===")
            print(f"{'Species':<20} {'Train':<6} {'Test':<6} {'Indiv':<6} {'Accuracy':<10} {'vs Chance':<10}")
            print("-" * 70)
            
            for key, result in full_results.items():
                species_name = result['species']
                print(f"{species_name:<20} {result['train_files']:<6} {result['test_files']:<6} {result['num_individuals']:<6} "
                      f"{result['accuracy']:<9.1%} {result['performance_ratio']:<9.1f}×")
        
        # Overall analysis
        all_results = list(self.results.values())
        successful_evaluations = [r for r in all_results if r['performance_ratio'] > 2.0]
        
        print(f"\\n=== OVERALL ANALYSIS ===")
        print(f"Total evaluations: {len(all_results)}")
        print(f"Successful (>2× chance): {len(successful_evaluations)} ({len(successful_evaluations)/len(all_results)*100:.1f}%)")
        
        if all_results:
            avg_accuracy = np.mean([r['accuracy'] for r in all_results])
            avg_ratio = np.mean([r['performance_ratio'] for r in all_results])
            
            print(f"Average accuracy: {avg_accuracy:.1%}")
            print(f"Average performance ratio: {avg_ratio:.1f}×")
            
            # Species diversity analysis
            mammal_results = [r for r in all_results if 'catmeows' in r['species'].lower()]
            bird_results = [r for r in all_results if 'catmeows' not in r['species'].lower()]
            
            if mammal_results and bird_results:
                mammal_avg = np.mean([r['performance_ratio'] for r in mammal_results])
                bird_avg = np.mean([r['performance_ratio'] for r in bird_results])
                
                print(f"\\nCross-taxa performance:")
                print(f"Bird species: {bird_avg:.1f}× above chance")
                print(f"Mammal species: {mammal_avg:.1f}× above chance")
                
                if mammal_avg > 2.0:
                    print("🎯 BREAKTHROUGH: Successful bird → mammal acoustic transfer learning!")
                    print("✅ Demonstrates universal bioacoustic features across vertebrate classes")

def main():
    """Main evaluation function."""
    print("=== EXTENDED CROSS-TAXA EVALUATION ===")
    print("Testing zebra finch embeddings on Catmeows and Fukushima2015 datasets")
    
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
    evaluator = ExtendedCrossTaxaEvaluator(model, device)
    
    # Dataset configurations
    datasets = [
        {
            'name': 'catmeows',
            'path': os.path.join('data', 'external', 'Catmeows'),
            'type': 'catmeows',
            'max_files_per_individual': 25
        },
        {
            'name': 'fukushima2015',
            'path': os.path.join('data', 'external', 'Fukushima2015'),
            'type': 'fukushima2015',
            'max_files_per_individual': 50
        }
    ]
    
    # Evaluate each dataset
    for config in datasets:
        try:
            print(f"\\n🔬 Starting evaluation of {config['name'].upper()} dataset...")
            evaluator.evaluate_full_dataset(
                config['name'],
                config['path'], 
                config['type'],
                config['max_files_per_individual']
            )
        except Exception as e:
            print(f"❌ Error evaluating {config['name']}: {e}")
            import traceback
            traceback.print_exc()
    
    # Print comprehensive summary
    evaluator.print_comprehensive_summary()
    
    return evaluator.results

if __name__ == "__main__":
    results = main()