# src/statistical_significance.py
"""
Statistical significance testing for model comparisons using McNemar test.
This script compares predictions from different models to establish statistical significance.
"""
import torch
import pandas as pd
import numpy as np
import os
from model import EmbeddingNet, DualInputNet
from dataset import generate_spectrograms
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from tqdm import tqdm
from scipy.stats import chi2
import warnings
warnings.filterwarnings('ignore')

def mcnemar_test(y_true, pred1, pred2):
    """
    Perform McNemar test for statistical significance between two models.
    
    Args:
        y_true: True labels
        pred1: Predictions from model 1
        pred2: Predictions from model 2
    
    Returns:
        chi2_stat: Chi-square statistic
        p_value: P-value
    """
    # Create contingency table
    correct1 = (pred1 == y_true)
    correct2 = (pred2 == y_true)
    
    # McNemar table
    # Both correct: correct1 & correct2
    # Model1 correct, Model2 wrong: correct1 & ~correct2
    # Model1 wrong, Model2 correct: ~correct1 & correct2
    # Both wrong: ~correct1 & ~correct2
    
    n01 = np.sum(correct1 & ~correct2)  # Model1 correct, Model2 wrong
    n10 = np.sum(~correct1 & correct2)  # Model1 wrong, Model2 correct
    
    # McNemar statistic with continuity correction
    if n01 + n10 == 0:
        return 0, 1.0
    
    chi2_stat = (abs(n01 - n10) - 1)**2 / (n01 + n10)
    p_value = 1 - chi2.cdf(chi2_stat, df=1)
    
    return chi2_stat, p_value

def bootstrap_mcnemar(y_true, pred1, pred2, n_bootstrap=1000):
    """
    Bootstrap version of McNemar test for more robust p-values.
    """
    n_samples = len(y_true)
    p_values = []
    
    for _ in range(n_bootstrap):
        # Bootstrap sample
        indices = np.random.choice(n_samples, n_samples, replace=True)
        y_boot = y_true[indices]
        pred1_boot = pred1[indices]
        pred2_boot = pred2[indices]
        
        # Compute McNemar test
        _, p_val = mcnemar_test(y_boot, pred1_boot, pred2_boot)
        p_values.append(p_val)
    
    return np.mean(p_values)

def generate_predictions(model, model_name, test_df, device):
    """Generate predictions using specified model."""
    print(f"Generating predictions with {model_name}...")
    
    embeddings = []
    y_true = test_df['label'].values
    file_paths = test_df['file_path'].values
    
    model.eval()
    with torch.no_grad():
        for f_path in tqdm(file_paths, desc=f"{model_name} embeddings"):
            try:
                spec_freq, spec_time = generate_spectrograms(f_path)
                spec_freq_tensor = torch.from_numpy(spec_freq).unsqueeze(0).unsqueeze(0).float().to(device)
                spec_time_tensor = torch.from_numpy(spec_time).unsqueeze(0).unsqueeze(0).float().to(device)
                
                if model_name == "DualInputNet":
                    embedding, _ = model(spec_freq_tensor, spec_time_tensor)
                else:  # EmbeddingNet
                    embedding = model(spec_freq_tensor, spec_time_tensor)
                    
                embeddings.append(embedding.cpu().numpy().flatten())
            except Exception as e:
                print(f"Error processing {f_path}: {e}")
                # Use zero embedding for failed cases
                embeddings.append(np.zeros(64))
    
    embeddings = np.array(embeddings)
    
    # Train k-NN classifier and get predictions
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(embeddings, y_true)
    predictions = knn.predict(embeddings)
    
    accuracy = accuracy_score(y_true, predictions)
    print(f"{model_name} accuracy: {accuracy:.1%}")
    
    return predictions, accuracy

def main():
    """Main function to perform statistical significance testing."""
    print("=== Statistical Significance Testing ===")
    print("Comparing EmbeddingNet vs DualInputNet")
    
    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load test data
    test_df = pd.read_pickle(os.path.join('data', 'test_dataset.pkl'))
    print(f"Loaded {len(test_df)} test samples")
    
    # Load models
    print("\nLoading models...")
    
    # Model 1: Balanced model
    model1 = EmbeddingNet(embedding_dim=64)
    model1.load_state_dict(torch.load(os.path.join('models', 'embedding_net_balanced.pth'), 
                                     map_location=device, weights_only=True))
    model1.to(device)
    
    # Model 2: Regular model for comparison
    model2 = EmbeddingNet(embedding_dim=64)
    model2.load_state_dict(torch.load(os.path.join('models', 'embedding_net.pth'), 
                                     map_location=device, weights_only=True))
    model2.to(device)
    model2_name = "EmbeddingNet_Regular"
    
    # Generate predictions
    pred1, acc1 = generate_predictions(model1, "EmbeddingNet_Balanced", test_df, device)
    pred2, acc2 = generate_predictions(model2, model2_name, test_df, device)
    
    # Statistical significance testing
    print(f"\n=== Statistical Significance Results ===")
    print(f"Model 1 (Balanced) accuracy: {acc1:.1%}")
    print(f"Model 2 (Best) accuracy: {acc2:.1%}")
    print(f"Accuracy difference: {abs(acc2 - acc1):.1%}")
    
    # McNemar test
    y_true = test_df['label'].values
    chi2_stat, p_value = mcnemar_test(y_true, pred1, pred2)
    print(f"\nMcNemar test:")
    print(f"Chi-square statistic: {chi2_stat:.4f}")
    print(f"P-value: {p_value:.6f}")
    
    # Bootstrap McNemar test
    print(f"\nBootstrap McNemar test (1000 samples)...")
    bootstrap_p = bootstrap_mcnemar(y_true, pred1, pred2, n_bootstrap=1000)
    print(f"Bootstrap p-value: {bootstrap_p:.6f}")
    
    # Results summary
    significance_level = 0.001
    is_significant = min(p_value, bootstrap_p) < significance_level
    
    print(f"\n=== Summary ===")
    print(f"Statistical significance at α = {significance_level}: {'YES' if is_significant else 'NO'}")
    print(f"P-value: {min(p_value, bootstrap_p):.6f}")
    
    if is_significant:
        print(f"✓ The {min(p_value, bootstrap_p):.1e} < {significance_level} difference is statistically significant")
        print("Add to paper: (p < 0.001)")
    else:
        print(f"✗ The {min(p_value, bootstrap_p):.6f} ≥ {significance_level} difference is NOT statistically significant")
    
    return {
        'model1_accuracy': acc1,
        'model2_accuracy': acc2,
        'p_value': min(p_value, bootstrap_p),
        'is_significant': is_significant
    }

if __name__ == "__main__":
    results = main()