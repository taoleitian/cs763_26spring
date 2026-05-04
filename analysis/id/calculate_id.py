import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import numpy as np
import torch
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

def preprocess_data(data):
    """Preprocess data to handle potential issues."""
    # Check for NaN or inf values
    if np.any(np.isnan(data)) or np.any(np.isinf(data)):
        print("Warning: Data contains NaN or inf values. Replacing with 0.")
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Normalize data
    data = (data - np.mean(data, axis=0)) / (np.std(data, axis=0) + 1e-8)
    
    return data

def calculate_intrinsic_dimensionality_pca(data, thresholds=[0.85, 0.99]):
    """
    Calculate intrinsic dimensionality using PCA method with multiple thresholds.
    
    Parameters:
    -----------
    data : numpy.ndarray
        Input data matrix of shape (n_samples, n_features)
    thresholds : list
        List of cumulative explained variance thresholds
    
    Returns:
    --------
    id_estimates : dict
        Dictionary of ID estimates for different thresholds
    explained_variance_ratio : numpy.ndarray
        Explained variance ratio for each component
    """
    # Preprocess data
    data = preprocess_data(data)
    
    # Perform PCA
    pca = PCA()
    pca.fit(data)
    
    # Get explained variance ratio
    explained_variance_ratio = pca.explained_variance_ratio_
    
    # Calculate cumulative explained variance
    cumulative_variance = np.cumsum(explained_variance_ratio)
    
    # Find the number of components for each threshold
    id_estimates = {}
    for threshold in thresholds:
        id_estimates[threshold] = np.argmax(cumulative_variance >= threshold) + 1
    
    return id_estimates, explained_variance_ratio

def main():
    # Load the data
    data = np.load('/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/train_10k.npy')
    
    # Print data shape for debugging
    print(f"Original data shape: {data.shape}")
    
    # Reshape data to 2D: (n_samples, 4096)
    data = data.reshape(-1, 4096)
    print(f"Reshaped data shape: {data.shape}")
    
    try:
        # Calculate intrinsic dimensionality using PCA with multiple thresholds
        thresholds = [0.85, 0.99]
        id_estimates, explained_variance_ratio = calculate_intrinsic_dimensionality_pca(data, thresholds)
        
        # Plot the results
        plt.figure(figsize=(15, 5))
        
        # Plot 1: Explained variance ratio (log scale)
        plt.subplot(1, 3, 1)
        plt.semilogy(explained_variance_ratio[:100], 'o-')  # Plot first 100 components
        plt.xlabel('Principal Component')
        plt.ylabel('Explained Variance Ratio (log scale)')
        plt.title('Explained Variance Ratio')
        plt.grid(True)
        
        # Plot 2: Cumulative explained variance
        plt.subplot(1, 3, 2)
        cumulative_variance = np.cumsum(explained_variance_ratio)
        plt.plot(cumulative_variance[:100], 'o-')  # Plot first 100 components
        for threshold in thresholds:
            plt.axhline(y=threshold, color='r', linestyle='--', 
                       label=f'{threshold*100}% threshold')
            plt.axvline(x=id_estimates[threshold]-1, color='g', linestyle='--', 
                       label=f'ID ({threshold*100}%): {id_estimates[threshold]}')
        plt.xlabel('Principal Component')
        plt.ylabel('Cumulative Explained Variance')
        plt.title('Cumulative Explained Variance')
        plt.legend()
        plt.grid(True)
        
        # Plot 3: Scree plot
        plt.subplot(1, 3, 3)
        plt.plot(np.arange(1, 101), explained_variance_ratio[:100], 'o-')
        plt.xlabel('Principal Component')
        plt.ylabel('Explained Variance Ratio')
        plt.title('Scree Plot')
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('pca_id_estimation.png')
        plt.close()
        
        # Print results
        print("\nIntrinsic Dimensionality Estimates:")
        for threshold in thresholds:
            print(f"Threshold {threshold*100}%: {id_estimates[threshold]} components")
            print(f"Explained variance: {np.sum(explained_variance_ratio[:id_estimates[threshold]]):.4f}")
        
        # Print top 10 components' explained variance
        print("\nTop 10 components' explained variance:")
        for i in range(10):
            print(f"Component {i+1}: {explained_variance_ratio[i]:.4f}")
        
    except Exception as e:
        print(f"Error during calculation: {str(e)}")

if __name__ == "__main__":
    main() 