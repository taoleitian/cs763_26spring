import os
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm
import argparse
import random
import faiss
from sklearn.model_selection import train_test_split

# Check if GPU version of Faiss is available
try:
    import faiss.contrib.torch_utils
    res = faiss.StandardGpuResources()  # Use standard GPU resources
    use_gpu_faiss = torch.cuda.is_available()
    print(f"Faiss GPU support: {'Available' if use_gpu_faiss else 'Not Available'}")
except ImportError:
    use_gpu_faiss = False
    print("Faiss GPU support Not Available, will use CPU version")

# Import BradleyTerry model and dataset
from train_bt_reward_model import RewardModel, bradley_terry_loss, BradleyTerryDataset

def set_seed(seed=1000):
    """
    Set random seed to ensure reproducibility
    
    Parameters:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"Random seed set to {seed} to ensure reproducibility")

def compute_transfer_vectors_similarity(positive_features, negative_features, output_dir="transfer_similarity_analysis"):
    """
    Calculate cosine similarity between all transfer vectors
    
    Parameters:
        positive_features: Positive example features
        negative_features: Negative example features
        output_dir: Output directory
        
    Returns:
        transfer_vectors: Transfer vectors
        cosine_similarities: Cosine similarity matrix
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate transfer vectors (pos - neg)
    print("Calculating transfer vectors in training set...")
    transfer_vectors = positive_features - negative_features
    
    # Normalize transfer vectors to calculate cosine similarity
    transfer_vectors_norm = np.linalg.norm(transfer_vectors, axis=1, keepdims=True)
    transfer_vectors_normalized = transfer_vectors / transfer_vectors_norm
    
    # Create Faiss index for fast nearest neighbor search
    print("Creating Faiss index for calculating cosine similarity...")
    dim = transfer_vectors_normalized.shape[1]
    

    index = faiss.IndexFlatIP(dim)  # Use inner product to calculate cosine similarity (vectors are normalized)
    
    index.add(transfer_vectors_normalized)
    
    # Calculate cosine similarity between all transfer vectors
    print("Calculating cosine similarity between all transfer vectors...")
    similarities, _ = index.search(transfer_vectors_normalized, index.ntotal)
    print("Index completed...")
    # Calculate statistics
    mean_similarity = np.mean(similarities)
    median_similarity = np.median(similarities)
    min_similarity = np.min(similarities)
    max_similarity = np.max(similarities)
    
    # Save results
    with open(f'{output_dir}/transfer_similarity_stats.txt', 'w') as f:
        f.write("Transfer Vector similarity statistics\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Number of samples: {len(transfer_vectors)}\n")
        f.write(f"Average cosine similarity: {mean_similarity:.4f}\n")
        f.write(f"Median cosine similarity: {median_similarity:.4f}\n")
        f.write(f"Minimum cosine similarity: {min_similarity:.4f}\n")
        f.write(f"Maximum cosine similarity: {max_similarity:.4f}\n")
    
    # Plot cosine similarity histogram
    plt.figure(figsize=(10, 6))
    plt.hist(similarities.flatten(), bins=50, alpha=0.7)
    plt.axvline(mean_similarity, color='r', linestyle='--', label=f'Average: {mean_similarity:.4f}')
    plt.axvline(median_similarity, color='g', linestyle='--', label=f'Median: {median_similarity:.4f}')
    plt.xlabel('Cosine Similarity')
    plt.ylabel('Frequency')
    plt.title('Transfer Vector cosine similarity distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_dir}/transfer_similarity_histogram.png', dpi=300)
    
    print(f"Transfer vector similarity statistics results saved to '{output_dir}/transfer_similarity_stats.txt'")
    print(f"Transfer vector similarity histogram saved to '{output_dir}/transfer_similarity_histogram.png'")
    
    return transfer_vectors, similarities

def cluster_transfer_vectors(transfer_vectors, n_clusters=5, output_dir="transfer_clusters"):
    """
    Perform clustering analysis on transfer vectors
    
    Parameters:
        transfer_vectors: Transfer vectors
        n_clusters: Number of clusters
        output_dir: Output directory
        
    Returns:
        cluster_labels: Cluster labels for each transfer vector
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Normalize transfer vectors
    transfer_vectors_norm = np.linalg.norm(transfer_vectors, axis=1, keepdims=True)
    transfer_vectors_normalized = transfer_vectors / transfer_vectors_norm
    
    # Use Faiss for K-means clustering
    print(f"Using K-means for clustering transfer vectors (k={n_clusters})...")
    dim = transfer_vectors_normalized.shape[1]
    kmeans = faiss.Kmeans(dim, n_clusters, niter=100, verbose=True)
    kmeans.train(transfer_vectors_normalized)
    
    # Get cluster labels for each sample
    _, cluster_labels = kmeans.index.search(transfer_vectors_normalized, 1)
    cluster_labels = cluster_labels.flatten()
    
    # Calculate number of samples in each cluster
    cluster_counts = np.bincount(cluster_labels, minlength=n_clusters)
    
    # Calculate center point of each cluster with other cluster center points
    centroids = kmeans.centroids
    centroid_similarities = np.dot(centroids, centroids.T)
    
    # Save clustering results
    with open(f'{output_dir}/cluster_stats.txt', 'w') as f:
        f.write("Transfer Vector clustering statistics\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Number of clusters: {n_clusters}\n")
        f.write("Number of samples in each cluster:\n")
        for i in range(n_clusters):
            f.write(f"   Cluster {i}: {cluster_counts[i]} samples\n")
        
        f.write("\nCosine similarity between cluster centroids:\n")
        for i in range(n_clusters):
            for j in range(i+1, n_clusters):
                f.write(f"   Cluster {i} and Cluster {j}: {centroid_similarities[i, j]:.4f}\n")
    
    # Plot cluster sample distribution
    plt.figure(figsize=(10, 6))
    plt.bar(range(n_clusters), cluster_counts)
    plt.xlabel('Cluster ID')
    plt.ylabel('Number of Samples')
    plt.title('Number of Samples in Each Cluster')
    plt.xticks(range(n_clusters))
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_dir}/cluster_distribution.png', dpi=300)
    
    print(f"Cluster statistics results saved to '{output_dir}/cluster_stats.txt'")
    print(f"Cluster distribution plot saved to '{output_dir}/cluster_distribution.png'")
    
    return cluster_labels

class SimilarityBasedDataset(Dataset):
    """
    Similarity-based dataset
    Can select samples based on transfer vector similarity
    """
    def __init__(self, positive_features, negative_features, similarity_matrix, selection_mode='most_similar', ratio=0.01, percentile=None):
        """
        Initialize dataset
        
        Parameters:
            positive_features: Positive example features
            negative_features: Negative example features
            similarity_matrix: Similarity matrix
            selection_mode: Selection mode, can be 'most_similar', 'most_different', 'percentile' or 'random'
            ratio: Sample selection ratio
            percentile: Similarity percentile, used for 'percentile' mode, range 0-100
        """
        self.positive_features = positive_features
        self.negative_features = negative_features
        
        # Ensure equal number of positive and negative examples
        assert len(positive_features) == len(negative_features), "Number of positive and negative examples must be equal"
        
        # Calculate average similarity for each sample
        n_samples = len(positive_features)
        avg_similarities = np.mean(similarity_matrix, axis=1)
        
        # Select samples based on selection mode
        if selection_mode == 'most_similar':
            # Select samples with highest average similarity
            n_select = int(n_samples * ratio)
            selected_indices = np.argsort(avg_similarities)[-n_select:]
        elif selection_mode == 'most_different':
            # Select samples with lowest average similarity
            n_select = int(n_samples * ratio)
            selected_indices = np.argsort(avg_similarities)[:n_select]
        elif selection_mode == 'percentile':
            # Select samples based on similarity percentile
            assert percentile is not None, "Must specify percentile parameter when using 'percentile' mode"
            assert 0 <= percentile <= 100, "percentile must be in range 0-100"
            
            # Calculate similarity percentile thresholds
            lower_threshold = np.percentile(avg_similarities, percentile - 5 if percentile >= 5 else 0)
            upper_threshold = np.percentile(avg_similarities, percentile + 5 if percentile <= 95 else 100)
            
            # Select samples with similarity within threshold range
            selected_indices = np.where((avg_similarities >= lower_threshold) & 
                                        (avg_similarities <= upper_threshold))[0]
            
            # If too many samples selected, randomly sample a subset
            n_select = int(n_samples * ratio)
            if len(selected_indices) > n_select:
                selected_indices = np.random.choice(selected_indices, n_select, replace=False)
        else:
            # Randomly select samples
            n_select = int(n_samples * ratio)
            selected_indices = np.random.choice(n_samples, n_select, replace=False)
        
        self.indices = selected_indices.tolist()
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        index = self.indices[idx]
        return self.positive_features[index], self.negative_features[index]

def evaluate_best_of_n(model, test_features, scores=None, output_dir="best_of_n_results"):
    """
    Evaluate best-of-n accuracy, only focus on top1 results
    
    Parameters:
        model: Trained reward model
        test_features: Test set features, shape [n_samples, n_responses, dim]
        scores: Score array, shape [n_samples, n_responses], value 0 or 1, indicating whether each response is positive
        output_dir: Output directory
    
    Returns:
        results: Dictionary containing evaluation metrics
    """
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    # Ensure input data is float32 type
    test_features = test_features.astype(np.float32)
    
    n_samples, n_responses, feature_dim = test_features.shape
    print(f"Number of samples: {n_samples}, Number of responses per sample: {n_responses}, Feature dimension: {feature_dim}")
    
    if scores is None:
        print("Scores not provided, assuming first response is positive and others are negative")
        scores = np.zeros((n_samples, n_responses), dtype=int)
        scores[:, 0] = 1
    else:
        print(f"Using provided scores, shape: {scores.shape}")
    
    all_rewards = []
    
    print("Calculating reward values for all responses...")
    for i in tqdm(range(n_samples)):
        sample_rewards = []
        for j in range(n_responses):
            feature = test_features[i, j]
            with torch.no_grad():
                reward = model(torch.tensor(feature, dtype=torch.float32).unsqueeze(0).to(device)).item()
            sample_rewards.append(reward)
        all_rewards.append(sample_rewards)
    
    all_rewards = np.array(all_rewards)
    
    n = 1
    print(f"Evaluating best-of-{n}...")
    
    correct_count = 0
    for i in range(n_samples):
        sample_rewards = all_rewards[i]
        sample_scores = scores[i]
        reward_score_pairs = list(zip(sample_rewards, sample_scores))
        sorted_pairs = sorted(reward_score_pairs, key=lambda x: x[0], reverse=True)
        top_n = sorted_pairs[:n]
        if any(score == 1 for _, score in top_n):
            correct_count += 1
    
    accuracy = correct_count / n_samples
    
    results = {
        'accuracy': accuracy,
        'correct_count': correct_count,
        'total_count': n_samples
    }

    print(f"Best-of-{n} Accuracy: {accuracy:.4f}")
    
    return results

def train_and_evaluate_model(train_positive, train_negative, test_positive, test_negative, 
                            similarity_matrix=None, selection_mode=None, ratio=0.01,
                            batch_size=64, epochs=10, lr=1e-4, hidden_dim=256, dropout_rate=0.01,
                            percentile=None, output_dir="similarity_analysis_results"):
    """
    Train and evaluate model, can select training samples based on similarity
    
    Parameters:
        train_positive: Training set positive features
        train_negative: Training set negative features
        test_positive: Test set positive features
        test_negative: Test set negative features
        similarity_matrix: Similarity matrix, if None use all samples
        selection_mode: Selection mode, can be 'most_similar', 'most_different', 'percentile' or None
        ratio: Sample selection ratio
        batch_size: Batch size
        epochs: Training epochs
        lr: Learning rate
        hidden_dim: Hidden layer dimension
        dropout_rate: Dropout rate
        percentile: Similarity percentile, used for 'percentile' mode
        output_dir: Output directory
        
    Returns:
        accuracy: Test set accuracy
        model: Trained model
        final_loss: Final training loss
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Prepare dataset
    if similarity_matrix is not None and selection_mode is not None:
        # Use similarity-based dataset
        train_dataset = SimilarityBasedDataset(
            train_positive, train_negative, similarity_matrix, selection_mode, ratio, percentile
        )
        if selection_mode == 'percentile':
            dataset_desc = f"{selection_mode}_{percentile}"
        else:
            dataset_desc = f"{selection_mode}_{int(ratio*100)}pct"
    else:
        # Use all samples
        train_dataset = BradleyTerryDataset(train_positive, train_negative)
        dataset_desc = "all_samples"
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Create model
    input_dim = train_positive.shape[1]
    model = RewardModel(input_dim, hidden_dim, dropout_rate).to(device)
    
    # Define optimizer
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Train model
    train_losses = []
    
    print(f"Starting training ({dataset_desc}), {epochs} epochs, {len(train_loader)} batches per epoch")
    
    for epoch in range(epochs):
        # Training stage
        model.train()
        train_loss = 0.0
        
        for pos_inputs, neg_inputs in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            pos_inputs, neg_inputs = pos_inputs.to(device), neg_inputs.to(device)
            
            # Forward propagation
            reward_pos = model(pos_inputs)
            reward_neg = model(neg_inputs)
            
            # Calculate loss
            loss = bradley_terry_loss(reward_pos, reward_neg)
            
            # Backpropagation and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * pos_inputs.size(0)
        
        train_loss /= len(train_dataset)
        train_losses.append(train_loss)
        
        print(f"Epoch {epoch+1}/{epochs} - Training loss: {train_loss:.4f}")
    
    # Get final training loss
    final_loss = train_losses[-1]
    
    # Plot loss curve
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Training loss curve ({dataset_desc})')
    plt.grid(True)
    plt.savefig(f"{output_dir}/loss_curve_{dataset_desc}.png", dpi=300)
    plt.close()
    
    # Evaluate model - Use best-of-n evaluation method
    print(f"Evaluating model on test set ({dataset_desc}), using best-of-n method...")
    
    # Prepare test data, combine positive and negative examples into [n_samples, 2, dim] shape
    n_test_samples = len(test_positive)
    test_features = np.zeros((n_test_samples, 2, test_positive.shape[1]), dtype=np.float32)
    test_features[:, 0, :] = test_positive  # First response is positive
    test_features[:, 1, :] = test_negative  # Second response is negative
    
    # Create scores array, mark positive as 1, negative as 0
    scores = np.zeros((n_test_samples, 2), dtype=int)
    scores[:, 0] = 1  # First response is positive
    
    # Use best-of-n evaluation
    best_of_n_results = evaluate_best_of_n(
        model, 
        test_features, 
        scores=scores,
        output_dir=os.path.join(output_dir, f"best_of_n_{dataset_desc}")
    )
    
    accuracy = best_of_n_results['accuracy']
    
    print(f"Test set best-of-n accuracy ({dataset_desc}): {accuracy:.4f}")
    
    # Save results
    with open(f"{output_dir}/evaluation_results_{dataset_desc}.txt", 'w') as f:
        f.write(f"Dataset: {dataset_desc}\n")
        f.write(f"Number of training samples: {len(train_dataset)}\n")
        f.write(f"Number of test samples: {len(test_positive)}\n")
        f.write(f"Final training loss: {final_loss:.4f}\n")
        f.write(f"Test set best-of-n accuracy: {accuracy:.4f}\n")
    
    return accuracy, model, final_loss

def analyze_similarity_impact(train_positive, train_negative, test_positive, test_negative, 
                             similarity_matrix, ratios=[0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0],
                             output_dir="similarity_impact_analysis"):
    """
    Analyze transfer vector similarity impact on model performance
    
    Parameters:
        train_positive: Training set positive features
        train_negative: Training set negative features
        test_positive: Test set positive features
        test_negative: Test set negative features
        similarity_matrix: Similarity matrix
        ratios: Different sample ratios, default 10 different percentages
        output_dir: Output directory
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Store results for different settings
    results = {
        'most_similar': {
            'accuracy': [],
            'final_loss': []
        },
        'most_different': {
            'accuracy': [],
            'final_loss': []
        },
        'random': {
            'accuracy': [],
            'final_loss': []
        }
    }
    
    # Perform experiment for each ratio
    for ratio in ratios:
        print(f"\n=== Training with {ratio*100}% of samples ===")
        
        # Use most similar samples
        print("\nUsing most similar samples...")
        acc_similar, model_similar, final_loss_similar = train_and_evaluate_model(
            train_positive, train_negative, test_positive, test_negative,
            similarity_matrix, 'most_similar', ratio,
            output_dir=os.path.join(output_dir, f"ratio_{int(ratio*100)}")
        )
        results['most_similar']['accuracy'].append(acc_similar)
        results['most_similar']['final_loss'].append(final_loss_similar)
        
        # Use least similar samples
        print("\nUsing least similar samples...")
        acc_different, model_different, final_loss_different = train_and_evaluate_model(
            train_positive, train_negative, test_positive, test_negative,
            similarity_matrix, 'most_different', ratio,
            output_dir=os.path.join(output_dir, f"ratio_{int(ratio*100)}")
        )
        results['most_different']['accuracy'].append(acc_different)
        results['most_different']['final_loss'].append(final_loss_different)
        
        # Use random samples
        print("\nUsing random samples...")
        acc_random, model_random, final_loss_random = train_and_evaluate_model(
            train_positive, train_negative, test_positive, test_negative,
            None, None, ratio,
            output_dir=os.path.join(output_dir, f"ratio_{int(ratio*100)}")
        )
        results['random']['accuracy'].append(acc_random)
        results['random']['final_loss'].append(final_loss_random)
    
    # Calculate variance
    variance_similar_acc = np.var(results['most_similar']['accuracy'])
    variance_different_acc = np.var(results['most_different']['accuracy'])
    variance_random_acc = np.var(results['random']['accuracy'])
    
    variance_similar_loss = np.var(results['most_similar']['final_loss'])
    variance_different_loss = np.var(results['most_different']['final_loss'])
    variance_random_loss = np.var(results['random']['final_loss'])
    
    # Plot comparison - Accuracy
    plt.figure(figsize=(12, 8))
    plt.plot(ratios, results['most_similar']['accuracy'], 'o-', label='Most Similar Samples')
    plt.plot(ratios, results['most_different']['accuracy'], 's-', label='Least Similar Samples')
    plt.plot(ratios, results['random']['accuracy'], '^-', label='Random Samples')
    plt.xlabel('Sample Ratio')
    plt.ylabel('Test Set Best-of-N Accuracy')
    plt.title('Transfer Vector Similarity Impact on Model Performance (Best-of-N Evaluation)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{output_dir}/similarity_impact_accuracy.png", dpi=300)
    
    # Plot comparison - Training loss
    plt.figure(figsize=(12, 8))
    plt.plot(ratios, results['most_similar']['final_loss'], 'o-', label='Most Similar Samples')
    plt.plot(ratios, results['most_different']['final_loss'], 's-', label='Least Similar Samples')
    plt.plot(ratios, results['random']['final_loss'], '^-', label='Random Samples')
    plt.xlabel('Sample Ratio')
    plt.ylabel('Final Training Loss')
    plt.title('Transfer Vector Similarity Impact on Training Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{output_dir}/similarity_impact_loss.png", dpi=300)
    
    # Save results
    with open(f"{output_dir}/similarity_impact_results.txt", 'w') as f:
        f.write("Transfer Vector Similarity Impact on Model Performance\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Accuracy results:\n")
        f.write("Sample Ratio\tMost Similar Samples\tLeast Similar Samples\tRandom Samples\n")
        for i, ratio in enumerate(ratios):
            f.write(f"{ratio:.2f}\t{results['most_similar']['accuracy'][i]:.4f}\t{results['most_different']['accuracy'][i]:.4f}\t{results['random']['accuracy'][i]:.4f}\n")
        
        f.write("\nTraining loss results:\n")
        f.write("Sample Ratio\tMost Similar Samples\tLeast Similar Samples\tRandom Samples\n")
        for i, ratio in enumerate(ratios):
            f.write(f"{ratio:.2f}\t{results['most_similar']['final_loss'][i]:.4f}\t{results['most_different']['final_loss'][i]:.4f}\t{results['random']['final_loss'][i]:.4f}\n")
        
        f.write("\nVariance statistics:\n")
        f.write(f"Most Similar Samples Accuracy Variance: {variance_similar_acc:.6f}\n")
        f.write(f"Least Similar Samples Accuracy Variance: {variance_different_acc:.6f}\n")
        f.write(f"Random Samples Accuracy Variance: {variance_random_acc:.6f}\n")
        
        f.write(f"Most Similar Samples Training Loss Variance: {variance_similar_loss:.6f}\n")
        f.write(f"Least Similar Samples Training Loss Variance: {variance_different_loss:.6f}\n")
        f.write(f"Random Samples Training Loss Variance: {variance_random_loss:.6f}\n")
    
    print(f"Similarity Impact Analysis results saved to '{output_dir}/similarity_impact_results.txt'")
    print(f"Similarity Impact Accuracy Comparison Plot saved to '{output_dir}/similarity_impact_accuracy.png'")
    print(f"Similarity Impact Training Loss Comparison Plot saved to '{output_dir}/similarity_impact_loss.png'")
    
    return results

def analyze_similarity_percentiles(train_positive, train_negative, test_positive, test_negative, 
                                 similarity_matrix, percentiles=[0, 10, 20, 30, 40, 50, 60, 70, 80, 90],
                                 ratio=0.1, output_dir="similarity_percentiles_analysis"):
    """
    Divide samples based on similarity percentile, analyze different similarity intervals on model performance
    
    Parameters:
        train_positive: Training set positive features
        train_negative: Training set negative features
        test_positive: Test set positive features
        test_negative: Test set negative features
        similarity_matrix: Similarity matrix
        percentiles: Similarity percentile list, default 10 percentiles
        ratio: Sample ratio for each percentile interval
        output_dir: Output directory
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Store results for different percentiles
    results = {
        'percentile': percentiles,
        'accuracy': [],
        'final_loss': []
    }
    
    # Calculate average similarity for each sample, for visualization
    avg_similarities = np.mean(similarity_matrix, axis=1)
    
    # Perform experiment for each percentile
    for percentile in percentiles:
        print(f"\n=== Training with samples from similarity percentile {percentile} ===")
        
        # Use samples from specified percentile
        acc, model, final_loss = train_and_evaluate_model(
            train_positive, train_negative, test_positive, test_negative,
            similarity_matrix, 'percentile', ratio, percentile=percentile,
            output_dir=os.path.join(output_dir, f"percentile_{percentile}")
        )
        results['accuracy'].append(acc)
        results['final_loss'].append(final_loss)
    
    # Calculate variance
    variance_acc = np.var(results['accuracy'])
    variance_loss = np.var(results['final_loss'])
    
    # Plot comparison - Accuracy
    plt.figure(figsize=(12, 8))
    plt.plot(percentiles, results['accuracy'], 'o-')
    plt.xlabel('Similarity Percentile')
    plt.ylabel('Test Set Best-of-N Accuracy')
    plt.title('Similarity Percentile Impact on Model Performance (Best-of-N Evaluation)')
    plt.grid(True)
    plt.savefig(f"{output_dir}/percentile_impact_accuracy.png", dpi=300)
    
    # Plot comparison - Training loss
    plt.figure(figsize=(12, 8))
    plt.plot(percentiles, results['final_loss'], 'o-')
    plt.xlabel('Similarity Percentile')
    plt.ylabel('Final Training Loss')
    plt.title('Similarity Percentile Impact on Training Loss')
    plt.grid(True)
    plt.savefig(f"{output_dir}/percentile_impact_loss.png", dpi=300)
    
    # Plot similarity distribution graph, and mark each percentile
    plt.figure(figsize=(12, 8))
    plt.hist(avg_similarities, bins=50, alpha=0.7)
    for p in percentiles:
        p_value = np.percentile(avg_similarities, p)
        plt.axvline(p_value, color='r', linestyle='--', alpha=0.5)
        plt.text(p_value, 0, f'{p}%', rotation=90, verticalalignment='bottom')
    plt.xlabel('Average Similarity')
    plt.ylabel('Frequency')
    plt.title('Transfer Vector Average Similarity Distribution and Percentiles')
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{output_dir}/similarity_distribution_percentiles.png", dpi=300)
    
    # Save results
    with open(f"{output_dir}/percentile_impact_results.txt", 'w') as f:
        f.write("Similarity Percentile Impact on Model Performance\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Accuracy results:\n")
        f.write("Percentile\tAccuracy\tTraining Loss\n")
        for i, p in enumerate(percentiles):
            f.write(f"{p}\t{results['accuracy'][i]:.4f}\t{results['final_loss'][i]:.4f}\n")
        
        f.write("\nVariance statistics:\n")
        f.write(f"Accuracy Variance: {variance_acc:.6f}\n")
        f.write(f"Training Loss Variance: {variance_loss:.6f}\n")
    
    print(f"Percentile Impact Analysis results saved to '{output_dir}/percentile_impact_results.txt'")
    print(f"Percentile Impact Accuracy Comparison Plot saved to '{output_dir}/percentile_impact_accuracy.png'")
    print(f"Percentile Impact Training Loss Comparison Plot saved to '{output_dir}/percentile_impact_loss.png'")
    print(f"Similarity Distribution and Percentiles Plot saved to '{output_dir}/similarity_distribution_percentiles.png'")
    
    return results

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Analyze Transfer Vector Similarity and MLP Training Effect')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--output_dir', type=str, default='transfer_vector_analysis', help='Output directory')
    parser.add_argument('--n_clusters', type=int, default=5, help='Number of clusters')
    parser.add_argument('--analyze_ratios', action='store_true', help='Analyze different sample ratios')
    parser.add_argument('--analyze_percentiles', action='store_true', help='Analyze different similarity percentiles')
    parser.add_argument('--ratios', type=str, default='0.01,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0', help='Sample ratios, comma separated')
    parser.add_argument('--percentiles', type=str, default='0,10,20,30,40,50,60,70,80,90', help='Similarity percentiles, comma separated')
    parser.add_argument('--percentile_ratio', type=float, default=0.1, help='Sample ratio for percentile analysis')
    args = parser.parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load feature files
    print("Loading feature files...")
    
    # Load merged feature files
    train_features = np.load('/nobackup2/taoleitian/rm/embeddings/qwen_instruct/train_10K_AceMath.npy')
    test_features = np.load('/nobackup2/taoleitian/rm/embeddings/qwen_instruct/test_2K_MathQwen25.npy')
    
    print(f"Training set feature shape: {train_features.shape}")
    print(f"Test set feature shape: {test_features.shape}")
    
    # Separate positive and negative examples from merged features
    train_positive_features = train_features[:, 0, :, :]  # Extract all training set positives
    train_negative_features = train_features[:, 1, :, :]  # Extract all training set negatives
    
    test_positive_features = test_features[:, 0, :, :]  # Extract all test set positives
    test_negative_features = test_features[:, 1, :, :]  # Extract all test set negatives
    
    # Get last layer features
    last_layer_idx = -1
    
    train_positive_last_layer = train_positive_features[:, last_layer_idx, :]
    train_negative_last_layer = train_negative_features[:, last_layer_idx, :]
    test_positive_last_layer = test_positive_features[:, last_layer_idx, :]
    test_negative_last_layer = test_negative_features[:, last_layer_idx, :]
    
    print(f"Using last layer (layer {last_layer_idx}) features for calculation")
    
    # Calculate similarity between transfer vectors
    transfer_vectors, similarity_matrix = compute_transfer_vectors_similarity(
        train_positive_last_layer, 
        train_negative_last_layer,
        output_dir=os.path.join(args.output_dir, "similarity_analysis")
    )
    
    # Perform clustering analysis on transfer vectors
    cluster_labels = cluster_transfer_vectors(
        transfer_vectors,
        n_clusters=args.n_clusters,
        output_dir=os.path.join(args.output_dir, "cluster_analysis")
    )
    
    # Analyze different sample ratio impacts
    if args.analyze_ratios:
        ratios = [float(r) for r in args.ratios.split(',')]
        analyze_similarity_impact(
            train_positive_last_layer, train_negative_last_layer,
            test_positive_last_layer, test_negative_last_layer,
            similarity_matrix, ratios=ratios,
            output_dir=os.path.join(args.output_dir, "ratio_analysis")
        )
    
    # Analyze different similarity percentile impacts
    if args.analyze_percentiles:
        percentiles = [int(p) for p in args.percentiles.split(',')]
        analyze_similarity_percentiles(
            train_positive_last_layer, train_negative_last_layer,
            test_positive_last_layer, test_negative_last_layer,
            similarity_matrix, percentiles=percentiles,
            ratio=args.percentile_ratio,
            output_dir=os.path.join(args.output_dir, "percentile_analysis")
        )
    
    # If no analysis mode specified, only analyze most similar and least similar samples
    if not args.analyze_ratios and not args.analyze_percentiles:
        # Only analyze most similar and least similar samples
        print("\n=== Comparing training effect between most similar and least similar samples (using Best-of-N evaluation) ===")
        
        # Use most similar samples
        print("\nUsing most similar samples...")
        acc_similar, _, final_loss_similar = train_and_evaluate_model(
            train_positive_last_layer, train_negative_last_layer,
            test_positive_last_layer, test_negative_last_layer,
            similarity_matrix, 'most_similar', 0.01,
            output_dir=os.path.join(args.output_dir, "model_comparison")
        )
        
        # Use least similar samples
        print("\nUsing least similar samples...")
        acc_different, _, final_loss_different = train_and_evaluate_model(
            train_positive_last_layer, train_negative_last_layer,
            test_positive_last_layer, test_negative_last_layer,
            similarity_matrix, 'most_different', 0.01,
            output_dir=os.path.join(args.output_dir, "model_comparison")
        )
        
        # Use random samples
        print("\nUsing random samples...")
        acc_random, _, final_loss_random = train_and_evaluate_model(
            train_positive_last_layer, train_negative_last_layer,
            test_positive_last_layer, test_negative_last_layer,
            None, None, 0.01,
            output_dir=os.path.join(args.output_dir, "model_comparison")
        )
        
        # Save comparison results
        with open(f"{args.output_dir}/comparison_results.txt", 'w') as f:
            f.write("Comparison between different sample selection strategies (Best-of-N evaluation)\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Most Similar Samples Best-of-N Accuracy: {acc_similar:.4f}\n")
            f.write(f"Least Similar Samples Best-of-N Accuracy: {acc_different:.4f}\n")
            f.write(f"Random Samples Best-of-N Accuracy: {acc_random:.4f}\n")
            f.write("\nTraining loss results:\n")
            f.write(f"Most Similar Samples Final Training Loss: {final_loss_similar:.4f}\n")
            f.write(f"Least Similar Samples Final Training Loss: {final_loss_different:.4f}\n")
            f.write(f"Random Samples Final Training Loss: {final_loss_random:.4f}\n")

if __name__ == "__main__":
    main() 