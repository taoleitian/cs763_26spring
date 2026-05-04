import numpy as np
import torch
import faiss
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import argparse
from sklearn.metrics import accuracy_score, precision_recall_curve, auc, roc_curve, roc_auc_score

def compute_knn_distances(query_features, reference_features, k=5):
    """
    Calculate KNN distances (using dot product) for each point in query_features to reference_features
    
    Parameters:
        query_features: Query features, shape [n_queries, dim]
        reference_features: Reference features, shape [n_references, dim]
        k: Number of nearest neighbors
        
    Returns:
        distances: Dot product values of each query point to its k nearest neighbors, shape [n_queries, k]
        indices: Indices of k nearest neighbors for each query point, shape [n_queries, k]
    """
    # Normalize features (optional for dot product, but generally recommended)
    query_norm = np.linalg.norm(query_features, axis=1, keepdims=True)
    reference_norm = np.linalg.norm(reference_features, axis=1, keepdims=True)
    
    query_normalized = query_features / query_norm
    reference_normalized = reference_features / reference_norm
    
    # Create Faiss index, using IndexFlatIP for dot product calculation
    dim = reference_normalized.shape[1]
    index = faiss.IndexFlatIP(dim)
    
    # 使用GPU加速（如果可用）
    try:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
        print("Using GPU acceleration for FAISS")
    except Exception as e:
        print(f"GPU acceleration not available: {e}")
    
    index.add(reference_normalized)
    
    # 增加批处理大小以提高效率
    batch_size = 100000
    n_queries = query_normalized.shape[0]
    similarities_list = []
    indices_list = []
    
    # 批量处理查询
    for i in range(0, n_queries, batch_size):
        end_idx = min(i + batch_size, n_queries)
        batch_similarities, batch_indices = index.search(query_normalized[i:end_idx], k)
        similarities_list.append(batch_similarities)
        indices_list.append(batch_indices)
    
    # 合并结果
    similarities = np.vstack(similarities_list) if len(similarities_list) > 1 else similarities_list[0]
    indices = np.vstack(indices_list) if len(indices_list) > 1 else indices_list[0]
    
    return similarities, indices

def evaluate_accuracy(test_positive, test_negative, train_positive, train_negative, k=5, output_dir="accuracy_results", distance_metric='mean'):
    """
    Evaluate accuracy and AUROC based on KNN dot product similarity
    
    Parameters:
        test_positive: Test set positive example features
        test_negative: Test set negative example features
        train_positive: Training set positive example features
        train_negative: Training set negative example features
        k: Number of nearest neighbors
        output_dir: Output directory
        distance_metric: Similarity measurement method, options 'mean' (average) or 'kth' (kth value)
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Ensure equal number of positive and negative examples (paired by index)
    assert len(test_positive) == len(test_negative), "Test set positive and negative examples must be equal in number"
    
    # Number of test samples paired by index
    n_test_pairs = len(test_positive)
    
    print(f"Test set positive features shape: {test_positive.shape}")
    print(f"Test set negative features shape: {test_negative.shape}")
    
    # Calculate KNN dot product to training set positives
    print(f"Calculating {k} nearest neighbors dot product from test positives to training positives...")
    pos_to_pos_similarities, pos_to_pos_indices = compute_knn_distances(test_positive, train_positive, k)
    
    # Choose similarity calculation method based on distance_metric
    if distance_metric == 'mean':
        pos_to_pos_mean_similarities = np.mean(pos_to_pos_similarities, axis=1)
    elif distance_metric == 'kth':
        pos_to_pos_mean_similarities = pos_to_pos_similarities[:, -1]  # Take the kth value
    else:
        raise ValueError(f"Unsupported distance_metric: {distance_metric}")
    
    print(f"Calculating {k} nearest neighbors dot product from test negatives to training positives...")
    neg_to_pos_similarities, neg_to_pos_indices = compute_knn_distances(test_negative, train_positive, k)
    if distance_metric == 'mean':
        neg_to_pos_mean_similarities = np.mean(neg_to_pos_similarities, axis=1)
    else:
        neg_to_pos_mean_similarities = neg_to_pos_similarities[:, -1]
    
    # Calculate KNN dot product to training set negatives
    print(f"Calculating {k} nearest neighbors dot product from test positives to training negatives...")
    pos_to_neg_similarities, pos_to_neg_indices = compute_knn_distances(test_positive, train_negative, k)
    if distance_metric == 'mean':
        pos_to_neg_mean_similarities = np.mean(pos_to_neg_similarities, axis=1)
    else:
        pos_to_neg_mean_similarities = pos_to_neg_similarities[:, -1]
    
    print(f"Calculating {k} nearest neighbors dot product from test negatives to training negatives...")
    neg_to_neg_similarities, neg_to_neg_indices = compute_knn_distances(test_negative, train_negative, k)
    if distance_metric == 'mean':
        neg_to_neg_mean_similarities = np.mean(neg_to_neg_similarities, axis=1)
    else:
        neg_to_neg_mean_similarities = neg_to_neg_similarities[:, -1]
    
    # Calculate accuracy based on index pairing
    # Method 1: Based on dot product to training set positives (dot product from positives to positives should be greater than from negatives to positives)
    correct_pos = np.sum(pos_to_pos_mean_similarities > neg_to_pos_mean_similarities)
    accuracy_pos = correct_pos / n_test_pairs
    
    # Calculate AUROC
    y_true = np.concatenate([np.ones(n_test_pairs), np.zeros(n_test_pairs)])
    y_score_pos = np.concatenate([pos_to_pos_mean_similarities, neg_to_pos_mean_similarities])
    auroc_pos = roc_auc_score(y_true, y_score_pos)
    
    # Method 2: Based on dot product to training set negatives (dot product from positives to negatives should be less than from negatives to negatives)
    correct_neg = np.sum(pos_to_neg_mean_similarities < neg_to_neg_mean_similarities)
    accuracy_neg = correct_neg / n_test_pairs
    
    # Calculate AUROC for negatives
    y_score_neg = np.concatenate([pos_to_neg_mean_similarities, neg_to_neg_mean_similarities])
    auroc_neg = roc_auc_score(y_true, -y_score_neg)  # Note: taking negative here because lower scores are better
    
    # Method 3: Combining differences in both dot products
    # Calculate dot product differences for each sample pair
    pos_diff = pos_to_pos_mean_similarities - neg_to_pos_mean_similarities  # Positives should have higher dot product to training positives, so difference should be positive
    neg_diff = neg_to_neg_mean_similarities - pos_to_neg_mean_similarities  # Positives should have lower dot product to training negatives, so difference should be positive
    
    # Try different weight combinations
    weight_combinations = [
        (1.0, 0.0),  # Only use positive dot product difference
        (0.0, 1.0),  # Only use negative dot product difference
        (0.5, 0.5),  # Equal weights
        (0.7, 0.3),  # Bias toward positives
        (0.3, 0.7),  # Bias toward negatives
    ]
    
    results = {}
    accuracy_results = {}
    
    # Record accuracy and AUROC based on positive dot product
    results['positive_similarity'] = {
        'accuracy': accuracy_pos,
        'auroc': auroc_pos
    }
    accuracy_results['positive_similarity'] = {
        'accuracy': accuracy_pos,
        'auroc': auroc_pos,
        'correct_count': correct_pos,
        'total_count': n_test_pairs
    }
    
    # Record accuracy and AUROC based on negative dot product
    results['negative_similarity'] = {
        'accuracy': accuracy_neg,
        'auroc': auroc_neg
    }
    accuracy_results['negative_similarity'] = {
        'accuracy': accuracy_neg,
        'auroc': auroc_neg,
        'correct_count': correct_neg,
        'total_count': n_test_pairs
    }
    
    # Calculate accuracy and AUROC based on weighted combinations
    for w_pos, w_neg in weight_combinations:
        if w_pos == 1.0 and w_neg == 0.0:
            continue  # Already calculated
        if w_pos == 0.0 and w_neg == 1.0:
            continue  # Already calculated
            
        # Calculate weighted combination difference
        combined_diff = w_pos * pos_diff + w_neg * neg_diff
        correct_combined = np.sum(combined_diff > 0)
        accuracy_combined = correct_combined / n_test_pairs
        
        # Calculate combined AUROC
        y_score_combined = w_pos * y_score_pos + w_neg * (-y_score_neg)
        auroc_combined = roc_auc_score(y_true, y_score_combined)
        
        method_name = f'weighted_{w_pos}_{w_neg}'
        results[method_name] = {
            'accuracy': accuracy_combined,
            'auroc': auroc_combined
        }
        accuracy_results[method_name] = {
            'accuracy': accuracy_combined,
            'auroc': auroc_combined,
            'correct_count': correct_combined,
            'total_count': n_test_pairs
        }
    
    # Plot accuracy and AUROC comparison
    plt.figure(figsize=(15, 6))
    
    methods = list(accuracy_results.keys())
    accuracies = [accuracy_results[method]['accuracy'] for method in methods]
    aurocs = [accuracy_results[method]['auroc'] for method in methods]
    
    x = np.arange(len(methods))
    width = 0.35
    
    plt.bar(x - width/2, accuracies, width, label='Accuracy', align='center')
    plt.bar(x + width/2, aurocs, width, label='AUROC', align='center')
    plt.xticks(x, methods, rotation=45)
    plt.title('Accuracy and AUROC Comparison for Different Similarity Methods')
    plt.ylabel('Score')
    plt.ylim([0.5, 1.0])
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/accuracy_auroc_comparison.png', dpi=300)
    
    # Save accuracy and AUROC results
    with open(f'{output_dir}/accuracy_auroc_results.txt', 'w') as f:
        f.write("Accuracy and AUROC Evaluation Based on KNN Dot Product Similarity\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Results paired by index:\n")
        for method, result in accuracy_results.items():
            f.write(f"  {method}:\n")
            f.write(f"    Accuracy: {result['accuracy']:.4f}\n")
            f.write(f"    AUROC: {result['auroc']:.4f}\n")
            f.write(f"    Correct count: {result['correct_count']} / {result['total_count']}\n\n")
    
    print(f"Accuracy and AUROC evaluation results saved to '{output_dir}/accuracy_auroc_results.txt'")
    
    return results, accuracy_results

def evaluate_best_of_n(test_features, train_positive, train_negative, n_values=[2, 4, 8, 16, 32], k=5, output_dir="best_of_n_results", distance_metric='mean', scores=None):
    """
    Evaluate best-of-n accuracy based on KNN dot product similarity
    
    Parameters:
        test_features: Test set features with shape [n_samples, n_candidates, dim, feature_dim]
                      where n_candidates is the number of candidates per sample
        train_positive: Training set positive example features
        train_negative: Training set negative example features
        n_values: List of n values to evaluate for best-of-n
        k: Number of nearest neighbors
        output_dir: Output directory
        distance_metric: Similarity measurement method, options 'mean' (average) or 'kth' (kth value)
        scores: Optional scores array with shape [n_samples, n_candidates], values are 0 or 1
               If provided, will be used to determine ground truth instead of assuming first candidate is correct
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get last layer features for training data
    last_layer_idx = -1
    train_positive_last_layer = train_positive[:, last_layer_idx, :]
    train_negative_last_layer = train_negative[:, last_layer_idx, :]
    
    # Extract last layer features for test data
    test_last_layer = test_features[:, :, last_layer_idx, :]
    
    print(f"Test features shape: {test_features.shape}")
    print(f"Test last layer features shape: {test_last_layer.shape}")
    
    # Number of test samples
    n_test_samples = test_last_layer.shape[0]
    # Maximum number of candidates per sample
    max_candidates = test_last_layer.shape[1]
    
    # If scores are provided, print their shape
    if scores is not None:
        print(f"Scores shape: {scores.shape}")
        assert scores.shape[0] == n_test_samples, "Number of samples in scores must match test features"
        assert scores.shape[1] >= max_candidates, "Number of candidates in scores must be at least as many as in test features"
    else:
        print("No scores provided, assuming first candidate (index 0) is the correct one")
    
    # Ensure all requested n values are valid
    valid_n_values = [n for n in n_values if n <= max_candidates]
    if len(valid_n_values) < len(n_values):
        print(f"Warning: Some n values exceed the maximum number of candidates ({max_candidates}). Using only valid values: {valid_n_values}")
        n_values = valid_n_values
    
    # Dictionary to store results for each n value and method
    best_of_n_results = {}
    
    # Define scoring methods
    scoring_methods = {
        'positive_similarity': lambda pos_sim, neg_sim: pos_sim,
        'negative_similarity': lambda pos_sim, neg_sim: -neg_sim,  # Negative because lower similarity to negatives is better
        'weighted_0.5_0.5': lambda pos_sim, neg_sim: 0.5 * pos_sim + 0.5 * (-neg_sim),
        'weighted_0.7_0.3': lambda pos_sim, neg_sim: 0.7 * pos_sim + 0.3 * (-neg_sim),
        'weighted_0.3_0.7': lambda pos_sim, neg_sim: 0.3 * pos_sim + 0.7 * (-neg_sim),
    }
    
    # 性能优化：预先创建FAISS索引
    print("Creating FAISS indices for positive and negative examples...")
    
    # 归一化训练特征
    train_pos_norm = np.linalg.norm(train_positive_last_layer, axis=1, keepdims=True)
    train_neg_norm = np.linalg.norm(train_negative_last_layer, axis=1, keepdims=True)
    
    train_pos_normalized = train_positive_last_layer / train_pos_norm
    train_neg_normalized = train_negative_last_layer / train_neg_norm
    
    # 创建正例和负例的FAISS索引
    dim = train_pos_normalized.shape[1]
    pos_index = faiss.IndexFlatIP(dim)
    neg_index = faiss.IndexFlatIP(dim)
    
    pos_index.add(train_pos_normalized)
    neg_index.add(train_neg_normalized)
    
    # For each n value
    for n in n_values:
        print(f"\nEvaluating best-of-{n}...")
        
        # Results for this n value
        n_results = {}
        
        # For each test sample
        correct_counts = {method: 0 for method in scoring_methods}
        
        # 批量处理所有测试样本的所有候选项
        # 首先重塑测试特征以便批量处理
        n_candidates_to_use = min(n, max_candidates)
        all_candidates = test_last_layer[:, :n_candidates_to_use].reshape(-1, test_last_layer.shape[-1])
        
        print(f"Processing {n_test_samples} samples with {n_candidates_to_use} candidates each...")
        
        # 归一化所有候选项
        all_candidates_norm = np.linalg.norm(all_candidates, axis=1, keepdims=True)
        all_candidates_normalized = all_candidates / all_candidates_norm
        
        # 批量计算与正例的相似度
        print("Computing similarities to positive examples...")
        pos_similarities, _ = pos_index.search(all_candidates_normalized, k)
        
        # 批量计算与负例的相似度
        print("Computing similarities to negative examples...")
        neg_similarities, _ = neg_index.search(all_candidates_normalized, k)
        
        # 根据distance_metric计算每个候选项的相似度得分
        if distance_metric == 'mean':
            pos_similarity_scores = np.mean(pos_similarities, axis=1)
            neg_similarity_scores = np.mean(neg_similarities, axis=1)
        else:  # 'kth'
            pos_similarity_scores = pos_similarities[:, -1]
            neg_similarity_scores = neg_similarities[:, -1]
        
        # 重塑回原始形状 [n_samples, n_candidates]
        pos_similarity_scores = pos_similarity_scores.reshape(n_test_samples, n_candidates_to_use)
        neg_similarity_scores = neg_similarity_scores.reshape(n_test_samples, n_candidates_to_use)
        
        # 对每个评分方法计算最佳候选项
        for method_name, scoring_func in scoring_methods.items():
            scores_method = scoring_func(pos_similarity_scores, neg_similarity_scores)
            best_indices = np.argmax(scores_method, axis=1)
            
            # 检查每个样本的最佳候选项是否正确
            if scores is not None:
                # 如果提供了分数，检查选择的候选项是否得分为1
                for i in range(n_test_samples):
                    if scores[i, best_indices[i]] == 1:
                        correct_counts[method_name] += 1
            else:
                # 如果没有提供分数，假设第一个候选项（索引0）是正确的
                correct_counts[method_name] = np.sum(best_indices == 0)
        
        # 计算每种方法的准确率
        for method_name in scoring_methods:
            accuracy = correct_counts[method_name] / n_test_samples
            n_results[method_name] = {
                'accuracy': accuracy,
                'correct_count': correct_counts[method_name],
                'total_count': n_test_samples
            }
            print(f"  {method_name} accuracy for best-of-{n}: {accuracy:.4f}")
        
        best_of_n_results[n] = n_results
    
    # Plot best-of-n accuracy for each method
    plt.figure(figsize=(12, 8))
    
    for method_name in scoring_methods:
        accuracies = [best_of_n_results[n][method_name]['accuracy'] for n in n_values]
        plt.plot(n_values, accuracies, marker='o', label=method_name)
    
    plt.xlabel('n (number of candidates)')
    plt.ylabel('Accuracy')
    plt.title(f'Best-of-n Accuracy Comparison (k={k}, metric={distance_metric})')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{output_dir}/best_of_n_comparison.png', dpi=300)
    
    # Save best-of-n results
    with open(f'{output_dir}/best_of_n_results.txt', 'w') as f:
        f.write(f"Best-of-n Evaluation Based on KNN Dot Product Similarity (k={k}, metric={distance_metric})\n")
        f.write("=" * 60 + "\n\n")
        
        for n in n_values:
            f.write(f"Best-of-{n} Results:\n")
            for method_name, result in best_of_n_results[n].items():
                f.write(f"  {method_name}:\n")
                f.write(f"    Accuracy: {result['accuracy']:.4f}\n")
                f.write(f"    Correct count: {result['correct_count']} / {result['total_count']}\n")
            f.write("\n")
    
    print(f"Best-of-n evaluation results saved to '{output_dir}/best_of_n_results.txt'")
    
    return best_of_n_results

def main():
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='Evaluate KNN-based best-of-n accuracy')
    parser.add_argument('--test_features', type=str, default='/nobackup2/taoleitian/rm/embeddings/base/qwen_base/multi_response/math_code_embeddings.npy',help='Path to test features file with shape [n_samples, n_candidates, dim, feature_dim]')
    parser.add_argument('--train_features', type=str, default="/nobackup2/taoleitian/rm/embeddings/base/qwen_base/train_10k.npy")
    #parser.add_argument('--train_features', type=str, default='/nobackup2/taoleitian/rm/embeddings/qwen_instruct/train_10K_AceMath.npy')
    parser.add_argument('--scores', type=str, default='/nobackup2/taoleitian/rm/embeddings/base/qwen_base/multi_response/math_code_scores.npy',
                        help='Path to scores file with shape [n_samples, n_candidates], optional')
    parser.add_argument('--output_dir', type=str, default='best_of_n_results',
                        help='Output directory for results')
    parser.add_argument('--k', type=int, default=5,
                        help='Number of nearest neighbors for KNN calculation')
    parser.add_argument('--n_values', type=str, default='16',
                        help='Comma-separated list of n values for best-of-n evaluation')
    parser.add_argument('--distance_metrics', type=str, default='mean,kth',
                        help='Comma-separated list of distance metrics to use (mean, kth)')
    parser.add_argument('--k_values', type=str, default='2000',
                        help='Comma-separated list of k values to try')
    
    args = parser.parse_args()
    
    # 解析参数
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    k = args.k
    n_values = [int(n) for n in args.n_values.split(',')]
    distance_metrics = args.distance_metrics.split(',')
    k_values = [int(k) for k in args.k_values.split(',')]
    
    # 保存实验配置
    with open(f'{output_dir}/experiment_config.txt', 'w') as f:
        f.write("KNN Best-of-N Evaluation Configuration\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Test features file: {args.test_features}\n")
        f.write(f"Train features file: {args.train_features}\n")
        f.write(f"Scores file: {args.scores if args.scores else 'Not provided'}\n")
        f.write(f"Initial k value: {k}\n")
        f.write(f"n values: {n_values}\n")
        f.write(f"Distance metrics: {distance_metrics}\n")
        f.write(f"k values to try: {k_values}\n")
    
    # 加载特征文件
    print("Loading feature files...")
    
    # 加载特征文件
    # 对于best-of-n评估，test_features应该具有形状 [n_samples, n_candidates, dim, feature_dim]
    # 其中n_candidates是每个样本的候选数量（包括正确的那个）
    test_features = np.load(args.test_features)
    train_features = np.load(args.train_features)
    
    print(f"Test features shape: {test_features.shape}")
    print(f"Training features shape: {train_features.shape}")
    
    # 加载分数文件（如果提供）
    scores = None
    if args.scores:
        print(f"Loading scores from {args.scores}...")
        scores = np.load(args.scores)
        print(f"Scores shape: {scores.shape}")
    
    # 从训练特征中提取正例和负例
    train_positive_features = train_features[:, 0]  # 正例
    train_negative_features = train_features[:, 1]  # 负例
    
    print(f"Training set Positive features shape: {train_positive_features.shape}")
    print(f"Training set Negative features shape: {train_negative_features.shape}")
    
    # 使用不同的相似度度量方法评估best-of-n
    for metric in distance_metrics:
        print(f"\n使用相似度度量方法: {metric}")
        best_of_n_results = evaluate_best_of_n(
            test_features,
            train_positive_features,
            train_negative_features,
            n_values,
            k,
            f"{output_dir}/{metric}",
            distance_metric=metric,
            scores=scores
        )
        
        # 打印每个n的最佳结果
        for n in n_values:
            best_method = max(best_of_n_results[n].items(), key=lambda x: x[1]['accuracy'])[0]
            best_accuracy = best_of_n_results[n][best_method]['accuracy']
            print(f"Best-of-{n}的最佳方法: {best_method}")
            print(f"Best-of-{n}的最佳准确率: {best_accuracy:.4f}")
    
    # 尝试不同的k值
    # 仅使用第一个距离度量方法进行k值比较以节省时间
    metric = distance_metrics[0]
    
    for k in k_values:
        print(f"\n尝试 k={k}...")
        best_of_n_results_k = evaluate_best_of_n(
            test_features,
            train_positive_features,
            train_negative_features,
            n_values,
            k,
            f"{output_dir}/k_{k}_{metric}",
            distance_metric=metric,
            scores=scores
        )
        
        # 打印每个n的最佳结果
        for n in n_values:
            best_method = max(best_of_n_results_k[n].items(), key=lambda x: x[1]['accuracy'])[0]
            best_accuracy = best_of_n_results_k[n][best_method]['accuracy']
            print(f"k={k}时Best-of-{n}的最佳方法: {best_method}")
            print(f"k={k}时Best-of-{n}的最佳准确率: {best_accuracy:.4f}")

if __name__ == "__main__":
    main() 