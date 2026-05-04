import numpy as np
import torch
import faiss
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import argparse
import random
from sklearn.metrics import accuracy_score, precision_recall_curve, auc, roc_curve, roc_auc_score

def set_seed(seed=1000):
    """
    Set random seed for reproducibility
    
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
    print(f"Random seed set to {seed} for reproducibility")

def compute_transfer_vector_cosine_similarity(train_positive, train_negative, k=1, output_dir="transfer_vector_results"):
    """
    Calculate cosine similarity between each transfer vector and its nearest neighbor in the training set
    
    Parameters:
        train_positive: Training set positive example features
        train_negative: Training set negative example features
        k: Number of nearest neighbors, default is 1 (1NN)
        output_dir: Output directory
        
    Returns:
        cosine_similarities: Cosine similarities between each transfer vector and its nearest neighbor
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate transfer vectors (pos - neg)
    print("Calculating transfer vectors from training set...")
    transfer_vectors = train_positive - train_negative
    
    # Normalize transfer vectors for cosine similarity calculation
    transfer_vectors_norm = np.linalg.norm(transfer_vectors, axis=1, keepdims=True)
    transfer_vectors_normalized = transfer_vectors / transfer_vectors_norm
    
    # Create Faiss index for fast nearest neighbor search
    print(f"Creating Faiss index for transfer vectors...")
    dim = transfer_vectors_normalized.shape[1]
    index = faiss.IndexFlatIP(dim)  # Using inner product for cosine similarity (vectors are normalized)
    index.add(transfer_vectors_normalized)
    
    # For each point, find its nearest neighbor transfer vector (excluding itself)
    print(f"Computing {k} nearest neighbors for each transfer vector...")
    # Search for k+1 nearest neighbors, as the first one is usually the point itself
    similarities, indices = index.search(transfer_vectors_normalized, k+1)
    
    # Collect cosine similarity between each point and its nearest non-self neighbor
    cosine_similarities = []
    for i in range(len(transfer_vectors)):
        # Skip the first result if it's the point itself
        neighbor_idx = indices[i, 1] if indices[i, 0] == i else indices[i, 0]
        cosine_sim = similarities[i, 1] if indices[i, 0] == i else similarities[i, 0]
        cosine_similarities.append(cosine_sim)
    
    cosine_similarities = np.array(cosine_similarities)
    
    # Calculate statistics
    mean_cosine = np.mean(cosine_similarities)
    median_cosine = np.median(cosine_similarities)
    min_cosine = np.min(cosine_similarities)
    max_cosine = np.max(cosine_similarities)
    
    # Save results
    with open(f'{output_dir}/transfer_vector_cosine_results.txt', 'w') as f:
        f.write("Transfer Vector Cosine Similarity Statistics\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Number of samples: {len(cosine_similarities)}\n")
        f.write(f"Mean cosine similarity: {mean_cosine:.4f}\n")
        f.write(f"Median cosine similarity: {median_cosine:.4f}\n")
        f.write(f"Minimum cosine similarity: {min_cosine:.4f}\n")
        f.write(f"Maximum cosine similarity: {max_cosine:.4f}\n")
    
    # Plot histogram of cosine similarities
    plt.figure(figsize=(10, 6))
    plt.hist(cosine_similarities, bins=50, alpha=0.7)
    plt.axvline(mean_cosine, color='r', linestyle='--', label=f'Mean: {mean_cosine:.4f}')
    plt.axvline(median_cosine, color='g', linestyle='--', label=f'Median: {median_cosine:.4f}')
    plt.xlabel('Cosine Similarity')
    plt.ylabel('Frequency')
    plt.title('Distribution of Transfer Vector Cosine Similarities')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_dir}/transfer_vector_cosine_histogram.png', dpi=300)
    
    print(f"Transfer vector cosine similarity results saved to '{output_dir}/transfer_vector_cosine_results.txt'")
    print(f"Transfer vector cosine similarity histogram saved to '{output_dir}/transfer_vector_cosine_histogram.png'")
    
    return cosine_similarities

def analyze_k_values_trend(known_positives, known_negatives, target_positives, target_negatives_real, k_values=[1, 2, 5, 10, 20, 30, 50], output_dir="k_trend_analysis"):
    """
    Analyze the trend of cosine similarity for different k values, comparing k-mean and k-th nearest neighbor
    
    Parameters:
        known_positives: Known positive samples
        known_negatives: Known negative samples
        target_positives: Target positive samples
        target_negatives_real: Real negative samples corresponding to target positives
        k_values: List of k values to analyze
        output_dir: Output directory
        
    Returns:
        k_mean_similarities: Average cosine similarities for different k values (using top-k average)
        k_th_similarities: Average cosine similarities for different k values (using only k-th neighbor)
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate transfer vectors from known pairs
    print("Calculating transfer vectors from known pairs...")
    transfer_vectors = known_positives - known_negatives
    
    # Normalize features for cosine similarity calculation
    known_pos_norm = np.linalg.norm(known_positives, axis=1, keepdims=True)
    known_pos_normalized = known_positives / known_pos_norm
    
    target_pos_norm = np.linalg.norm(target_positives, axis=1, keepdims=True)
    target_pos_normalized = target_positives / target_pos_norm
    
    # Create Faiss index for fast nearest neighbor search
    print("Creating Faiss index for fast nearest neighbor search...")
    dim = known_pos_normalized.shape[1]
    index = faiss.IndexFlatIP(dim)  # Using inner product for cosine similarity (vectors are normalized)
    index.add(known_pos_normalized)
    
    # Find the maximum k value for one-time search
    max_k = max(k_values)
    print(f"Searching top-{max_k} nearest neighbors for each target positive...")
    similarities, indices = index.search(target_pos_normalized, max_k)
    
    # Store results for different k values
    k_mean_similarities = []  # Store k-mean results (using top-k average)
    k_th_similarities = []    # Store k-th results (using only k-th neighbor)
    
    # Analyze each k value
    for k in k_values:
        print(f"Analyzing results for k={k}...")
        
        # 1. K-MEAN: Synthesize negatives using average of top-k nearest neighbors' transfer vectors
        synthetic_negatives_mean = np.zeros_like(target_positives)
        
        for i in range(len(target_positives)):
            # Get transfer vectors for k nearest neighbors
            k_nearest_indices = indices[i, :k]
            k_nearest_transfer_vectors = transfer_vectors[k_nearest_indices]
            # Average the transfer vectors
            avg_transfer_vector = np.mean(k_nearest_transfer_vectors, axis=0)
            # Apply the averaged transfer vector to create synthetic negative
            synthetic_negatives_mean[i] = target_positives[i] - avg_transfer_vector
        
        # Calculate cosine similarity between synthetic negatives and real negatives (k-mean)
        synthetic_neg_mean_norm = np.linalg.norm(synthetic_negatives_mean, axis=1, keepdims=True)
        synthetic_neg_mean_normalized = synthetic_negatives_mean / synthetic_neg_mean_norm
        
        real_neg_norm = np.linalg.norm(target_negatives_real, axis=1, keepdims=True)
        real_neg_normalized = target_negatives_real / real_neg_norm
        
        # Calculate cosine similarity for each pair of synthetic and real negatives (k-mean)
        cosine_similarities_mean = np.sum(synthetic_neg_mean_normalized * real_neg_normalized, axis=1)
        
        # Calculate average cosine similarity (k-mean)
        mean_cosine = np.mean(cosine_similarities_mean)
        k_mean_similarities.append(mean_cosine)
        
        # 2. K-TH: Synthesize negatives using only the k-th nearest neighbor's transfer vector
        synthetic_negatives_kth = np.zeros_like(target_positives)
        
        for i in range(len(target_positives)):
            # Get the k-th nearest neighbor's transfer vector
            kth_nearest_index = indices[i, k-1]  # 索引从0开始，所以是k-1
            kth_transfer_vector = transfer_vectors[kth_nearest_index]
            # Apply the k-th transfer vector to create synthetic negative
            synthetic_negatives_kth[i] = target_positives[i] - kth_transfer_vector
        
        # Calculate cosine similarity between k-th synthetic negatives and real negatives
        synthetic_neg_kth_norm = np.linalg.norm(synthetic_negatives_kth, axis=1, keepdims=True)
        synthetic_neg_kth_normalized = synthetic_negatives_kth / synthetic_neg_kth_norm
        
        # Calculate cosine similarity for each pair of k-th synthetic and real negatives
        cosine_similarities_kth = np.sum(synthetic_neg_kth_normalized * real_neg_normalized, axis=1)
        
        # Calculate average cosine similarity (k-th)
        kth_mean = np.mean(cosine_similarities_kth)
        k_th_similarities.append(kth_mean)
    
    # Save results to file
    with open(f'{output_dir}/k_trend_analysis_results.txt', 'w') as f:
        f.write("K Value Trend Analysis Results\n")
        f.write("=" * 50 + "\n\n")
        f.write("K Value\tK-Mean Similarity\tK-th Nearest Neighbor Similarity\n")
        for i, k in enumerate(k_values):
            f.write(f"{k}\t{k_mean_similarities[i]:.4f}\t{k_th_similarities[i]:.4f}\n")
    
    # Plot k value trend
    plt.figure(figsize=(12, 8))
    
    # Plot k-mean trend line
    plt.plot(k_values, k_mean_similarities, 'o-', color='blue', label='K-Mean Similarity')
    
    # Plot k-th nearest neighbor trend line
    plt.plot(k_values, k_th_similarities, 's--', color='red', label='K-th Nearest Neighbor Similarity')
    
    # Set chart properties
    plt.xlabel('K Value')
    plt.ylabel('Cosine Similarity')
    plt.title('Similarity Trend for Different K Values')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xscale('log')  # Use log scale to better display different magnitudes of k values
    plt.xticks(k_values, [str(k) for k in k_values])  # Show actual k values
    
    # Save chart
    plt.savefig(f'{output_dir}/k_trend_analysis.png', dpi=300)
    print(f"K value trend analysis results saved to '{output_dir}/k_trend_analysis_results.txt'")
    print(f"K value trend chart saved to '{output_dir}/k_trend_analysis.png'")
    
    return k_mean_similarities, k_th_similarities

def synthesize_negatives_from_known_pairs(known_positives, known_negatives, target_positives, k=1, output_dir="synthetic_results"):
    """
    Synthesize negative samples for target positives using transfer vectors from known positive-negative pairs
    
    Parameters:
        known_positives: Known positive samples with corresponding negatives
        known_negatives: Known negative samples corresponding to known_positives
        target_positives: Positive samples that need synthetic negatives
        k: Number of nearest neighbors to consider for averaging transfer vectors
        output_dir: Output directory
        
    Returns:
        synthetic_negatives: Synthesized negative samples for target_positives
        nearest_indices: Indices of nearest known positives used for each target
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate transfer vectors from known pairs (pos - neg)
    print("Calculating transfer vectors from known positive-negative pairs...")
    transfer_vectors = known_positives - known_negatives
    
    # Normalize features for cosine similarity
    known_pos_norm = np.linalg.norm(known_positives, axis=1, keepdims=True)
    known_pos_normalized = known_positives / known_pos_norm
    
    target_pos_norm = np.linalg.norm(target_positives, axis=1, keepdims=True)
    target_pos_normalized = target_positives / target_pos_norm
    
    # Create Faiss index for fast nearest neighbor search
    print(f"Creating Faiss index for known positives...")
    dim = known_pos_normalized.shape[1]
    index = faiss.IndexFlatIP(dim)  # Using inner product for cosine similarity (vectors are normalized)
    index.add(known_pos_normalized)
    
    # Find k nearest known positives for each target positive
    print(f"Finding top-{k} nearest known positives for each target positive...")
    similarities, indices = index.search(target_pos_normalized, k)
    
    # Get transfer vectors of k nearest known positives and average them
    print(f"Averaging transfer vectors from top-{k} nearest neighbors...")
    synthetic_negatives = np.zeros_like(target_positives)
    
    for i in range(len(target_positives)):
        # Get the transfer vectors for the k nearest neighbors
        k_nearest_transfer_vectors = transfer_vectors[indices[i]]
        # Average the transfer vectors
        avg_transfer_vector = np.mean(k_nearest_transfer_vectors, axis=0)
        # Apply the averaged transfer vector to create synthetic negative
        synthetic_negatives[i] = target_positives[i] - avg_transfer_vector
    
    # Calculate statistics on similarities between target positives and their nearest known positives
    mean_similarity = np.mean(similarities[:, 0])
    median_similarity = np.median(similarities[:, 0])
    min_similarity = np.min(similarities[:, 0])
    max_similarity = np.max(similarities[:, 0])
    
    # Save similarity statistics
    with open(f'{output_dir}/nearest_neighbor_similarity_stats.txt', 'w') as f:
        f.write("Nearest Neighbor Similarity Statistics\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Number of target samples: {len(target_positives)}\n")
        f.write(f"Number of known samples: {len(known_positives)}\n")
        f.write(f"Top-k neighbors used: {k}\n\n")
        f.write(f"Mean similarity to nearest neighbor: {mean_similarity:.4f}\n")
        f.write(f"Median similarity to nearest neighbor: {median_similarity:.4f}\n")
        f.write(f"Minimum similarity to nearest neighbor: {min_similarity:.4f}\n")
        f.write(f"Maximum similarity to nearest neighbor: {max_similarity:.4f}\n")
    
    # Plot histogram of similarities to nearest neighbors
    plt.figure(figsize=(10, 6))
    plt.hist(similarities[:, 0], bins=50, alpha=0.7)
    plt.axvline(mean_similarity, color='r', linestyle='--', label=f'Mean: {mean_similarity:.4f}')
    plt.axvline(median_similarity, color='g', linestyle='--', label=f'Median: {median_similarity:.4f}')
    plt.xlabel('Cosine Similarity to Nearest Known Positive')
    plt.ylabel('Frequency')
    plt.title('Distribution of Similarities to Nearest Known Positives')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_dir}/nearest_neighbor_similarity_histogram.png', dpi=300)
    
    print(f"Nearest neighbor similarity statistics saved to '{output_dir}/nearest_neighbor_similarity_stats.txt'")
    print(f"Nearest neighbor similarity histogram saved to '{output_dir}/nearest_neighbor_similarity_histogram.png'")
    
    return synthetic_negatives, indices

def synthesize_negatives_with_idw(known_positives, known_negatives, target_positives, k=20, power=2, output_dir="idw_synthetic_results"):
    """
    使用反距离加权法(Inverse Distance Weighting, IDW)合成目标正例的负例样本
    
    参数:
        known_positives: 已知的正例样本
        known_negatives: 对应known_positives的负例样本
        target_positives: 需要合成负例的目标正例样本
        k: 考虑的最近邻数量
        power: 距离权重的幂次，控制距离对权重的影响程度
        output_dir: 输出目录
        
    返回:
        synthetic_negatives: 为target_positives合成的负例样本
        nearest_indices: 每个目标样本使用的最近邻索引
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 计算已知样本对的转移向量(正例-负例)
    print("计算已知正负例对的转移向量...")
    transfer_vectors = known_positives - known_negatives
    
    # 归一化特征用于计算余弦相似度
    known_pos_norm = np.linalg.norm(known_positives, axis=1, keepdims=True)
    known_pos_normalized = known_positives / known_pos_norm
    
    target_pos_norm = np.linalg.norm(target_positives, axis=1, keepdims=True)
    target_pos_normalized = target_positives / target_pos_norm
    
    # 创建Faiss索引用于快速最近邻搜索
    print(f"为已知正例创建Faiss索引...")
    dim = known_pos_normalized.shape[1]
    index = faiss.IndexFlatIP(dim)  # 使用内积计算余弦相似度(向量已归一化)
    index.add(known_pos_normalized)
    
    # 为每个目标正例找到k个最近的已知正例
    print(f"为每个目标正例查找top-{k}个最近的已知正例...")
    similarities, indices = index.search(target_pos_normalized, k)
    
    # 获取k个最近已知正例的转移向量并应用反距离加权
    print(f"对来自top-{k}个最近邻的转移向量应用反距离加权...")
    synthetic_negatives = np.zeros_like(target_positives)
    
    # 存储所有权重用于可视化
    all_weights = []
    
    for i in range(len(target_positives)):
        # 获取k个最近邻的转移向量
        k_nearest_indices = indices[i]
        k_nearest_transfer_vectors = transfer_vectors[k_nearest_indices]
        
        # 获取相似度并转换为距离(余弦距离 = 1 - 余弦相似度)
        distances = 1 - similarities[i]
        
        # 应用反距离加权
        # 处理距离为0的特殊情况(完全相同的样本)
        if np.min(distances) == 0:
            # 如果有距离为0的样本，只使用这些样本(权重为1，其他为0)
            weights = np.zeros_like(distances)
            weights[distances == 0] = 1
            weights = weights / np.sum(weights)  # 归一化权重和为1
        else:
            # 计算反距离权重: w_i = (1/d_i^p) / sum(1/d_j^p)
            weights = (1.0 / np.power(distances, power))
            weights = weights / np.sum(weights)  # 归一化权重和为1
        
        # 存储权重用于可视化
        all_weights.extend(weights)
        
        # 应用加权平均到转移向量
        weighted_transfer_vector = np.zeros_like(k_nearest_transfer_vectors[0])
        for j in range(len(weights)):
            weighted_transfer_vector += weights[j] * k_nearest_transfer_vectors[j]
        
        # 应用加权转移向量创建合成负例
        synthetic_negatives[i] = target_positives[i] - weighted_transfer_vector
    
    # 计算目标正例与其最近已知正例之间相似度的统计数据
    mean_similarity = np.mean(similarities[:, 0])
    median_similarity = np.median(similarities[:, 0])
    min_similarity = np.min(similarities[:, 0])
    max_similarity = np.max(similarities[:, 0])
    
    # 保存相似度统计数据
    with open(f'{output_dir}/idw_nearest_neighbor_stats.txt', 'w') as f:
        f.write("反距离加权最近邻统计\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"目标样本数量: {len(target_positives)}\n")
        f.write(f"已知样本数量: {len(known_positives)}\n")
        f.write(f"使用的top-k邻居: {k}\n")
        f.write(f"IDW幂次参数: {power}\n\n")
        f.write(f"与最近邻的平均相似度: {mean_similarity:.4f}\n")
        f.write(f"与最近邻的中位数相似度: {median_similarity:.4f}\n")
        f.write(f"与最近邻的最小相似度: {min_similarity:.4f}\n")
        f.write(f"与最近邻的最大相似度: {max_similarity:.4f}\n")
    
    # 绘制与最近邻相似度的直方图
    plt.figure(figsize=(10, 6))
    plt.hist(similarities[:, 0], bins=50, alpha=0.7)
    plt.axvline(mean_similarity, color='r', linestyle='--', label=f'均值: {mean_similarity:.4f}')
    plt.axvline(median_similarity, color='g', linestyle='--', label=f'中位数: {median_similarity:.4f}')
    plt.xlabel('与最近已知正例的余弦相似度')
    plt.ylabel('频率')
    plt.title('与最近已知正例的相似度分布 (IDW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_dir}/idw_nearest_neighbor_histogram.png', dpi=300)
    
    # 绘制IDW权重的直方图
    plt.figure(figsize=(10, 6))
    plt.hist(all_weights, bins=50, alpha=0.7)
    plt.xlabel('IDW权重')
    plt.ylabel('频率')
    plt.title(f'IDW权重分布 (power={power})')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_dir}/idw_weights_histogram.png', dpi=300)
    
    print(f"反距离加权最近邻统计已保存到 '{output_dir}/idw_nearest_neighbor_stats.txt'")
    print(f"反距离加权最近邻直方图已保存到 '{output_dir}/idw_nearest_neighbor_histogram.png'")
    print(f"IDW权重直方图已保存到 '{output_dir}/idw_weights_histogram.png'")
    
    return synthetic_negatives, indices

def analyze_idw_parameters(known_positives, known_negatives, target_positives, target_negatives_real, 
                          powers=[1, 2, 3, 4, 5], 
                          k=20, 
                          output_dir="idw_parameter_analysis"):
    """
    分析不同IDW参数对合成负例质量的影响
    
    参数:
        known_positives: 已知的正例样本
        known_negatives: 已知的负例样本
        target_positives: 目标正例样本
        target_negatives_real: 对应目标正例的真实负例样本
        powers: 要分析的幂次参数列表
        k: 考虑的最近邻数量
        output_dir: 输出目录
        
    返回:
        best_params: 包含最佳参数的字典 (power)
        best_similarity: 达到的最佳平均余弦相似度
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 存储不同参数组合的结果
    results = []
    
    # 寻找最佳参数组合
    best_similarity = 0
    best_params = {'power': None}
    
    # 分析每个参数组合
    for power in powers:
        print(f"分析IDW参数 power={power}...")
        
        # 使用当前参数合成负例
        synthetic_negatives, _ = synthesize_negatives_with_idw(
            known_positives,
            known_negatives,
            target_positives,
            k=k,
            power=power,
            output_dir=os.path.join(output_dir, f"idw_power{power}")
        )
        
        # 计算合成负例与真实负例之间的余弦相似度
        synthetic_neg_norm = np.linalg.norm(synthetic_negatives, axis=1, keepdims=True)
        synthetic_neg_normalized = synthetic_negatives / synthetic_neg_norm
        
        real_neg_norm = np.linalg.norm(target_negatives_real, axis=1, keepdims=True)
        real_neg_normalized = target_negatives_real / real_neg_norm
        
        # 计算每对样本的余弦相似度
        cosine_similarities = np.sum(synthetic_neg_normalized * real_neg_normalized, axis=1)
        
        # 计算平均余弦相似度
        mean_cosine = np.mean(cosine_similarities)
        
        # 存储结果
        results.append({
            'power': power,
            'mean_cosine': mean_cosine
        })
        
        # 如果当前参数更好，则更新最佳参数
        if mean_cosine > best_similarity:
            best_similarity = mean_cosine
            best_params = {'power': power}
    
    # 将结果保存到文件
    with open(f'{output_dir}/idw_parameter_analysis_results.txt', 'w') as f:
        f.write("IDW参数分析结果\n")
        f.write("=" * 50 + "\n\n")
        f.write("幂次参数\t平均余弦相似度\n")
        for result in results:
            f.write(f"{result['power']}\t{result['mean_cosine']:.4f}\n")
        f.write("\n")
        f.write(f"最佳参数: power={best_params['power']}\n")
        f.write(f"最佳平均余弦相似度: {best_similarity:.4f}\n")
    
    # 绘制参数趋势图
    plt.figure(figsize=(10, 6))
    plt.plot([result['power'] for result in results], 
             [result['mean_cosine'] for result in results], 
             'o-', linewidth=2)
    plt.xlabel('幂次参数 (power)')
    plt.ylabel('平均余弦相似度')
    plt.title('IDW参数分析: 幂次参数对平均余弦相似度的影响')
    plt.grid(True, alpha=0.3)
    
    # 添加数据标签
    for result in results:
        plt.text(result['power'], result['mean_cosine'], 
                f"{result['mean_cosine']:.4f}", 
                ha='center', va='bottom')
    
    plt.savefig(f'{output_dir}/idw_parameter_trend.png', dpi=300)
    
    print(f"IDW参数分析结果已保存到 '{output_dir}/idw_parameter_analysis_results.txt'")
    print(f"IDW参数趋势图已保存到 '{output_dir}/idw_parameter_trend.png'")
    
    return best_params, best_similarity

def compare_knn_and_idw(known_positives, known_negatives, target_positives, target_negatives_real, 
                        k_values=[5, 10, 20, 50, 100], 
                        idw_params={'power': 2},
                        output_dir="knn_vs_idw_comparison"):
    """
    直接对比KNN和IDW方法在合成负例任务上的性能
    
    参数:
        known_positives: 已知的正例样本
        known_negatives: 已知的负例样本
        target_positives: 目标正例样本
        target_negatives_real: 目标正例对应的真实负例样本
        k_values: 要测试的k值列表
        idw_params: IDW参数字典，包含power
        output_dir: 输出目录
        
    返回:
        knn_results: KNN方法的结果
        idw_results: IDW方法的结果
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 存储结果
    knn_results = []
    idw_results = []
    
    # 对每个k值进行测试
    for k in k_values:
        print(f"\n测试 k={k} 的KNN和IDW方法...")
        
        # 1. 使用KNN方法合成负例
        print(f"使用KNN方法 (k={k}) 合成负例...")
        knn_negatives, _ = synthesize_negatives_from_known_pairs(
            known_positives,
            known_negatives,
            target_positives,
            k=k,
            output_dir=os.path.join(output_dir, f"knn_k{k}")
        )
        
        # 计算KNN合成负例与真实负例的相似度
        knn_neg_norm = np.linalg.norm(knn_negatives, axis=1, keepdims=True)
        knn_neg_normalized = knn_negatives / knn_neg_norm
        
        real_neg_norm = np.linalg.norm(target_negatives_real, axis=1, keepdims=True)
        real_neg_normalized = target_negatives_real / real_neg_norm
        
        knn_similarities = np.sum(knn_neg_normalized * real_neg_normalized, axis=1)
        knn_mean = np.mean(knn_similarities)
        knn_median = np.median(knn_similarities)
        
        knn_results.append({
            'k': k,
            'mean': knn_mean,
            'median': knn_median,
            'similarities': knn_similarities
        })
        
        # 2. 使用IDW方法合成负例
        print(f"使用IDW方法 (k={k}, power={idw_params['power']}) 合成负例...")
        idw_negatives, _ = synthesize_negatives_with_idw(
            known_positives,
            known_negatives,
            target_positives,
            k=k,
            power=idw_params['power'],
            output_dir=os.path.join(output_dir, f"idw_k{k}")
        )
        
        # 计算IDW合成负例与真实负例的相似度
        idw_neg_norm = np.linalg.norm(idw_negatives, axis=1, keepdims=True)
        idw_neg_normalized = idw_negatives / idw_neg_norm
        
        idw_similarities = np.sum(idw_neg_normalized * real_neg_normalized, axis=1)
        idw_mean = np.mean(idw_similarities)
        idw_median = np.median(idw_similarities)
        
        idw_results.append({
            'k': k,
            'mean': idw_mean,
            'median': idw_median,
            'similarities': idw_similarities
        })
        
        # 3. 绘制当前k值下KNN和IDW方法的对比直方图
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.hist(knn_similarities, bins=50, alpha=0.7, color='blue')
        plt.axvline(knn_mean, color='r', linestyle='--', label=f'均值: {knn_mean:.4f}')
        plt.axvline(knn_median, color='g', linestyle='--', label=f'中位数: {knn_median:.4f}')
        plt.xlabel('余弦相似度')
        plt.ylabel('频率')
        plt.title(f'KNN方法 (k={k}) 合成负例与真实负例的相似度')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.hist(idw_similarities, bins=50, alpha=0.7, color='orange')
        plt.axvline(idw_mean, color='r', linestyle='--', label=f'均值: {idw_mean:.4f}')
        plt.axvline(idw_median, color='g', linestyle='--', label=f'中位数: {idw_median:.4f}')
        plt.xlabel('余弦相似度')
        plt.ylabel('频率')
        plt.title(f'IDW方法 (k={k}) 合成负例与真实负例的相似度')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/comparison_k{k}_histogram.png', dpi=300)
        plt.close()
        
        # 4. 保存当前k值的对比结果
        with open(f'{output_dir}/comparison_k{k}_results.txt', 'w') as f:
            f.write(f"KNN vs IDW 对比结果 (k={k})\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"KNN方法 (k={k}):\n")
            f.write(f"  均值相似度: {knn_mean:.4f}\n")
            f.write(f"  中位数相似度: {knn_median:.4f}\n\n")
            f.write(f"IDW方法 (k={k}, power={idw_params['power']}):\n")
            f.write(f"  均值相似度: {idw_mean:.4f}\n")
            f.write(f"  中位数相似度: {idw_median:.4f}\n\n")
            f.write(f"相对提升:\n")
            f.write(f"  均值提升: {(idw_mean - knn_mean) / knn_mean * 100:.2f}%\n")
            f.write(f"  中位数提升: {(idw_median - knn_median) / knn_median * 100:.2f}%\n")
    
    # 5. 绘制不同k值下KNN和IDW方法的性能趋势图
    plt.figure(figsize=(12, 8))
    
    # 绘制均值趋势
    plt.subplot(2, 1, 1)
    plt.plot(k_values, [result['mean'] for result in knn_results], 'o-', color='blue', label='KNN方法')
    plt.plot(k_values, [result['mean'] for result in idw_results], 's--', color='orange', label='IDW方法')
    plt.xlabel('k值')
    plt.ylabel('平均余弦相似度')
    plt.title('不同k值下KNN和IDW方法的平均相似度对比')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # 绘制中位数趋势
    plt.subplot(2, 1, 2)
    plt.plot(k_values, [result['median'] for result in knn_results], 'o-', color='blue', label='KNN方法')
    plt.plot(k_values, [result['median'] for result in idw_results], 's--', color='orange', label='IDW方法')
    plt.xlabel('k值')
    plt.ylabel('中位数余弦相似度')
    plt.title('不同k值下KNN和IDW方法的中位数相似度对比')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/knn_vs_idw_trend.png', dpi=300)
    plt.close()
    
    # 6. 保存总体对比结果
    with open(f'{output_dir}/overall_comparison_results.txt', 'w') as f:
        f.write("KNN vs IDW 总体对比结果\n")
        f.write("=" * 50 + "\n\n")
        f.write("k值\tKNN均值\tIDW均值\t提升(%)\tKNN中位数\tIDW中位数\t提升(%)\n")
        for i, k in enumerate(k_values):
            knn_mean = knn_results[i]['mean']
            idw_mean = idw_results[i]['mean']
            knn_median = knn_results[i]['median']
            idw_median = idw_results[i]['median']
            mean_improvement = (idw_mean - knn_mean) / knn_mean * 100
            median_improvement = (idw_median - knn_median) / knn_median * 100
            f.write(f"{k}\t{knn_mean:.4f}\t{idw_mean:.4f}\t{mean_improvement:.2f}\t{knn_median:.4f}\t{idw_median:.4f}\t{median_improvement:.2f}\n")
    
    print(f"KNN vs IDW 对比结果已保存到 '{output_dir}/overall_comparison_results.txt'")
    print(f"KNN vs IDW 趋势图已保存到 '{output_dir}/knn_vs_idw_trend.png'")
    
    return knn_results, idw_results

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='Transfer Vector Analysis and Synthetic Negative Generation')
    parser.add_argument('--seed', type=int, default=100, help='Random seed')
    parser.add_argument('--k', type=int, default=10, help='Number of nearest neighbors for transfer vector averaging')
    parser.add_argument('--n_known_pairs', type=int, default=1000, help='Number of known positive-negative pairs')
    parser.add_argument('--output_dir', type=str, default=None, help='Custom output directory name (optional)')
    parser.add_argument('--analyze_k_trend', action='store_true', help='Analyze trend for different k values')
    parser.add_argument('--k_values', type=str, default='100,200,300,500,1000,2000', help='Comma-separated k values for trend analysis')
    parser.add_argument('--use_idw', action='store_true', help='Use IDW for transfer vector weighting')
    parser.add_argument('--idw_power', type=float, default=2.0, help='Power parameter for IDW')
    parser.add_argument('--analyze_idw_params', action='store_true', help='Analyze different IDW parameters')
    parser.add_argument('--compare_knn_idw', action='store_true', help='Compare KNN and IDW methods')
    parser.add_argument('--compare_k_values', type=str, default='5,10,20,50,100', help='Comma-separated k values for KNN vs IDW comparison')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 设置超参数
    k_neighbors = args.k  # 使用top-k临近的平均vector作为合成的转移向量
    n_known_pairs = args.n_known_pairs  # 已知对的数量
    
    # Create output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = f"transfer_vector_results_seed{args.seed}_k{args.k}_pairs{args.n_known_pairs}"
        if args.use_idw:
            output_dir += f"_idw_power{args.idw_power}"
        if args.compare_knn_idw:
            output_dir += "_knn_vs_idw_comparison"
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存实验配置信息
    with open(f'{output_dir}/experiment_config.txt', 'w') as f:
        f.write("实验配置\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"随机种子: {args.seed}\n")
        f.write(f"已知样本对数量: {n_known_pairs}\n")
        f.write("目标正例: 除已知样本对外的所有剩余样本\n")
        f.write(f"转移向量平均的邻居数量: {k_neighbors}\n")
        if args.use_idw:
            f.write(f"使用IDW进行转移向量加权\n")
            f.write(f"IDW幂次参数: {args.idw_power}\n")
        if args.analyze_k_trend:
            f.write(f"k值趋势分析: {args.k_values}\n")
        if args.analyze_idw_params:
            f.write("分析不同IDW参数\n")
        if args.compare_knn_idw:
            f.write(f"对比KNN和IDW方法: {args.compare_k_values}\n")
    
    # Load feature files
    print("加载特征文件...")
    
    # Load merged feature files (samples, 2, dim, feature_dim)
    #train_features = np.load('/nobackup2/taoleitian/rm/embeddings/qwen_instruct/train_10K_AceMath.npy')
    train_features = np.load('/nobackup2/taoleitian/rm/embeddings/qwen_instruct/train_100k.npy')
    print(f"训练集特征形状: {train_features.shape}")
    
    # Extract positive and negative examples
    train_positive_features = train_features[:, 0]  # Positive examples
    train_negative_features = train_features[:, 1]  # Negative examples
    
    print(f"训练集正例特征形状: {train_positive_features.shape}")
    print(f"训练集负例特征形状: {train_negative_features.shape}")
    
    # Get last layer features
    last_layer_idx = -1
    
    train_positive_last_layer = train_positive_features[:, last_layer_idx, :]
    train_negative_last_layer = train_negative_features[:, last_layer_idx, :]
    
    print(f"使用最后一层 (层 {last_layer_idx}) 特征进行计算")
    
    # 1. 首先计算所有转移向量之间的余弦相似度
    print("\n计算训练集中所有转移向量之间的余弦相似度...")
    transfer_cosine_similarities = compute_transfer_vector_cosine_similarity(
        train_positive_last_layer,
        train_negative_last_layer,
        k=1,
        output_dir=os.path.join(output_dir, "all_transfer_vectors")
    )
    
    # 2. 选择一部分样本作为已知对
    total_samples = len(train_positive_last_layer)
    
    print(f"选择 {n_known_pairs} 个样本作为已知的正负例对...")
    known_indices = np.random.choice(total_samples, n_known_pairs, replace=False)
    
    known_positives = train_positive_last_layer[known_indices]
    known_negatives = train_negative_last_layer[known_indices]
    
    # 3. 使用所有剩余样本作为目标正例，需要合成负例
    available_indices = np.setdiff1d(np.arange(total_samples), known_indices)
    target_indices = available_indices  # 使用所有剩余的样本
    
    target_positives = train_positive_last_layer[target_indices]
    target_negatives_real = train_negative_last_layer[target_indices]  # 真实的负例，用于后续比较
    
    print(f"选择了 {len(target_positives)} 个需要合成负例的目标正例")
    
    # 如果需要对比KNN和IDW方法
    if args.compare_knn_idw:
        print("\n对比KNN和IDW方法...")
        compare_k_values = [int(k) for k in args.compare_k_values.split(',')]
        idw_params = {
            'power': args.idw_power
        }
        knn_results, idw_results = compare_knn_and_idw(
            known_positives,
            known_negatives,
            target_positives,
            target_negatives_real,
            k_values=compare_k_values,
            idw_params=idw_params,
            output_dir=os.path.join(output_dir, "knn_vs_idw_comparison")
        )
        
        # 找出性能最好的方法和k值
        best_knn_idx = np.argmax([result['mean'] for result in knn_results])
        best_idw_idx = np.argmax([result['mean'] for result in idw_results])
        
        best_knn_k = compare_k_values[best_knn_idx]
        best_idw_k = compare_k_values[best_idw_idx]
        
        best_knn_mean = knn_results[best_knn_idx]['mean']
        best_idw_mean = idw_results[best_idw_idx]['mean']
        
        print(f"KNN方法最佳性能: k={best_knn_k}, 平均相似度={best_knn_mean:.4f}")
        print(f"IDW方法最佳性能: k={best_idw_k}, 平均相似度={best_idw_mean:.4f}")
        
        if best_idw_mean > best_knn_mean:
            print(f"IDW方法优于KNN方法，提升了 {(best_idw_mean - best_knn_mean) / best_knn_mean * 100:.2f}%")
            # 更新当前参数为最佳IDW参数
            args.use_idw = True
            args.k = best_idw_k
        else:
            print(f"KNN方法优于IDW方法，提升了 {(best_knn_mean - best_idw_mean) / best_idw_mean * 100:.2f}%")
            # 更新当前参数为最佳KNN参数
            args.use_idw = False
            args.k = best_knn_k
    
    # 如果需要分析不同k值的趋势
    if args.analyze_k_trend:
        print("\n分析不同k值的趋势...")
        k_values = [int(k) for k in args.k_values.split(',')]
        k_mean_similarities, k_th_similarities = analyze_k_values_trend(
            known_positives,
            known_negatives,
            target_positives,
            target_negatives_real,
            k_values=k_values,
            output_dir=os.path.join(output_dir, "k_trend_analysis")
        )
    
    # 如果需要分析不同IDW参数
    if args.analyze_idw_params:
        print("\n分析不同IDW参数...")
        best_params, best_similarity = analyze_idw_parameters(
            known_positives,
            known_negatives,
            target_positives,
            target_negatives_real,
            powers=[1, 2, 3, 4, 5],
            k=k_neighbors,
            output_dir=os.path.join(output_dir, "idw_parameter_analysis")
        )
        print(f"最佳IDW参数: power={best_params['power']}")
        print(f"最佳平均余弦相似度: {best_similarity:.4f}")
        
        # 使用最佳参数更新当前参数
        args.idw_power = best_params['power']
    
    # 4. 为目标正例合成负例
    print("为目标正例合成负例...")
    if args.use_idw:
        # 使用IDW方法合成负例
        synthetic_negatives, nearest_indices = synthesize_negatives_with_idw(
            known_positives,
            known_negatives,
            target_positives,
            k=k_neighbors,
            power=args.idw_power,
            output_dir=os.path.join(output_dir, "idw_synthetic_negatives")
        )
    else:
        # 使用原始方法合成负例
        synthetic_negatives, nearest_indices = synthesize_negatives_from_known_pairs(
            known_positives,
            known_negatives,
            target_positives,
            k=k_neighbors,
            output_dir=os.path.join(output_dir, "synthetic_negatives")
        )
    
    # 5. 计算合成负例与真实负例之间的相似度
    print("\n计算合成负例与真实负例之间的相似度...")
    
    # 计算余弦相似度
    synthetic_neg_norm = np.linalg.norm(synthetic_negatives, axis=1, keepdims=True)
    synthetic_neg_normalized = synthetic_negatives / synthetic_neg_norm
    
    real_neg_norm = np.linalg.norm(target_negatives_real, axis=1, keepdims=True)
    real_neg_normalized = target_negatives_real / real_neg_norm
    
    # 计算每对合成负例和真实负例之间的余弦相似度
    cosine_similarities = np.sum(synthetic_neg_normalized * real_neg_normalized, axis=1)
    
    # 计算统计数据
    mean_cosine = np.mean(cosine_similarities)
    median_cosine = np.median(cosine_similarities)
    min_cosine = np.min(cosine_similarities)
    max_cosine = np.max(cosine_similarities)
    
    # 保存结果
    with open(f'{output_dir}/synthetic_vs_real_similarity.txt', 'w') as f:
        f.write("合成负例与真实负例相似度统计\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"样本数量: {len(cosine_similarities)}\n")
        f.write(f"平均余弦相似度: {mean_cosine:.4f}\n")
        f.write(f"中位数余弦相似度: {median_cosine:.4f}\n")
        f.write(f"最小余弦相似度: {min_cosine:.4f}\n")
        f.write(f"最大余弦相似度: {max_cosine:.4f}\n")
    
    # 绘制余弦相似度直方图
    plt.figure(figsize=(10, 6))
    plt.hist(cosine_similarities, bins=50, alpha=0.7)
    plt.axvline(mean_cosine, color='r', linestyle='--', label=f'均值: {mean_cosine:.4f}')
    plt.axvline(median_cosine, color='g', linestyle='--', label=f'中位数: {median_cosine:.4f}')
    plt.xlabel('余弦相似度')
    plt.ylabel('频率')
    plt.title('合成负例与真实负例之间的相似度')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_dir}/synthetic_vs_real_similarity_histogram.png', dpi=300)
    
    print(f"合成负例与真实负例相似度结果已保存到 '{output_dir}/synthetic_vs_real_similarity.txt'")
    print(f"合成负例与真实负例相似度直方图已保存到 '{output_dir}/synthetic_vs_real_similarity_histogram.png'")

if __name__ == "__main__":
    main() 