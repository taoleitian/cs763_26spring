import os
import numpy as np
import faiss
import matplotlib.pyplot as plt
from tqdm import tqdm

def cosine_similarity(a, b):
    """计算两个向量的余弦相似度"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def analyze_nn_negative_similarity(train_features, k=1, output_dir="nn_negative_similarity_results"):
    """
    分析正样本最近邻的负样本相似度
    
    参数:
        train_features: 训练集特征，形状为 [n_samples, 2, n_layers, dim] 或 [n_samples, 2, dim]
        k: 最近邻数量
        output_dir: 输出目录
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 确保特征维度正确
    if len(train_features.shape) == 4:  # [n_samples, 2, n_layers, dim]
        # 使用最后一层特征
        train_features = train_features[:, :, -1, :]
    
    # 分离正负样本
    positive_features = train_features[:, 0]  # [n_samples, dim]
    negative_features = train_features[:, 1]  # [n_samples, dim]
    
    print(f"正样本数量: {len(positive_features)}")
    print(f"负样本数量: {len(negative_features)}")
    
    # 归一化特征用于余弦相似度计算
    pos_norm = np.linalg.norm(positive_features, axis=1, keepdims=True)
    pos_normalized = positive_features / pos_norm
    
    # 创建Faiss索引
    print(f"创建Faiss索引...")
    dim = pos_normalized.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(pos_normalized)
    
    # 找到每个正样本的k个最近邻
    print(f"查找每个正样本的{k}个最近邻...")
    similarities, indices = index.search(pos_normalized, k + 1)  # +1是因为包含自身
    
    # 移除自身（第一个最近邻）
    indices = indices[:, 1:]
    similarities = similarities[:, 1:]
    
    # 计算每个正样本对应的负样本与其最近邻的负样本之间的余弦相似度
    print("计算负样本之间的余弦相似度...")
    negative_similarities = []
    
    for i in tqdm(range(len(positive_features))):
        # 获取当前正样本对应的负样本
        current_negative = negative_features[i]
        
        # 获取当前正样本的最近邻对应的负样本
        nn_negatives = negative_features[indices[i]]
        
        # 计算余弦相似度
        for nn_negative in nn_negatives:
            sim = cosine_similarity(current_negative, nn_negative)
            negative_similarities.append(sim)
    
    negative_similarities = np.array(negative_similarities)
    
    # 计算统计信息
    mean_similarity = np.mean(negative_similarities)
    median_similarity = np.median(negative_similarities)
    std_similarity = np.std(negative_similarities)
    min_similarity = np.min(negative_similarities)
    max_similarity = np.max(negative_similarities)
    
    print("\n负样本相似度统计:")
    print(f"平均值: {mean_similarity:.4f}")
    print(f"中位数: {median_similarity:.4f}")
    print(f"标准差: {std_similarity:.4f}")
    print(f"最小值: {min_similarity:.4f}")
    print(f"最大值: {max_similarity:.4f}")
    
    # 绘制相似度分布直方图
    plt.figure(figsize=(10, 6))
    plt.hist(negative_similarities, bins=50, edgecolor='black')
    plt.xlabel('Cosine Similarity')
    plt.ylabel('Frequency')
    plt.title(f'Distribution of Negative Sample Similarities\n' + 
             f'Mean: {mean_similarity:.4f}, Median: {median_similarity:.4f}')
    plt.savefig(f'{output_dir}/negative_similarity_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 保存结果
    results = {
        'mean_similarity': mean_similarity,
        'median_similarity': median_similarity,
        'std_similarity': std_similarity,
        'min_similarity': min_similarity,
        'max_similarity': max_similarity,
        'all_similarities': negative_similarities.tolist()
    }
    
    with open(f'{output_dir}/results.txt', 'w') as f:
        f.write("负样本相似度分析结果\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"正样本数量: {len(positive_features)}\n")
        f.write(f"负样本数量: {len(negative_features)}\n")
        f.write(f"最近邻数量: {k}\n\n")
        f.write("相似度统计:\n")
        f.write(f"平均值: {mean_similarity:.4f}\n")
        f.write(f"中位数: {median_similarity:.4f}\n")
        f.write(f"标准差: {std_similarity:.4f}\n")
        f.write(f"最小值: {min_similarity:.4f}\n")
        f.write(f"最大值: {max_similarity:.4f}\n")
    
    return results

def main():
    # 加载训练数据
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/test.npy")
    print(f"训练数据形状: {train_features.shape}")
    
    # 分析不同k值的结果
    k_values = [1, 2, 5, 10]
    all_results = {}
    
    for k in k_values:
        print(f"\n分析k={k}的情况...")
        output_dir = f"nn_negative_similarity_k{k}"
        results = analyze_nn_negative_similarity(train_features, k=k, output_dir=output_dir)
        all_results[k] = results
    
    # 绘制不同k值的对比图
    plt.figure(figsize=(12, 6))
    for k in k_values:
        plt.hist(all_results[k]['all_similarities'], bins=50, alpha=0.5, label=f'k={k}')
    
    plt.xlabel('Cosine Similarity')
    plt.ylabel('Frequency')
    plt.title('Distribution of Negative Sample Similarities for Different k Values')
    plt.legend()
    plt.savefig('nn_negative_similarity_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 保存所有k值的对比结果
    with open('nn_negative_similarity_comparison.txt', 'w') as f:
        f.write("不同k值的负样本相似度对比\n")
        f.write("=" * 50 + "\n\n")
        for k in k_values:
            results = all_results[k]
            f.write(f"k={k}:\n")
            f.write(f"平均值: {results['mean_similarity']:.4f}\n")
            f.write(f"中位数: {results['median_similarity']:.4f}\n")
            f.write(f"标准差: {results['std_similarity']:.4f}\n")
            f.write(f"最小值: {results['min_similarity']:.4f}\n")
            f.write(f"最大值: {results['max_similarity']:.4f}\n\n")

if __name__ == "__main__":
    main() 