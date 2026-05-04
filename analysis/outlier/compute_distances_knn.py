import numpy as np
import torch
import faiss
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

def compute_knn_distances(query_features, reference_features, k=5):
    """
    计算query_features中每个点到reference_features的KNN距离
    
    参数:
        query_features: 查询特征，形状为 [n_queries, dim]
        reference_features: 参考特征，形状为 [n_references, dim]
        k: 近邻数量
        
    返回:
        distances: 每个查询点到其k个最近邻的距离，形状为 [n_queries, k]
        indices: 每个查询点的k个最近邻的索引，形状为 [n_queries, k]
    """
    # 归一化特征
    query_norm = np.linalg.norm(query_features, axis=1, keepdims=True)
    reference_norm = np.linalg.norm(reference_features, axis=1, keepdims=True)
    
    query_normalized = query_features / query_norm
    reference_normalized = reference_features / reference_norm
    
    # 创建Faiss索引
    dim = reference_normalized.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(reference_normalized)
    
    # 搜索最近邻
    distances, indices = index.search(query_normalized, k)
    
    return distances, indices

def compute_and_save_distances(query_name, query_features, ref_name, ref_features, k=5, output_dir="distances_results"):
    """
    计算查询特征到参考特征的距离并保存结果
    
    参数:
        query_name: 查询特征的名称
        query_features: 查询特征
        ref_name: 参考特征的名称
        ref_features: 参考特征
        k: 近邻数量
        output_dir: 输出目录
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 计算KNN距离
    print(f"计算{query_name}到{ref_name}的{k}个最近邻距离...")
    distances, indices = compute_knn_distances(query_features, ref_features, k)
    
    # 计算统计信息
    mean_distances = np.mean(distances, axis=1)
    min_distances = distances[:, 0]  # 到最近邻的距离
    
    print(f"{query_name}到{ref_name}的平均KNN距离: {np.mean(mean_distances):.4f} ± {np.std(mean_distances):.4f}")
    print(f"{query_name}到{ref_name}的最小KNN距离: {np.mean(min_distances):.4f} ± {np.std(min_distances):.4f}")
    
    # 绘制距离分布直方图
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.hist(min_distances, bins=50, alpha=0.7)
    plt.title(f'{query_name}到{ref_name}的最近距离分布')
    plt.xlabel('距离')
    plt.ylabel('频率')
    
    plt.subplot(1, 2, 2)
    plt.hist(mean_distances, bins=50, alpha=0.7)
    plt.title(f'{query_name}到{ref_name}的平均{k}NN距离分布')
    plt.xlabel('平均距离')
    plt.ylabel('频率')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/{query_name}_to_{ref_name}_distances.png', dpi=300)
    print(f"距离分布图已保存为 '{output_dir}/{query_name}_to_{ref_name}_distances.png'")
    
    # 保存距离数据
    np.save(f'{output_dir}/{query_name}_to_{ref_name}_distances.npy', distances)
    np.save(f'{output_dir}/{query_name}_to_{ref_name}_indices.npy', indices)
    
    # 找出距离最大和最小的样本
    max_dist_idx = np.argmax(min_distances)
    min_dist_idx = np.argmin(min_distances)
    
    print(f"距离最大的{query_name}样本索引: {max_dist_idx}, 距离值: {min_distances[max_dist_idx]:.4f}")
    print(f"距离最小的{query_name}样本索引: {min_dist_idx}, 距离值: {min_distances[min_dist_idx]:.4f}")
    
    # 返回统计信息
    return {
        'mean_distance': np.mean(mean_distances),
        'std_mean_distance': np.std(mean_distances),
        'min_distance': np.mean(min_distances),
        'std_min_distance': np.std(min_distances),
        'max_dist_idx': max_dist_idx,
        'max_dist_value': min_distances[max_dist_idx],
        'min_dist_idx': min_dist_idx,
        'min_dist_value': min_distances[min_dist_idx]
    }

def main():
    # 创建输出目录
    output_dir = "distances_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载特征
    print("加载特征文件...")
    
    # 测试集特征
    test_positive_features = np.load("/nobackup2/taoleitian/rm/embeddings/TEST_2K_positive_QWEN25.npy")
    test_negative_features = np.load("/nobackup2/taoleitian/rm/embeddings/TEST_2K_negative_QWEN25.npy")
    
    # 训练集特征
    train_positive_features = np.load("/nobackup2/taoleitian/rm/embeddings/train_10k_positive_AceMath.npy")
    train_negative_features = np.load("/nobackup2/taoleitian/rm/embeddings/train_10k_negative_AceMath.npy")
    
    print(f"测试集Positive特征形状: {test_positive_features.shape}")
    print(f"测试集Negative特征形状: {test_negative_features.shape}")
    print(f"训练集Positive特征形状: {train_positive_features.shape}")
    print(f"训练集Negative特征形状: {train_negative_features.shape}")
    
    # 获取最后一层特征
    last_layer_idx = test_positive_features.shape[1] - 1
    
    test_positive_last_layer = test_positive_features[:, last_layer_idx, :]
    test_negative_last_layer = test_negative_features[:, last_layer_idx, :]
    train_positive_last_layer = train_positive_features[:, last_layer_idx, :]
    train_negative_last_layer = train_negative_features[:, last_layer_idx, :]
    
    print(f"使用最后一层(第{last_layer_idx}层)特征进行计算")
    
    # 设置K值
    k = 5
    
    # 计算四种组合的距离
    results = {}
    
    # 1. 测试集Positive到训练集Positive的距离
    results['test_pos_to_train_pos'] = compute_and_save_distances(
        'test_positive', test_positive_last_layer, 
        'train_positive', train_positive_last_layer, 
        k, output_dir
    )
    
    # 2. 测试集Positive到训练集Negative的距离
    results['test_pos_to_train_neg'] = compute_and_save_distances(
        'test_positive', test_positive_last_layer, 
        'train_negative', train_negative_last_layer, 
        k, output_dir
    )
    
    # 3. 测试集Negative到训练集Positive的距离
    results['test_neg_to_train_pos'] = compute_and_save_distances(
        'test_negative', test_negative_last_layer, 
        'train_positive', train_positive_last_layer, 
        k, output_dir
    )
    
    # 4. 测试集Negative到训练集Negative的距离
    results['test_neg_to_train_neg'] = compute_and_save_distances(
        'test_negative', test_negative_last_layer, 
        'train_negative', train_negative_last_layer, 
        k, output_dir
    )
    
    # 保存汇总结果
    with open(f'{output_dir}/summary_results.txt', 'w') as f:
        f.write("距离计算汇总结果\n")
        f.write("=" * 50 + "\n\n")
        
        for name, result in results.items():
            f.write(f"{name}:\n")
            f.write(f"  平均KNN距离: {result['mean_distance']:.4f} ± {result['std_mean_distance']:.4f}\n")
            f.write(f"  最小KNN距离: {result['min_distance']:.4f} ± {result['std_min_distance']:.4f}\n")
            f.write(f"  距离最大样本索引: {result['max_dist_idx']}, 距离值: {result['max_dist_value']:.4f}\n")
            f.write(f"  距离最小样本索引: {result['min_dist_idx']}, 距离值: {result['min_dist_value']:.4f}\n\n")
    
    print(f"汇总结果已保存到 '{output_dir}/summary_results.txt'")
    
    # 绘制对比图
    plt.figure(figsize=(15, 10))
    
    # 提取各组合的最小距离
    min_distances = {
        'test_pos→train_pos': results['test_pos_to_train_pos']['min_distance'],
        'test_pos→train_neg': results['test_pos_to_train_neg']['min_distance'],
        'test_neg→train_pos': results['test_neg_to_train_pos']['min_distance'],
        'test_neg→train_neg': results['test_neg_to_train_neg']['min_distance']
    }
    
    # 绘制柱状图
    plt.bar(range(len(min_distances)), list(min_distances.values()), align='center')
    plt.xticks(range(len(min_distances)), list(min_distances.keys()), rotation=45)
    plt.title('各组合的平均最小距离对比')
    plt.ylabel('平均最小距离')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/distance_comparison.png', dpi=300)
    print(f"距离对比图已保存为 '{output_dir}/distance_comparison.png'")

if __name__ == "__main__":
    main()