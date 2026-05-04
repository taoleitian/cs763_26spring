import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

def cosine_similarity(a, b):
    """计算两个向量的余弦相似度"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def euclidean_distance(a, b):
    """计算两个向量的欧式距离"""
    return np.linalg.norm(a - b)

def analyze_adjacent_similarity(embedding_file):
    """分析相邻token之间的余弦相似度和欧式距离"""
    # 加载embedding数据
    print("加载embedding数据...")
    embeddings = np.load(embedding_file)  # shape: (样本数, 正/负例, 20, 特征维度)
    
    # 初始化结果存储
    n_samples = embeddings.shape[0]
    n_pairs = embeddings.shape[1]  # 应该是2（正例和负例）
    n_tokens = embeddings.shape[2]  # 应该是20
    
    # 存储相邻token之间的相似度和距离
    similarities = {
        'chosen': np.zeros((n_samples, n_tokens-1)),  # 相邻token之间的相似度
        'rejected': np.zeros((n_samples, n_tokens-1))  # 相邻token之间的相似度
    }
    distances = {
        'chosen': np.zeros((n_samples, n_tokens-1)),  # 相邻token之间的欧式距离
        'rejected': np.zeros((n_samples, n_tokens-1))  # 相邻token之间的欧式距离
    }
    
    # 计算每个样本的相似度和距离
    print("计算相邻token之间的相似度和距离...")
    for i in tqdm(range(n_samples)):
        # 处理正例
        for j in range(n_tokens-1):
            similarities['chosen'][i, j] = cosine_similarity(
                embeddings[i, 0, j],    # 当前token
                embeddings[i, 0, j+1]    # 下一个token
            )
            distances['chosen'][i, j] = euclidean_distance(
                embeddings[i, 0, j],    # 当前token
                embeddings[i, 0, j+1]    # 下一个token
            )
        
        # 处理负例
        for j in range(n_tokens-1):
            similarities['rejected'][i, j] = cosine_similarity(
                embeddings[i, 1, j],    # 当前token
                embeddings[i, 1, j+1]    # 下一个token
            )
            distances['rejected'][i, j] = euclidean_distance(
                embeddings[i, 1, j],    # 当前token
                embeddings[i, 1, j+1]    # 下一个token
            )
    
    # 计算平均值和标准差
    mean_similarities = {
        'chosen': np.mean(similarities['chosen'], axis=0),
        'rejected': np.mean(similarities['rejected'], axis=0)
    }
    mean_distances = {
        'chosen': np.mean(distances['chosen'], axis=0),
        'rejected': np.mean(distances['rejected'], axis=0)
    }
    
    std_similarities = {
        'chosen': np.std(similarities['chosen'], axis=0),
        'rejected': np.std(similarities['rejected'], axis=0)
    }
    std_distances = {
        'chosen': np.std(distances['chosen'], axis=0),
        'rejected': np.std(distances['rejected'], axis=0)
    }
    
    # 创建两个子图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12))
    x = range(-20, -1)  # 从-20到-2，因为最后一个位置没有下一个token
    
    # 绘制余弦相似度图
    ax1.plot(x, mean_similarities['chosen'], label='Chosen', color='blue')
    ax1.plot(x, mean_similarities['rejected'], label='Rejected', color='red')
    ax1.set_xlabel('Token Position')
    ax1.set_ylabel('Cosine Similarity with Next Token')
    ax1.set_title('Adjacent Token Cosine Similarity Trends')
    ax1.legend()
    ax1.grid(True)
    
    # 绘制欧式距离图
    ax2.plot(x, mean_distances['chosen'], label='Chosen', color='blue')
    ax2.plot(x, mean_distances['rejected'], label='Rejected', color='red')
    ax2.set_xlabel('Token Position')
    ax2.set_ylabel('Euclidean Distance with Next Token')
    ax2.set_title('Adjacent Token Euclidean Distance Trends')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    
    # 保存图片
    output_dir = os.path.dirname(embedding_file)
    plt.savefig(os.path.join(output_dir, 'adjacent_similarity_and_distance_trend.png'))
    plt.close()
    
    # 保存数值结果
    results = {
        'mean_similarities': mean_similarities,
        'std_similarities': std_similarities,
        'mean_distances': mean_distances,
        'std_distances': std_distances
    }
    np.save(os.path.join(output_dir, 'adjacent_similarity_and_distance_results.npy'), results)
    
    print("分析完成！结果已保存。")
    print("相邻token余弦相似度范围：")
    print(f"正例: {mean_similarities['chosen'][0]:.4f} - {mean_similarities['chosen'][-1]:.4f}")
    print(f"负例: {mean_similarities['rejected'][0]:.4f} - {mean_similarities['rejected'][-1]:.4f}")
    print("\n相邻token欧式距离范围：")
    print(f"正例: {mean_distances['chosen'][0]:.4f} - {mean_distances['chosen'][-1]:.4f}")
    print(f"负例: {mean_distances['rejected'][0]:.4f} - {mean_distances['rejected'][-1]:.4f}")

if __name__ == "__main__":
    # 设置embedding文件路径
    embedding_file = "/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/last20_token/train.npy"
    analyze_adjacent_similarity(embedding_file) 