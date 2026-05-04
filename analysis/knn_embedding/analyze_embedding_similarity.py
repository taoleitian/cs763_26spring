import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

def cosine_similarity(a, b):
    """计算两个向量的余弦相似度"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def analyze_similarity_trend(embedding_file):
    """分析embedding的余弦相似度趋势"""
    # 加载embedding数据
    print("加载embedding数据...")
    embeddings = np.load(embedding_file)  # shape: (样本数, 正/负例, 20, 特征维度)
    
    # 初始化结果存储
    n_samples = embeddings.shape[0]
    n_pairs = embeddings.shape[1]  # 应该是2（正例和负例）
    n_tokens = embeddings.shape[2]  # 应该是20
    
    # 存储每个位置的相似度
    similarities = {
        'chosen': {
            'with_neg20': np.zeros((n_samples, n_tokens)),  # 与-20的相似度
            'with_neg1': np.zeros((n_samples, n_tokens))    # 与-1的相似度
        },
        'rejected': {
            'with_neg20': np.zeros((n_samples, n_tokens)),  # 与-20的相似度
            'with_neg1': np.zeros((n_samples, n_tokens))    # 与-1的相似度
        }
    }
    
    # 计算每个样本的相似度
    print("计算相似度...")
    for i in tqdm(range(n_samples)):
        # 处理正例
        for j in range(n_tokens):
            # 与-20的相似度
            similarities['chosen']['with_neg20'][i, j] = cosine_similarity(
                embeddings[i, 0, 0],  # 第-20个token
                embeddings[i, 0, j]  # 从-20到-1的所有token
            )
            # 与-1的相似度
            similarities['chosen']['with_neg1'][i, j] = cosine_similarity(
                embeddings[i, 0, -1],  # 第-1个token
                embeddings[i, 0, j]  # 从-20到-1的所有token
            )
        
        # 处理负例
        for j in range(n_tokens):
            # 与-20的相似度
            similarities['rejected']['with_neg20'][i, j] = cosine_similarity(
                embeddings[i, 1, 0],  # 第-20个token
                embeddings[i, 1, j]  # 从-20到-1的所有token
            )
            # 与-1的相似度
            similarities['rejected']['with_neg1'][i, j] = cosine_similarity(
                embeddings[i, 1, -1],  # 第-1个token
                embeddings[i, 1, j]  # 从-20到-1的所有token
            )
    
    # 计算平均值和标准差
    mean_similarities = {
        'chosen': {
            'with_neg20': np.mean(similarities['chosen']['with_neg20'], axis=0),
            'with_neg1': np.mean(similarities['chosen']['with_neg1'], axis=0)
        },
        'rejected': {
            'with_neg20': np.mean(similarities['rejected']['with_neg20'], axis=0),
            'with_neg1': np.mean(similarities['rejected']['with_neg1'], axis=0)
        }
    }
    
    # 绘制趋势图
    plt.figure(figsize=(12, 8))
    x = range(1, n_tokens + 1)  # 从1到20
    plt.plot(x, mean_similarities['chosen']['with_neg20'], label='Chosen with -20', color='blue', linestyle='-')
    plt.plot(x, mean_similarities['rejected']['with_neg20'], label='Rejected with -20', color='red', linestyle='-')
    plt.plot(x, mean_similarities['chosen']['with_neg1'], label='Chosen with -1', color='blue', linestyle='--')
    plt.plot(x, mean_similarities['rejected']['with_neg1'], label='Rejected with -1', color='red', linestyle='--')
    plt.xlabel('Token Position (from -20)')
    plt.ylabel('Cosine Similarity')
    plt.title('Embedding Similarity Trends')
    plt.legend()
    plt.grid(True)
    
    # 保存图片
    output_dir = os.path.dirname(embedding_file)
    plt.savefig(os.path.join(output_dir, 'similarity_trend.png'))
    plt.close()
    
    # 保存数值结果
    results = {
        'mean_similarities': mean_similarities
    }
    np.save(os.path.join(output_dir, 'similarity_results.npy'), results)
    
    print("分析完成！结果已保存。")
    print("\n余弦相似度范围：")
    print("与-20的相似度：")
    print(f"正例: {mean_similarities['chosen']['with_neg20'][0]:.4f} - {mean_similarities['chosen']['with_neg20'][-1]:.4f}")
    print(f"负例: {mean_similarities['rejected']['with_neg20'][0]:.4f} - {mean_similarities['rejected']['with_neg20'][-1]:.4f}")
    print("\n与-1的相似度：")
    print(f"正例: {mean_similarities['chosen']['with_neg1'][0]:.4f} - {mean_similarities['chosen']['with_neg1'][-1]:.4f}")
    print(f"负例: {mean_similarities['rejected']['with_neg1'][0]:.4f} - {mean_similarities['rejected']['with_neg1'][-1]:.4f}")

if __name__ == "__main__":
    # 设置embedding文件路径
    embedding_file = "/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/last20_token/train.npy"
    analyze_similarity_trend(embedding_file) 