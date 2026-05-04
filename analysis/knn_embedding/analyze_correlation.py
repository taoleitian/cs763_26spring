import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics.pairwise import cosine_similarity

def load_data(embedding_file, reward_file):
    """加载embedding和reward数据"""
    embeddings = np.load(embedding_file, allow_pickle=True)
    rewards = np.load(reward_file, allow_pickle=True)
    return embeddings, rewards

def calculate_cosine_similarities(embeddings):
    """计算每个样本内部responses之间的余弦相似度"""
    all_similarities = []
    
    for sample_embeddings in embeddings:
        # 将形状从(n_responses, 1, dim)转换为(n_responses, dim)
        sample_embeddings = sample_embeddings.squeeze(1)
        
        # 计算该样本内所有responses之间的余弦相似度
        similarities = cosine_similarity(sample_embeddings)
        
        # 获取上三角矩阵的值（不包括对角线）
        upper_tri = similarities[np.triu_indices(similarities.shape[0], k=1)]
        all_similarities.append(upper_tri)
    
    return all_similarities

def calculate_reward_differences(rewards):
    """计算每个样本内部responses之间的reward差异"""
    all_reward_diffs = []
    
    for sample_rewards in rewards:
        n = len(sample_rewards)
        reward_diffs = []
        for i in range(n):
            for j in range(i+1, n):
                reward_diffs.append(abs(sample_rewards[i] - sample_rewards[j]))
        all_reward_diffs.append(np.array(reward_diffs))
    
    return all_reward_diffs

def analyze_correlation(similarities, reward_diffs):
    """分析余弦相似度和reward差异之间的相关性"""
    # 将所有样本的数据展平
    flat_similarities = np.concatenate(similarities)
    flat_reward_diffs = np.concatenate(reward_diffs)
    
    # 计算Pearson相关系数
    pearson_corr, pearson_p = stats.pearsonr(flat_similarities, flat_reward_diffs)
    
    # 计算Spearman相关系数
    spearman_corr, spearman_p = stats.spearmanr(flat_similarities, flat_reward_diffs)
    
    return {
        'pearson': (pearson_corr, pearson_p),
        'spearman': (spearman_corr, spearman_p)
    }

def plot_correlation(similarities, reward_diffs, output_dir):
    """绘制相关性散点图"""
    flat_similarities = np.concatenate(similarities)
    flat_reward_diffs = np.concatenate(reward_diffs)
    
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=flat_similarities, y=flat_reward_diffs, alpha=0.5)
    plt.xlabel('Cosine Similarity')
    plt.ylabel('Reward Difference')
    plt.title('Correlation between Cosine Similarity and Reward Difference')
    
    # 添加趋势线
    z = np.polyfit(flat_similarities, flat_reward_diffs, 1)
    p = np.poly1d(z)
    plt.plot(flat_similarities, p(flat_similarities), "r--", alpha=0.8)
    
    plt.savefig(os.path.join(output_dir, 'correlation_plot.png'))
    plt.close()

def main():
    # 设置输入输出路径
    base_dir = "/nobackup2/taoleitian/rm/embeddings/base/qwen_sft_rm/multi_response/"
    embedding_file = os.path.join(base_dir, "multi_response_embeddings.npy")
    reward_file = os.path.join(base_dir, "multi_response_rewards.npy")
    
    # 加载数据
    print("正在加载数据...")
    embeddings, rewards = load_data(embedding_file, reward_file)
    print(f"数据加载完成。样本数量: {len(embeddings)}")
    
    # 计算相似度和reward差异
    print("计算余弦相似度...")
    similarities = calculate_cosine_similarities(embeddings)
    print("计算reward差异...")
    reward_diffs = calculate_reward_differences(rewards)
    
    # 分析相关性
    print("分析相关性...")
    correlations = analyze_correlation(similarities, reward_diffs)
    
    # 打印结果
    print("\n=== 相关性分析结果 ===")
    print(f"Pearson相关系数: {correlations['pearson'][0]:.4f} (p-value: {correlations['pearson'][1]:.4e})")
    print(f"Spearman相关系数: {correlations['spearman'][0]:.4f} (p-value: {correlations['spearman'][1]:.4e})")
    
    # 绘制相关性图
    print("\n生成相关性可视化...")
    plot_correlation(similarities, reward_diffs, base_dir)
    print(f"可视化结果已保存到: {base_dir}/correlation_plot.png")

if __name__ == "__main__":
    main() 