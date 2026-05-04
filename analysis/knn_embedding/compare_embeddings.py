import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import argparse

def cosine_sim(a, b):
    """计算两个向量之间的余弦相似度"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def main():
    parser = argparse.ArgumentParser(description='比较prompt embedding与positive/negative embeddings的位置关系')
    parser.add_argument('--prompt_embedding_path', type=str, 
                        default='/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train_prompt.npy',
                        help='prompt embedding文件路径')
    parser.add_argument('--pn_embedding_path', type=str, 
                        default='/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train.npy',
                        help='positive-negative embedding文件路径')
    parser.add_argument('--output_dir', type=str, 
                        default='/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/analysis',
                        help='输出结果的目录')
    parser.add_argument('--sample_size', type=int, default=None, 
                        help='分析的样本数量，默认为全部')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载embeddings
    print("加载embeddings...")
    prompt_embs = np.load(args.prompt_embedding_path)
    pn_embs = np.load(args.pn_embedding_path)
    
    # 确保维度正确
    # prompt形状应为: (样本数, 层数, 特征维度)
    # pn形状应为: (样本数, 正/负例, 层数, 特征维度)
    print(f"Prompt embeddings形状: {prompt_embs.shape}")
    print(f"Positive-Negative embeddings形状: {pn_embs.shape}")
    
    # 如果指定了样本大小，则只取部分样本
    if args.sample_size is not None and args.sample_size < prompt_embs.shape[0]:
        prompt_embs = prompt_embs[:args.sample_size]
        pn_embs = pn_embs[:args.sample_size]
        print(f"使用 {args.sample_size} 个样本进行分析")
    else:
        print(f"使用全部 {prompt_embs.shape[0]} 个样本进行分析")
    
    # 初始化数据结构来保存结果
    cos_sim_prompt_pos = []  # prompt与positive的余弦相似度
    cos_sim_prompt_neg = []  # prompt与negative的余弦相似度
    cos_sim_pos_neg = []     # positive与negative的余弦相似度
    
    # 对每个样本计算相似度
    print("计算余弦相似度...")
    for i in tqdm(range(len(prompt_embs))):
        prompt_vec = prompt_embs[i, 0]  # 取第一层的特征
        pos_vec = pn_embs[i, 0, 0]      # 取正例第一层的特征
        neg_vec = pn_embs[i, 1, 0]      # 取负例第一层的特征
        
        # 计算余弦相似度
        sim_prompt_pos = cosine_sim(prompt_vec, pos_vec)
        sim_prompt_neg = cosine_sim(prompt_vec, neg_vec)
        sim_pos_neg = cosine_sim(pos_vec, neg_vec)
        
        cos_sim_prompt_pos.append(sim_prompt_pos)
        cos_sim_prompt_neg.append(sim_prompt_neg)
        cos_sim_pos_neg.append(sim_pos_neg)
    
    # 转换为numpy数组以便于统计分析
    cos_sim_prompt_pos = np.array(cos_sim_prompt_pos)
    cos_sim_prompt_neg = np.array(cos_sim_prompt_neg)
    cos_sim_pos_neg = np.array(cos_sim_pos_neg)
    
    # 统计分析
    print("\n统计分析:")
    print(f"Prompt-Positive 余弦相似度: 平均值 = {np.mean(cos_sim_prompt_pos):.4f}, 标准差 = {np.std(cos_sim_prompt_pos):.4f}")
    print(f"Prompt-Negative 余弦相似度: 平均值 = {np.mean(cos_sim_prompt_neg):.4f}, 标准差 = {np.std(cos_sim_prompt_neg):.4f}")
    print(f"Positive-Negative 余弦相似度: 平均值 = {np.mean(cos_sim_pos_neg):.4f}, 标准差 = {np.std(cos_sim_pos_neg):.4f}")
    
    # 计算prompt与positive/negative的相似度差异
    similarity_diff = cos_sim_prompt_pos - cos_sim_prompt_neg
    print(f"Prompt与Positive的相似度比与Negative高的样本比例: {np.mean(similarity_diff > 0):.4f}")
    
    # 保存结果到文本文件
    with open(os.path.join(args.output_dir, 'similarity_stats.txt'), 'w') as f:
        f.write("统计分析:\n")
        f.write(f"Prompt-Positive 余弦相似度: 平均值 = {np.mean(cos_sim_prompt_pos):.4f}, 标准差 = {np.std(cos_sim_prompt_pos):.4f}\n")
        f.write(f"Prompt-Negative 余弦相似度: 平均值 = {np.mean(cos_sim_prompt_neg):.4f}, 标准差 = {np.std(cos_sim_prompt_neg):.4f}\n")
        f.write(f"Positive-Negative 余弦相似度: 平均值 = {np.mean(cos_sim_pos_neg):.4f}, 标准差 = {np.std(cos_sim_pos_neg):.4f}\n")
        f.write(f"Prompt与Positive的相似度比与Negative高的样本比例: {np.mean(similarity_diff > 0):.4f}\n")
    
    # 绘制直方图比较
    plt.figure(figsize=(15, 10))
    
    # 绘制prompt与positive/negative的相似度分布
    plt.subplot(2, 2, 1)
    plt.hist(cos_sim_prompt_pos, bins=50, alpha=0.7, label='Prompt-Positive')
    plt.hist(cos_sim_prompt_neg, bins=50, alpha=0.7, label='Prompt-Negative')
    plt.xlabel('余弦相似度')
    plt.ylabel('频数')
    plt.title('Prompt与Positive/Negative的余弦相似度分布')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 绘制positive与negative的相似度分布
    plt.subplot(2, 2, 2)
    plt.hist(cos_sim_pos_neg, bins=50, alpha=0.7, label='Positive-Negative')
    plt.xlabel('余弦相似度')
    plt.ylabel('频数')
    plt.title('Positive与Negative的余弦相似度分布')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 绘制相似度差异分布
    plt.subplot(2, 2, 3)
    plt.hist(similarity_diff, bins=50, alpha=0.7)
    plt.axvline(x=0, color='r', linestyle='--')
    plt.xlabel('相似度差异 (Prompt-Positive - Prompt-Negative)')
    plt.ylabel('频数')
    plt.title('Prompt与Positive/Negative的相似度差异分布')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 绘制散点图：prompt-positive vs prompt-negative
    plt.subplot(2, 2, 4)
    plt.scatter(cos_sim_prompt_pos, cos_sim_prompt_neg, alpha=0.5)
    plt.plot([0, 1], [0, 1], 'r--')  # 对角线
    plt.xlabel('Prompt-Positive 余弦相似度')
    plt.ylabel('Prompt-Negative 余弦相似度')
    plt.title('Prompt与Positive/Negative的相似度对比')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'similarity_distribution.png'), dpi=300)
    
    # 如果样本中prompt与positive的相似度大于与negative的相似度，则该样本为"同侧"
    num_same_side = np.sum(cos_sim_prompt_pos > cos_sim_prompt_neg)
    num_opposite_side = np.sum(cos_sim_prompt_pos < cos_sim_prompt_neg)
    num_equal = np.sum(cos_sim_prompt_pos == cos_sim_prompt_neg)
    
    print("\n位置关系分析:")
    print(f"Prompt与Positive同侧的样本数: {num_same_side} ({num_same_side/len(prompt_embs)*100:.2f}%)")
    print(f"Prompt与Negative同侧的样本数: {num_opposite_side} ({num_opposite_side/len(prompt_embs)*100:.2f}%)")
    print(f"Prompt与Positive/Negative等距的样本数: {num_equal} ({num_equal/len(prompt_embs)*100:.2f}%)")
    
    # 绘制饼图展示比例
    plt.figure(figsize=(10, 8))
    plt.pie(
        [num_same_side, num_opposite_side, num_equal],
        labels=['Prompt与Positive同侧', 'Prompt与Negative同侧', 'Prompt与二者等距'],
        autopct='%1.1f%%',
        shadow=True,
        startangle=140
    )
    plt.axis('equal')
    plt.title('Prompt与Positive/Negative的位置关系分布')
    plt.savefig(os.path.join(args.output_dir, 'position_distribution.png'), dpi=300)
    
    print(f"\n分析结果已保存到 {args.output_dir} 目录")

if __name__ == "__main__":
    main() 