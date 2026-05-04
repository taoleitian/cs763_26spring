import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse

def calculate_dot_product(vec1, vec2):
    """计算两个向量的点积"""
    return np.dot(vec1, vec2)

def main():
    parser = argparse.ArgumentParser(description='使用向量点积分析prompt embedding的位置关系')
    parser.add_argument('--prompt_embedding_path', type=str, 
                        default='/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train_prompt.npy',
                        help='提示词嵌入文件路径')
    parser.add_argument('--pn_embedding_path', type=str, 
                        default='/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train.npy',
                        help='正例-负例嵌入文件路径')
    parser.add_argument('--output_dir', type=str, 
                        default='/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/dot_product_analysis',
                        help='输出结果的目录')
    parser.add_argument('--sample_size', type=int, default=None, 
                        help='分析的样本数量，默认为全部')
    parser.add_argument('--tsne_samples', type=int, default=1000,
                        help='用于t-SNE可视化的样本数量')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载嵌入向量
    print("加载嵌入向量...")
    prompt_embs = np.load(args.prompt_embedding_path)
    pn_embs = np.load(args.pn_embedding_path)
    
    # 确保维度正确
    print(f"提示词嵌入形状: {prompt_embs.shape}")
    print(f"正例-负例嵌入形状: {pn_embs.shape}")
    
    # 如果指定了样本大小，则只取部分样本
    if args.sample_size is not None and args.sample_size < prompt_embs.shape[0]:
        prompt_embs = prompt_embs[:args.sample_size]
        pn_embs = pn_embs[:args.sample_size]
        print(f"使用 {args.sample_size} 个样本进行分析")
    else:
        print(f"使用全部 {prompt_embs.shape[0]} 个样本进行分析")
    
    # 分析向量点积
    print("分析向量点积...")
    
    # 存储点积结果
    dot_products = []  # 点积值
    cosine_similarities = []  # 余弦相似度
    
    for i in tqdm(range(len(prompt_embs))):
        prompt_vec = prompt_embs[i, 0]  # 取第一层的特征
        pos_vec = pn_embs[i, 0, 0]      # 取正例第一层的特征
        neg_vec = pn_embs[i, 1, 0]      # 取负例第一层的特征
        
        # 计算从正例到提示词和从正例到负例的向量
        vec_to_prompt = prompt_vec - pos_vec
        vec_to_neg = neg_vec - pos_vec
        
        # 计算点积
        dot_product = calculate_dot_product(vec_to_prompt, vec_to_neg)
        dot_products.append(dot_product)
        
        # 计算余弦相似度
        norm_vec_to_prompt = np.linalg.norm(vec_to_prompt)
        norm_vec_to_neg = np.linalg.norm(vec_to_neg)
        if norm_vec_to_prompt > 0 and norm_vec_to_neg > 0:
            cosine_sim = dot_product / (norm_vec_to_prompt * norm_vec_to_neg)
            cosine_similarities.append(cosine_sim)
        else:
            cosine_similarities.append(0)
    
    dot_products = np.array(dot_products)
    cosine_similarities = np.array(cosine_similarities)
    
    # 统计分析
    print("\n点积分析结果:")
    print(f"点积平均值: {np.mean(dot_products):.4f}")
    print(f"点积标准差: {np.std(dot_products):.4f}")
    print(f"点积中位数: {np.median(dot_products):.4f}")
    
    # 计算正负点积的样本数量
    num_positive_dot = np.sum(dot_products > 0)
    num_negative_dot = np.sum(dot_products < 0)
    num_zero_dot = np.sum(dot_products == 0)
    
    print(f"正点积样本数: {num_positive_dot} ({num_positive_dot/len(prompt_embs)*100:.2f}%)")
    print(f"负点积样本数: {num_negative_dot} ({num_negative_dot/len(prompt_embs)*100:.2f}%)")
    print(f"零点积样本数: {num_zero_dot} ({num_zero_dot/len(prompt_embs)*100:.2f}%)")
    
    # 保存结果到文本文件
    with open(os.path.join(args.output_dir, 'dot_product_stats.txt'), 'w') as f:
        f.write("点积分析结果:\n")
        f.write(f"点积平均值: {np.mean(dot_products):.4f}\n")
        f.write(f"点积标准差: {np.std(dot_products):.4f}\n")
        f.write(f"点积中位数: {np.median(dot_products):.4f}\n\n")
        
        f.write(f"正点积样本数: {num_positive_dot} ({num_positive_dot/len(prompt_embs)*100:.2f}%)\n")
        f.write(f"负点积样本数: {num_negative_dot} ({num_negative_dot/len(prompt_embs)*100:.2f}%)\n")
        f.write(f"零点积样本数: {num_zero_dot} ({num_zero_dot/len(prompt_embs)*100:.2f}%)\n")
    
    # 绘制点积分布直方图
    plt.figure(figsize=(12, 8))
    plt.hist(dot_products, bins=100, alpha=0.7)
    plt.axvline(x=0, color='r', linestyle='--', label='零点积')
    plt.xlabel('点积值')
    plt.ylabel('频数')
    plt.title('提示词-正例向量与正例-负例向量的点积分布')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(args.output_dir, 'dot_product_distribution.png'), dpi=300)
    
    # 绘制余弦相似度分布直方图
    plt.figure(figsize=(12, 8))
    plt.hist(cosine_similarities, bins=100, alpha=0.7)
    plt.axvline(x=0, color='r', linestyle='--', label='零相似度')
    plt.xlabel('余弦相似度')
    plt.ylabel('频数')
    plt.title('提示词-正例向量与正例-负例向量的余弦相似度分布')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(args.output_dir, 'cosine_similarity_distribution.png'), dpi=300)
    
    # 绘制饼图展示点积分布
    plt.figure(figsize=(10, 8))
    plt.pie(
        [num_positive_dot, num_negative_dot, num_zero_dot],
        labels=['正点积', '负点积', '零点积'],
        autopct='%1.1f%%',
        shadow=True,
        startangle=140
    )
    plt.axis('equal')
    plt.title('点积分布')
    plt.savefig(os.path.join(args.output_dir, 'dot_product_distribution_pie.png'), dpi=300)
    
    # 尝试使用t-SNE可视化一部分样本
    if args.tsne_samples > 0 and args.tsne_samples <= len(prompt_embs):
        try:
            from sklearn.manifold import TSNE
            print(f"\n使用t-SNE可视化前 {args.tsne_samples} 个样本...")
            
            sample_indices = np.random.choice(len(prompt_embs), args.tsne_samples, replace=False)
            
            # 提取样本
            sample_prompts = prompt_embs[sample_indices, 0]
            sample_positives = pn_embs[sample_indices, 0, 0]
            sample_negatives = pn_embs[sample_indices, 1, 0]
            
            # 将所有向量合并为一个数组
            combined_vecs = np.vstack([sample_prompts, sample_positives, sample_negatives])
            
            # 应用t-SNE降维
            tsne = TSNE(n_components=2, random_state=42, perplexity=30)
            embedded_vecs = tsne.fit_transform(combined_vecs)
            
            # 分离结果
            embedded_prompts = embedded_vecs[:args.tsne_samples]
            embedded_positives = embedded_vecs[args.tsne_samples:2*args.tsne_samples]
            embedded_negatives = embedded_vecs[2*args.tsne_samples:]
            
            # 绘制t-SNE可视化
            plt.figure(figsize=(10, 8))
            plt.scatter(embedded_prompts[:, 0], embedded_prompts[:, 1], alpha=0.7, label='提示词', color='green')
            plt.scatter(embedded_positives[:, 0], embedded_positives[:, 1], alpha=0.7, label='正例', color='blue')
            plt.scatter(embedded_negatives[:, 0], embedded_negatives[:, 1], alpha=0.7, label='负例', color='red')
            
            # 连接三点形成三角形
            for i in range(args.tsne_samples):
                plt.plot([embedded_prompts[i, 0], embedded_positives[i, 0]], 
                         [embedded_prompts[i, 1], embedded_positives[i, 1]], 
                         'b-', alpha=0.1)
                plt.plot([embedded_prompts[i, 0], embedded_negatives[i, 0]], 
                         [embedded_prompts[i, 1], embedded_negatives[i, 1]], 
                         'r-', alpha=0.1)
                plt.plot([embedded_positives[i, 0], embedded_negatives[i, 0]], 
                         [embedded_positives[i, 1], embedded_negatives[i, 1]], 
                         'k-', alpha=0.1)
            
            plt.title('t-SNE可视化：提示词, 正例和负例的关系')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.3)
            plt.savefig(os.path.join(args.output_dir, 'tsne_visualization.png'), dpi=300)
            
        except Exception as e:
            print(f"t-SNE可视化出错: {e}")
    
    print(f"\n分析结果已保存到 {args.output_dir} 目录")

if __name__ == "__main__":
    main() 