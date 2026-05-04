import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse
from sklearn.decomposition import PCA

def calculate_fitting_error(target, vec1, vec2, alpha):
    """计算给定alpha下的拟合误差"""
    fitted = alpha * vec1 + (1 - alpha) * vec2
    error = np.linalg.norm(target - fitted)
    return error

def find_optimal_alpha(target, vec1, vec2):
    """找到最优的alpha值使得拟合误差最小"""
    # 计算两个基向量的差异
    diff = vec2 - vec1
    diff_norm = np.dot(diff, diff)
    
    # 检查是否接近零
    if diff_norm < 1e-10:
        # 如果基向量几乎相同，返回0.5
        return 0.5
    
    # 计算最优alpha
    alpha = np.dot(target - vec2, diff) / diff_norm
    
    # 限制alpha在[0,1]范围内
    alpha = np.clip(alpha, 0, 1)
    
    return alpha

def main():
    parser = argparse.ArgumentParser(description='分析使用positive和prompt作为基底拟合negative的效果')
    parser.add_argument('--prompt_embedding_path', type=str, 
                        default='/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train_prompt.npy',
                        help='prompt embedding文件路径')
    parser.add_argument('--pn_embedding_path', type=str, 
                        default='/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train.npy',
                        help='正负样本embedding文件路径')
    parser.add_argument('--output_dir', type=str, 
                        default='/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/basis_fitting_analysis',
                        help='输出结果保存目录')
    parser.add_argument('--n_samples', type=int, default=10000, 
                        help='分析的样本数量，默认为全部样本')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='随机采样时的随机种子')
    parser.add_argument('--n_components', type=int, default=4,
                        help='PCA降维后的维度')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载embeddings
    print("加载embeddings...")
    prompt_embs = np.load(args.prompt_embedding_path)
    pn_embs = np.load(args.pn_embedding_path)
    
    # 验证维度
    print(f"Prompt embedding shape: {prompt_embs.shape}")
    print(f"Positive-negative embedding shape: {pn_embs.shape}")
    
    # 设置随机种子
    np.random.seed(args.random_seed)
    
    # 如果指定了样本数量，进行采样
    if args.n_samples is not None:
        total_samples = prompt_embs.shape[0]
        if args.n_samples > total_samples:
            print(f"警告：请求的样本数量({args.n_samples})大于总样本数量({total_samples})，将使用全部样本")
            args.n_samples = total_samples
        
        # 随机选择样本
        indices = np.random.choice(total_samples, args.n_samples, replace=False)
        prompt_embs = prompt_embs[indices]
        pn_embs = pn_embs[indices]
        print(f"随机选择了 {args.n_samples} 个样本进行分析")
    else:
        print(f"使用全部 {prompt_embs.shape[0]} 个样本进行分析")
    
    # 准备PCA数据
    print("准备PCA数据...")
    # 将所有样本展平并合并
    n_samples = len(prompt_embs)
    prompt_vecs = prompt_embs[:, 0]  # 使用第一层特征
    pos_vecs = pn_embs[:, 0, 0]      # 正样本第一层特征
    neg_vecs = pn_embs[:, 1, 0]      # 负样本第一层特征
    
    # 合并所有向量用于PCA
    all_vecs = np.vstack([prompt_vecs, pos_vecs, neg_vecs])
    
    # 进行PCA降维
    print(f"进行PCA降维到{args.n_components}维...")
    pca = PCA(n_components=args.n_components)
    all_vecs_pca = pca.fit_transform(all_vecs)
    
    # 分离降维后的向量
    prompt_vecs_pca = all_vecs_pca[:n_samples]
    pos_vecs_pca = all_vecs_pca[n_samples:2*n_samples]
    neg_vecs_pca = all_vecs_pca[2*n_samples:]
    
    # 输出PCA解释的方差比例
    print("\nPCA解释的方差比例:")
    for i, ratio in enumerate(pca.explained_variance_ratio_):
        print(f"第{i+1}个主成分: {ratio:.4f}")
    print(f"累计解释方差比例: {np.sum(pca.explained_variance_ratio_):.4f}")
    
    # 分析拟合效果
    print("\n分析拟合效果...")
    
    # 存储结果
    optimal_alphas = []  # 最优alpha值
    fitting_errors = []  # 拟合误差
    relative_errors = []  # 相对误差
    
    for i in tqdm(range(n_samples)):
        prompt_vec = prompt_vecs_pca[i]
        pos_vec = pos_vecs_pca[i]
        neg_vec = neg_vecs_pca[i]
        
        # 计算最优alpha（用positive和prompt拟合negative）
        alpha = find_optimal_alpha(neg_vec, pos_vec, prompt_vec)
        optimal_alphas.append(alpha)
        
        # 计算拟合误差
        error = calculate_fitting_error(neg_vec, pos_vec, prompt_vec, alpha)
        fitting_errors.append(error)
        
        # 计算相对误差
        neg_norm = np.linalg.norm(neg_vec)
        relative_error = error / neg_norm if neg_norm > 0 else 0
        relative_errors.append(relative_error)
    
    optimal_alphas = np.array(optimal_alphas)
    fitting_errors = np.array(fitting_errors)
    relative_errors = np.array(relative_errors)
    
    # 统计分析
    print("\n拟合分析结果:")
    print(f"平均拟合误差: {np.mean(fitting_errors):.4f}")
    print(f"拟合误差标准差: {np.std(fitting_errors):.4f}")
    print(f"平均相对误差: {np.mean(relative_errors):.4f}")
    print(f"相对误差标准差: {np.std(relative_errors):.4f}")
    print(f"最优alpha平均值: {np.mean(optimal_alphas):.4f}")
    print(f"最优alpha标准差: {np.std(optimal_alphas):.4f}")
    
    # 计算alpha分布统计
    print(f"\nAlpha分布统计:")
    print(f"Alpha < 0.5的样本比例: {np.mean(optimal_alphas < 0.5):.4f}")
    print(f"Alpha > 0.5的样本比例: {np.mean(optimal_alphas > 0.5):.4f}")
    print(f"Alpha = 0.5的样本比例: {np.mean(optimal_alphas == 0.5):.4f}")
    
    # 保存结果到文本文件
    with open(os.path.join(args.output_dir, 'fitting_stats.txt'), 'w') as f:
        f.write("PCA分析结果:\n")
        for i, ratio in enumerate(pca.explained_variance_ratio_):
            f.write(f"第{i+1}个主成分: {ratio:.4f}\n")
        f.write(f"累计解释方差比例: {np.sum(pca.explained_variance_ratio_):.4f}\n\n")
        
        f.write("拟合分析结果:\n")
        f.write(f"平均拟合误差: {np.mean(fitting_errors):.4f}\n")
        f.write(f"拟合误差标准差: {np.std(fitting_errors):.4f}\n")
        f.write(f"平均相对误差: {np.mean(relative_errors):.4f}\n")
        f.write(f"相对误差标准差: {np.std(relative_errors):.4f}\n")
        f.write(f"最优alpha平均值: {np.mean(optimal_alphas):.4f}\n")
        f.write(f"最优alpha标准差: {np.std(optimal_alphas):.4f}\n\n")
        
        f.write("Alpha分布统计:\n")
        f.write(f"Alpha < 0.5的样本比例: {np.mean(optimal_alphas < 0.5):.4f}\n")
        f.write(f"Alpha > 0.5的样本比例: {np.mean(optimal_alphas > 0.5):.4f}\n")
        f.write(f"Alpha = 0.5的样本比例: {np.mean(optimal_alphas == 0.5):.4f}\n")
    
    # 绘制拟合误差分布直方图
    plt.figure(figsize=(12, 8))
    plt.hist(fitting_errors, bins=100, alpha=0.7)
    plt.xlabel('Fitting Error')
    plt.ylabel('Frequency')
    plt.title('Distribution of Fitting Errors')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(args.output_dir, 'fitting_error_distribution.png'), dpi=300)
    
    # 绘制相对误差分布直方图
    plt.figure(figsize=(12, 8))
    plt.hist(relative_errors, bins=100, alpha=0.7)
    plt.xlabel('Relative Error')
    plt.ylabel('Frequency')
    plt.title('Distribution of Relative Errors')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(args.output_dir, 'relative_error_distribution.png'), dpi=300)
    
    # 绘制最优alpha分布直方图
    plt.figure(figsize=(12, 8))
    plt.hist(optimal_alphas, bins=100, alpha=0.7)
    plt.axvline(x=0, color='g', linestyle='--', label='Positive')
    plt.axvline(x=0.5, color='r', linestyle='--', label='Midpoint')
    plt.axvline(x=1, color='b', linestyle='--', label='Prompt')
    plt.xlabel('Optimal Alpha')
    plt.ylabel('Frequency')
    plt.title('Distribution of Optimal Alpha Values')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(args.output_dir, 'optimal_alpha_distribution.png'), dpi=300)
    
    # 绘制拟合误差vs最优alpha的散点图
    plt.figure(figsize=(12, 8))
    plt.scatter(optimal_alphas, fitting_errors, alpha=0.5)
    plt.xlabel('Optimal Alpha')
    plt.ylabel('Fitting Error')
    plt.title('Fitting Error vs Optimal Alpha')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(args.output_dir, 'error_vs_alpha.png'), dpi=300)
    
    print(f"\n分析结果已保存到 {args.output_dir} 目录")

if __name__ == "__main__":
    main() 