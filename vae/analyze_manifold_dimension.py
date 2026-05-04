import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import argparse
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA
from tqdm import tqdm
import json
import seaborn as sns
from train_vae_dual import VAE, SharedVAE, DualVAE, EmbeddingDataset
from torch.utils.data import DataLoader

def set_seed(seed):
    """设置随机种子以确保结果可重复"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def collect_latent_statistics(model, data_loader, device, model_type='dual'):
    """
    收集VAE模型隐变量空间的统计信息
    
    参数:
        model: 训练好的VAE模型
        data_loader: 数据加载器
        device: 计算设备
        model_type: 模型类型，'dual'或'shared'
        
    返回:
        pos_mu_all: 所有正样本的隐变量均值
        pos_logvar_all: 所有正样本的隐变量对数方差
        neg_mu_all: 所有负样本的隐变量均值
        neg_logvar_all: 所有负样本的隐变量对数方差
    """
    model.eval()
    pos_mu_all = []
    pos_logvar_all = []
    neg_mu_all = []
    neg_logvar_all = []
    
    with torch.no_grad():
        for pos_batch, neg_batch in tqdm(data_loader, desc="收集隐变量统计信息"):
            pos_batch = pos_batch.to(device)
            neg_batch = neg_batch.to(device)
            
            if model_type == 'dual':
                # DualVAE 模型
                pos_mu, pos_logvar = model.positive_vae.encode(pos_batch)
                neg_mu, neg_logvar = model.negative_vae.encode(neg_batch)
            elif model_type == 'shared':
                # SharedVAE 模型
                pos_mu, pos_logvar = model.encode_pos(pos_batch)
                neg_mu, neg_logvar = model.encode_neg(neg_batch)
            else:
                raise ValueError(f"不支持的模型类型: {model_type}")
            
            pos_mu_all.append(pos_mu.cpu().numpy())
            pos_logvar_all.append(pos_logvar.cpu().numpy())
            neg_mu_all.append(neg_mu.cpu().numpy())
            neg_logvar_all.append(neg_logvar.cpu().numpy())
    
    pos_mu_all = np.concatenate(pos_mu_all, axis=0)
    pos_logvar_all = np.concatenate(pos_logvar_all, axis=0)
    neg_mu_all = np.concatenate(neg_mu_all, axis=0)
    neg_logvar_all = np.concatenate(neg_logvar_all, axis=0)
    
    return pos_mu_all, pos_logvar_all, neg_mu_all, neg_logvar_all

def calculate_variance_statistics(mu_all):
    """
    计算隐变量均值的方差统计信息
    
    参数:
        mu_all: 所有样本的隐变量均值 [n_samples, latent_dim]
        
    返回:
        var_per_dim: 每个维度的方差
        cov_matrix: 协方差矩阵
        eigenvalues: 协方差矩阵的特征值
    """
    # 计算每个维度的方差
    var_per_dim = np.var(mu_all, axis=0)
    
    # 计算协方差矩阵
    cov_matrix = np.cov(mu_all, rowvar=False)
    
    # 计算协方差矩阵的特征值和特征向量
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # 将特征值按从大到小排序
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    return var_per_dim, cov_matrix, eigenvalues, eigenvectors

def calculate_kl_divergence(mu, logvar):
    """
    计算每个维度的KL散度贡献
    
    参数:
        mu: 隐变量均值 [n_samples, latent_dim]
        logvar: 隐变量对数方差 [n_samples, latent_dim]
        
    返回:
        kl_per_dim: 每个维度的KL散度 [latent_dim]
    """
    # KL(N(mu, sigma^2) || N(0, 1)) = 0.5 * (mu^2 + sigma^2 - log(sigma^2) - 1)
    var = np.exp(logvar)
    kl_per_sample_dim = 0.5 * (mu**2 + var - logvar - 1)
    
    # 对所有样本求平均
    kl_per_dim = np.mean(kl_per_sample_dim, axis=0)
    
    return kl_per_dim

def estimate_intrinsic_dimension(eigenvalues, threshold_ratio=0.05, cumulative_threshold=0.95):
    """
    使用不同方法估计内在维数
    
    参数:
        eigenvalues: 协方差矩阵的特征值
        threshold_ratio: 用于截断的阈值比例
        cumulative_threshold: 累积方差解释比例的阈值
        
    返回:
        estimated_dims: 包含不同方法估计的内在维数的字典
    """
    # 归一化特征值
    normalized_eigenvalues = eigenvalues / np.sum(eigenvalues)
    
    # 方法1: 利用肘部法则 - 保留特征值大于最大特征值一定比例的维度
    threshold = eigenvalues[0] * threshold_ratio
    elbow_dim = np.sum(eigenvalues > threshold)
    
    # 方法2: 利用累积方差解释比例
    cumulative_variance = np.cumsum(normalized_eigenvalues)
    pca_dim = np.argmax(cumulative_variance >= cumulative_threshold) + 1
    
    # 方法3: 计算相邻特征值的比率，寻找突变点
    eigenvalue_ratios = eigenvalues[:-1] / np.maximum(eigenvalues[1:], 1e-10)
    ratio_dim = np.argmax(eigenvalue_ratios) + 1
    
    # 输出结果
    estimated_dims = {
        "elbow_method": int(elbow_dim),
        "cumulative_variance": int(pca_dim),
        "eigenvalue_ratio": int(ratio_dim)
    }
    
    return estimated_dims

def analyze_gap_between_distributions(pos_mu, neg_mu, pos_logvar, neg_logvar):
    """
    分析正负样本在隐变量空间分布的差异
    
    参数:
        pos_mu: 正样本隐变量均值
        neg_mu: 负样本隐变量均值
        pos_logvar: 正样本隐变量对数方差
        neg_logvar: 负样本隐变量对数方差
        
    返回:
        distribution_analysis: 分布差异的分析结果
    """
    # 计算每个维度的均值差异
    mean_difference = np.abs(np.mean(pos_mu, axis=0) - np.mean(neg_mu, axis=0))
    
    # 计算每个维度的Wasserstein距离
    w_distances = []
    for dim in range(pos_mu.shape[1]):
        w_dist = wasserstein_distance(pos_mu[:, dim], neg_mu[:, dim])
        w_distances.append(w_dist)
    
    w_distances = np.array(w_distances)
    
    # 计算KL散度的差异
    pos_kl = calculate_kl_divergence(pos_mu, pos_logvar)
    neg_kl = calculate_kl_divergence(neg_mu, neg_logvar)
    kl_difference = np.abs(pos_kl - neg_kl)
    
    # 对各种差异指标进行排序
    mean_diff_order = np.argsort(mean_difference)[::-1]
    w_dist_order = np.argsort(w_distances)[::-1]
    kl_diff_order = np.argsort(kl_difference)[::-1]
    
    distribution_analysis = {
        "mean_difference": mean_difference.tolist(),
        "wasserstein_distances": w_distances.tolist(),
        "kl_difference": kl_difference.tolist(),
        "top_dims_by_mean_diff": mean_diff_order.tolist(),
        "top_dims_by_wasserstein": w_dist_order.tolist(),
        "top_dims_by_kl_diff": kl_diff_order.tolist()
    }
    
    return distribution_analysis

def visualize_results(results, output_dir):
    """
    可视化分析结果
    
    参数:
        results: 分析结果
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置绘图风格
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({'font.size': 14})
    
    # 1. 可视化特征值分布
    plt.figure(figsize=(12, 8))
    
    # 特征值分布
    plt.subplot(2, 2, 1)
    plt.semilogy(results["pos_eigenvalues"], 'b.-', label='正样本')
    plt.semilogy(results["neg_eigenvalues"], 'r.-', label='负样本')
    plt.xlabel('维度')
    plt.ylabel('特征值（对数尺度）')
    plt.title('协方差矩阵特征值分布')
    plt.grid(True)
    plt.legend()
    
    # 累积方差解释比例
    plt.subplot(2, 2, 2)
    pos_normalized = results["pos_eigenvalues"] / np.sum(results["pos_eigenvalues"])
    neg_normalized = results["neg_eigenvalues"] / np.sum(results["neg_eigenvalues"])
    plt.plot(np.cumsum(pos_normalized), 'b.-', label='正样本')
    plt.plot(np.cumsum(neg_normalized), 'r.-', label='负样本')
    plt.xlabel('维度')
    plt.ylabel('累积方差解释比例')
    plt.title('累积方差解释比例')
    plt.grid(True)
    plt.legend()
    
    # 特征值比率
    plt.subplot(2, 2, 3)
    pos_ratios = results["pos_eigenvalues"][:-1] / np.maximum(results["pos_eigenvalues"][1:], 1e-10)
    neg_ratios = results["neg_eigenvalues"][:-1] / np.maximum(results["neg_eigenvalues"][1:], 1e-10)
    plt.plot(pos_ratios, 'b.-', label='正样本')
    plt.plot(neg_ratios, 'r.-', label='负样本')
    plt.xlabel('维度')
    plt.ylabel('相邻特征值比率')
    plt.title('相邻特征值比率')
    plt.grid(True)
    plt.legend()
    
    # 每个维度的方差
    plt.subplot(2, 2, 4)
    plt.plot(results["pos_var_per_dim"], 'b.-', label='正样本')
    plt.plot(results["neg_var_per_dim"], 'r.-', label='负样本')
    plt.xlabel('维度')
    plt.ylabel('方差')
    plt.title('每个维度的方差')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'eigenvalue_analysis.png'), dpi=300)
    plt.close()
    
    # 2. 可视化KL散度贡献
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.bar(range(len(results["pos_kl_per_dim"])), results["pos_kl_per_dim"])
    plt.xlabel('维度')
    plt.ylabel('KL散度')
    plt.title('正样本每个维度的KL散度贡献')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.bar(range(len(results["neg_kl_per_dim"])), results["neg_kl_per_dim"])
    plt.xlabel('维度')
    plt.ylabel('KL散度')
    plt.title('负样本每个维度的KL散度贡献')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'kl_divergence_analysis.png'), dpi=300)
    plt.close()
    
    # 3. 可视化分布差异
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.bar(range(len(results["distribution_analysis"]["mean_difference"])), 
            results["distribution_analysis"]["mean_difference"])
    plt.xlabel('维度')
    plt.ylabel('均值差异')
    plt.title('各维度的均值差异（正-负）')
    plt.grid(True)
    
    plt.subplot(2, 2, 2)
    plt.bar(range(len(results["distribution_analysis"]["wasserstein_distances"])), 
            results["distribution_analysis"]["wasserstein_distances"])
    plt.xlabel('维度')
    plt.ylabel('Wasserstein距离')
    plt.title('各维度的Wasserstein距离')
    plt.grid(True)
    
    plt.subplot(2, 2, 3)
    plt.bar(range(len(results["distribution_analysis"]["kl_difference"])), 
            results["distribution_analysis"]["kl_difference"])
    plt.xlabel('维度')
    plt.ylabel('KL散度差异')
    plt.title('各维度的KL散度差异（|正-负|）')
    plt.grid(True)
    
    # 添加PCA可视化
    if "pca_viz" in results:
        plt.subplot(2, 2, 4)
        pca_pos = results["pca_viz"]["pca_pos"]
        pca_neg = results["pca_viz"]["pca_neg"]
        plt.scatter(pca_pos[:, 0], pca_pos[:, 1], alpha=0.5, label='正样本', s=10)
        plt.scatter(pca_neg[:, 0], pca_neg[:, 1], alpha=0.5, label='负样本', s=10)
        plt.xlabel('主成分1')
        plt.ylabel('主成分2')
        plt.title('前两个主成分的分布')
        plt.legend()
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'distribution_difference.png'), dpi=300)
    plt.close()
    
    # 4. 创建热图可视化协方差矩阵
    plt.figure(figsize=(10, 8))
    
    # 使用前20个维度（如果存在）以保持可视化清晰
    dim_limit = min(20, len(results["pos_var_per_dim"]))
    
    plt.subplot(1, 2, 1)
    sns.heatmap(results["pos_cov_matrix"][:dim_limit, :dim_limit], 
                cmap='viridis', annot=False, fmt=".2f", cbar=True)
    plt.title(f'正样本协方差矩阵（前{dim_limit}维）')
    
    plt.subplot(1, 2, 2)
    sns.heatmap(results["neg_cov_matrix"][:dim_limit, :dim_limit], 
                cmap='viridis', annot=False, fmt=".2f", cbar=True)
    plt.title(f'负样本协方差矩阵（前{dim_limit}维）')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'covariance_heatmap.png'), dpi=300)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='分析VAE隐变量分布以估计数据流形的内在维数')
    parser.add_argument('--model_path', type=str, required=True, 
                        help='训练好的VAE模型路径')
    parser.add_argument('--features_path', type=str, required=True, 
                        help='用于分析的特征文件路径')
    parser.add_argument('--output_dir', type=str, default='manifold_analysis', 
                        help='输出结果的目录')
    parser.add_argument('--model_type', type=str, default='dual', choices=['dual', 'shared'],
                        help='VAE模型类型，dual或shared')
    parser.add_argument('--latent_dim', type=int, default=32, 
                        help='VAE潜在空间维度')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[128], 
                        help='VAE隐藏层维度')
    parser.add_argument('--batch_size', type=int, default=128, 
                        help='批量大小')
    parser.add_argument('--threshold_ratio', type=float, default=0.05, 
                        help='估计内在维数的阈值比例')
    parser.add_argument('--cumulative_threshold', type=float, default=0.95, 
                        help='累积方差解释比例的阈值')
    parser.add_argument('--seed', type=int, default=42, 
                        help='随机种子')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载特征
    print(f"加载特征文件: {args.features_path}")
    features = np.load(args.features_path)
    
    # 提取最后一层特征
    positive_features = features[:, 0, -1, :].astype(np.float32)
    negative_features = features[:, 1, -1, :].astype(np.float32)
    
    print(f"正样本特征形状: {positive_features.shape}")
    print(f"负样本特征形状: {negative_features.shape}")
    
    # 创建数据集和数据加载器
    dataset = EmbeddingDataset(positive_features, negative_features)
    data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    
    # 创建模型
    input_dim = positive_features.shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if args.model_type == 'dual':
        model = DualVAE(input_dim, args.latent_dim, args.hidden_dims)
    elif args.model_type == 'shared':
        model = SharedVAE(input_dim, args.latent_dim, args.hidden_dims)
    else:
        raise ValueError(f"不支持的模型类型: {args.model_type}")
    
    # 加载模型权重
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model = model.to(device)
    
    print(f"模型加载完成，开始收集隐变量统计信息...")
    
    # 收集隐变量统计信息
    pos_mu_all, pos_logvar_all, neg_mu_all, neg_logvar_all = collect_latent_statistics(
        model, data_loader, device, args.model_type
    )
    
    print(f"计算方差统计信息...")
    
    # 计算统计信息
    pos_var_per_dim, pos_cov_matrix, pos_eigenvalues, pos_eigenvectors = calculate_variance_statistics(pos_mu_all)
    neg_var_per_dim, neg_cov_matrix, neg_eigenvalues, neg_eigenvectors = calculate_variance_statistics(neg_mu_all)
    
    # 计算KL散度
    pos_kl_per_dim = calculate_kl_divergence(pos_mu_all, pos_logvar_all)
    neg_kl_per_dim = calculate_kl_divergence(neg_mu_all, neg_logvar_all)
    
    # 估计内在维数
    pos_dim_estimate = estimate_intrinsic_dimension(
        pos_eigenvalues, args.threshold_ratio, args.cumulative_threshold
    )
    neg_dim_estimate = estimate_intrinsic_dimension(
        neg_eigenvalues, args.threshold_ratio, args.cumulative_threshold
    )
    
    # 分析正负样本分布的差异
    distribution_analysis = analyze_gap_between_distributions(
        pos_mu_all, neg_mu_all, pos_logvar_all, neg_logvar_all
    )
    
    # 使用PCA进行可视化
    pca = PCA(n_components=2)
    pca_pos = pca.fit_transform(pos_mu_all)
    pca_neg = pca.transform(neg_mu_all)
    
    # 整合结果
    results = {
        "pos_var_per_dim": pos_var_per_dim.tolist(),
        "pos_eigenvalues": pos_eigenvalues.tolist(),
        "pos_dimension_estimate": pos_dim_estimate,
        "pos_kl_per_dim": pos_kl_per_dim.tolist(),
        "pos_cov_matrix": pos_cov_matrix.tolist(),
        
        "neg_var_per_dim": neg_var_per_dim.tolist(),
        "neg_eigenvalues": neg_eigenvalues.tolist(),
        "neg_dimension_estimate": neg_dim_estimate,
        "neg_kl_per_dim": neg_kl_per_dim.tolist(),
        "neg_cov_matrix": neg_cov_matrix.tolist(),
        
        "distribution_analysis": distribution_analysis,
        
        "pca_viz": {
            "pca_pos": pca_pos.tolist(),
            "pca_neg": pca_neg.tolist(),
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist()
        }
    }
    
    # 保存结果
    with open(os.path.join(args.output_dir, 'manifold_analysis_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # 可视化结果
    print("可视化分析结果...")
    visualize_results(results, args.output_dir)
    
    # 打印主要发现
    print("\n========= 主要分析结果 =========")
    print(f"正样本估计内在维数（肘部法则）: {pos_dim_estimate['elbow_method']}")
    print(f"正样本估计内在维数（累积方差）: {pos_dim_estimate['cumulative_variance']}")
    print(f"正样本估计内在维数（特征值比率）: {pos_dim_estimate['eigenvalue_ratio']}")
    
    print(f"\n负样本估计内在维数（肘部法则）: {neg_dim_estimate['elbow_method']}")
    print(f"负样本估计内在维数（累积方差）: {neg_dim_estimate['cumulative_variance']}")
    print(f"负样本估计内在维数（特征值比率）: {neg_dim_estimate['eigenvalue_ratio']}")
    
    print("\n========= 正负样本的维度差异 =========")
    print(f"前5个最显著差异的维度（基于均值差异）: {distribution_analysis['top_dims_by_mean_diff'][:5]}")
    print(f"前5个最显著差异的维度（基于Wasserstein距离）: {distribution_analysis['top_dims_by_wasserstein'][:5]}")
    print(f"前5个最显著差异的维度（基于KL散度差异）: {distribution_analysis['top_dims_by_kl_diff'][:5]}")
    
    print(f"\n分析完成！结果已保存到 {args.output_dir}")

if __name__ == "__main__":
    main() 