import numpy as np
import torch
import faiss
import time
import matplotlib.pyplot as plt
import faiss.contrib.torch_utils
from torch.distributions import MultivariateNormal
import torch.nn.functional as F
import umap.umap_ as umap
from sklearn.decomposition import PCA
from accelerate import Accelerator
from torch.utils.data import Dataset, DataLoader
import torch.distributed as dist

class FeatureDataset(Dataset):
    def __init__(self, features):
        self.features = features
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx]

def find_boundary_samples(features, negative_features, index, k, m, accelerator):
    """
    选择具有最大KNN距离的边界样本，同时考虑正样本和负样本的距离
    
    参数:
        features: 正样本特征
        negative_features: 负样本特征
        index: Faiss索引
        k: k-NN中的k值
        m: 要选择的边界样本数量
        accelerator: 用于分布式计算的Accelerator实例
    返回:
        features[boundary_indices]: 边界样本
        boundary_indices: 边界样本的索引
    """
    # 归一化特征
    features_norm = torch.norm(features, p=2, dim=1, keepdim=True)
    normed_features = features / features_norm
    
    # 移动到CPU用于Faiss
    if torch.cuda.is_available() and features.is_cuda:
        normed_features = normed_features.cpu()
    
    # 从所有进程收集特征
    gathered_features = accelerator.gather(normed_features)
    
    if accelerator.is_main_process:
        # 计算到正样本的KNN距离
        pos_distances, _ = index.search(gathered_features, k)
        pos_mean_distances = np.mean(pos_distances, axis=1)  # 使用mean距离度量
        
        # 计算到负样本的KNN距离
        neg_distances, _ = index.search(gathered_features, k)
        neg_mean_distances = np.mean(neg_distances, axis=1)
        
        # 计算综合距离分数
        # 我们希望选择那些到正样本距离大且到负样本距离小的样本
        combined_scores = pos_mean_distances - neg_mean_distances
        
        # 选择得分最高的m个样本作为边界样本
        _, boundary_indices = torch.topk(torch.tensor(combined_scores), m)
    else:
        boundary_indices = None
    
    # 广播边界索引到所有进程
    if dist.is_initialized():
        if accelerator.is_main_process:
            boundary_indices = boundary_indices.cuda()
        boundary_indices = accelerator.broadcast(boundary_indices)
    
    return features[boundary_indices], boundary_indices

def synthesize_outliers(boundary_samples, num_outliers, std=0.1):
    """
    Synthesize outliers around boundary samples
    
    Parameters:
        boundary_samples: Boundary samples
        num_outliers: Number of outliers to generate per boundary sample
        std: Standard deviation of Gaussian noise
    """
    device = boundary_samples.device
    outliers = []
    for sample in boundary_samples:
        # Use multivariate Gaussian distribution to generate outliers
        mean = sample
        cov = torch.eye(sample.shape[0], device=device) * std
        distribution = MultivariateNormal(mean, cov)
        
        # Generate multiple outliers for each boundary sample
        synthetic_outliers = distribution.sample((num_outliers,))
        outliers.append(synthetic_outliers)
    
    return torch.cat(outliers, dim=0)

def accept_outliers(outliers, index, k, threshold):
    """
    Accept outliers with large k-NN distances
    
    Parameters:
        outliers: Candidate outliers
        index: Faiss index
        k: k in k-NN
        threshold: Acceptance threshold
    """
    outliers_norm = torch.norm(outliers, p=2, dim=1, keepdim=True)
    normed_outliers = outliers / outliers_norm
    
    if torch.cuda.is_available() and outliers.is_cuda:
        normed_outliers = normed_outliers.cpu()
    
    distances, _ = index.search(normed_outliers, k)
    k_nn_distances = distances[:, -1]
    
    # Select outliers with k-NN distance greater than threshold
    accepted_mask = k_nn_distances > threshold
    if torch.cuda.is_available() and outliers.is_cuda:
        accepted_mask = accepted_mask.to(outliers.device)
    return outliers[accepted_mask]

def generate_and_visualize_outliers(features, negative_samples, k=5000, m=10, 
                                  num_outliers_per_boundary=5, std=0.1, threshold=0.5,
                                  batch_size=32):
    """
    主函数：生成和可视化outliers，支持分布式计算
    """
    # 初始化accelerator
    accelerator = Accelerator()
    device = accelerator.device
    
    # 创建数据集和数据加载器
    dataset = FeatureDataset(features)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    # 准备数据加载器
    dataloader = accelerator.prepare(dataloader)
    
    # 在主进程上初始化Faiss索引
    feature_dim = features.shape[1]
    if accelerator.is_main_process:
        # 创建两个索引，分别用于正样本和负样本
        pos_index = faiss.IndexFlatL2(feature_dim)
        neg_index = faiss.IndexFlatL2(feature_dim)
        
        # 添加正样本和负样本到各自的索引
        features_cpu = features.cpu()
        negative_cpu = negative_samples.cpu()
        pos_index.add(features_cpu)
        neg_index.add(negative_cpu)
    
    # 找到边界样本
    boundary_samples, boundary_indices = find_boundary_samples(
        features, 
        negative_samples,
        pos_index if accelerator.is_main_process else None,
        k, m, accelerator
    )
    
    # 在主进程上合成outliers
    if accelerator.is_main_process:
        synthetic_outliers = synthesize_outliers(boundary_samples, num_outliers_per_boundary, std)
        accepted_outliers = accept_outliers(synthetic_outliers, pos_index, k, threshold)
    else:
        accepted_outliers = None
        synthetic_outliers = None
    
    # 广播结果到所有进程
    if dist.is_initialized():
        accepted_outliers = accelerator.broadcast(accepted_outliers)
        boundary_samples = accelerator.broadcast(boundary_samples)
    
    # 只在主进程上进行可视化
    if accelerator.is_main_process and accepted_outliers is not None:
        features_np = features.cpu().numpy()
        outliers_np = accepted_outliers.cpu().numpy()
        boundary_np = boundary_samples.cpu().numpy()
        negative_np = negative_samples.cpu().numpy()
        
        # 合并正样本和负样本用于PCA
        combined_data_simple = np.vstack([features_np, negative_np])
        
        # PCA降维
        pca = PCA(n_components=2)
        embedded_data = pca.fit_transform(combined_data_simple)
        
        # 分离不同类型的样本
        n_features = features_np.shape[0]
        embedded_features = embedded_data[:n_features]
        embedded_negative = embedded_data[n_features:]
        embedded_boundary = pca.transform(boundary_np)
        
        # 绘图
        plt.figure(figsize=(12, 8))
        plt.scatter(embedded_features[:, 0], embedded_features[:, 1], 
                   c='#1f77b4', label='Positive Samples', alpha=0.7, s=15)
        plt.scatter(embedded_negative[:, 0], embedded_negative[:, 1], 
                   c='#ff7f0e', label='Negative Samples', alpha=0.7, s=15)
        plt.scatter(embedded_boundary[:, 0], embedded_boundary[:, 1], 
                   c='#d62728', label='Boundary Samples', alpha=0.9, s=30, marker='x')
        
        plt.title('PCA Visualization of Positive, Negative, and Boundary Samples (k=5000, mean distance)')
        plt.xlabel('Principal Component 1')
        plt.ylabel('Principal Component 2')
        plt.legend()
        plt.grid(True)
        plt.savefig('positive_negative_boundary_pca_visualization.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Number of generated outliers: {outliers_np.shape[0]}")
        print(f"Number of boundary samples: {boundary_np.shape[0]}")
        print(f"Number of negative samples: {negative_np.shape[0]}")
        print(f"PCA explained variance ratio: {pca.explained_variance_ratio_}")
        
        return accepted_outliers, boundary_samples, boundary_indices
    
    return None, None, None

# Usage example
if __name__ == "__main__":
    # Initialize accelerator
    accelerator = Accelerator()
    device = accelerator.device
    
    # Load features from files
    positive_features = np.load("/nobackup2/taoleitian/rm/embeddings/12k_14k_positive_AceMath.npy")
    negative_features = np.load("/nobackup2/taoleitian/rm/embeddings/12k_14k_negative_AceMath.npy")
    
    # Use last layer features
    dim = -1
    positive_last_layer = positive_features[:, dim, :]
    negative_last_layer = negative_features[:, dim, :]
    
    # Convert to torch tensors
    features = torch.tensor(positive_last_layer).to(device)
    negative_samples = torch.tensor(negative_last_layer).to(device)
    
    if accelerator.is_main_process:
        print(f"Loaded positive feature shape: {features.shape}")
        print(f"Loaded negative feature shape: {negative_samples.shape}")
    
    # Generate and visualize outliers
    outliers, boundary_samples, boundary_indices = generate_and_visualize_outliers(
        features=features,
        negative_samples=negative_samples,
        k=5000,
        m=100,
        num_outliers_per_boundary=5,
        std=0.01,
        threshold=0.5,
        batch_size=32
    )