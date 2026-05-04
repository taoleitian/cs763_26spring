import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import argparse
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
import random
import torch.nn.functional as F
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[256, 128]):
        super(VAE, self).__init__()
        
        # 编码器
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                #nn.LayerNorm(hidden_dim),
                nn.ReLU()
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # 均值和方差层
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_var = nn.Linear(hidden_dims[-1], latent_dim)
        
        # 解码器
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                #nn.LayerNorm(hidden_dim),
                nn.ReLU()
            ])
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(hidden_dims[0], input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
        
    def encode(self, x):
        x = self.encoder(x)
        mu = self.fc_mu(x)
        log_var = self.fc_var(x)
        return mu, log_var
    
    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        return self.decode(z), mu, log_var

class SharedVAE(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[256, 128], temperature=0.5):
        super(SharedVAE, self).__init__()
        
        # 共享的编码器和解码器
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                #nn.LayerNorm(hidden_dim),
                nn.ReLU()
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # 正样本的均值和方差层
        self.fc_mu_pos = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_var_pos = nn.Linear(hidden_dims[-1], latent_dim)
        
        # 负样本的均值和方差层
        self.fc_mu_neg = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_var_neg = nn.Linear(hidden_dims[-1], latent_dim)
        
        # 解码器
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                #nn.LayerNorm(hidden_dim),
                nn.ReLU()
            ])
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(hidden_dims[0], input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
        
        self.temperature = temperature
        
    def encode_pos(self, x):
        x = self.encoder(x)
        mu = self.fc_mu_pos(x)
        log_var = self.fc_var_pos(x)
        return mu, log_var
    
    def encode_neg(self, x):
        x = self.encoder(x)
        mu = self.fc_mu_neg(x)
        log_var = self.fc_var_neg(x)
        return mu, log_var
    
    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x_pos, x_neg):
        # 正样本编码
        mu_pos, log_var_pos = self.encode_pos(x_pos)
        z_pos = self.reparameterize(mu_pos, log_var_pos)
        recon_pos = self.decode(z_pos)
        
        # 负样本编码
        mu_neg, log_var_neg = self.encode_neg(x_neg)
        z_neg = self.reparameterize(mu_neg, log_var_neg)
        recon_neg = self.decode(z_neg)
        
        return (recon_pos, mu_pos, log_var_pos), (recon_neg, mu_neg, log_var_neg)
    
    def get_latent(self, x_pos, x_neg):
        mu_pos, _ = self.encode_pos(x_pos)
        mu_neg, _ = self.encode_neg(x_neg)
        return mu_pos, mu_neg

class DualVAE(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[256, 128], temperature=0.5):
        super(DualVAE, self).__init__()
        self.positive_vae = VAE(input_dim, latent_dim, hidden_dims)
        self.negative_vae = VAE(input_dim, latent_dim, hidden_dims)
        self.temperature = temperature
        
    def forward(self, x_pos, x_neg):
        recon_pos, mu_pos, log_var_pos = self.positive_vae(x_pos)
        recon_neg, mu_neg, log_var_neg = self.negative_vae(x_neg)
        return (recon_pos, mu_pos, log_var_pos), (recon_neg, mu_neg, log_var_neg)
    
    def get_latent(self, x_pos, x_neg):
        mu_pos, _ = self.positive_vae.encode(x_pos)
        mu_neg, _ = self.negative_vae.encode(x_neg)
        return mu_pos, mu_neg

class EmbeddingDataset(Dataset):
    def __init__(self, positive_features, negative_features):
        self.positive_features = torch.FloatTensor(positive_features)
        self.negative_features = torch.FloatTensor(negative_features)
        
    def __len__(self):
        return len(self.positive_features)
    
    def __getitem__(self, idx):
        return self.positive_features[idx], self.negative_features[idx]

def generate_noisy_pairs(model, positive_features, negative_features, noise_std=0.5, batch_size=128, num_variants=1, n_noise=10, use_shared_vae=False, include_original_samples=True):
    """
    基于原始样本的latent space生成带有随机噪声的新样本对
    
    参数:
        model: 训练好的VAE模型（DualVAE或SharedVAE）
        positive_features: 原始正样本特征
        negative_features: 原始负样本特征
        noise_std: 随机噪声的强度
        batch_size: 批处理大小
        num_variants: 每个样本生成的变体数量
        n_noise: 为每个样本生成的随机噪声数量，从中选择最符合VAE分布的top num_variants个
        use_shared_vae: 是否使用SharedVAE模型
        include_original_samples: 是否在生成的样本中包含原始样本
    """
    device = next(model.parameters()).device
    model.eval()
    
    # 创建数据集和数据加载器
    dataset = EmbeddingDataset(positive_features, negative_features)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    generated_positive = []
    generated_negative = []
    
    with torch.no_grad():
        for pos_batch, neg_batch in tqdm(dataloader, desc="生成带噪声的样本对"):
            pos_batch = pos_batch.to(device)
            neg_batch = neg_batch.to(device)
            
            # 获取latent representation和VAE学到的分布参数
            if use_shared_vae:
                mu_pos, log_var_pos = model.encode_pos(pos_batch)
                mu_neg, log_var_neg = model.encode_neg(neg_batch)
                z_pos = model.reparameterize(mu_pos, log_var_pos)
                z_neg = model.reparameterize(mu_neg, log_var_neg)
            else:
                mu_pos, log_var_pos = model.positive_vae.encode(pos_batch)
                mu_neg, log_var_neg = model.negative_vae.encode(neg_batch)
                z_pos = model.positive_vae.reparameterize(mu_pos, log_var_pos)
                z_neg = model.negative_vae.reparameterize(mu_neg, log_var_neg)
            
            # 生成变体
            pos_variants = []
            neg_variants = []
            
            # 包含原始样本（根据参数决定）
            if include_original_samples:
                pos_variants.append(pos_batch)
                neg_variants.append(neg_batch)
            
            # 为正样本生成多个噪声版本
            pos_noisy_versions = []
            pos_likelihoods = []
            for _ in range(n_noise):
                # 生成随机噪声
                noise_pos = torch.randn_like(z_pos) * noise_std - 0.5*noise_std
                z_pos_noisy = z_pos + noise_pos
                
                # 计算在VAE学到的分布下的似然
                std_pos = torch.exp(0.5 * log_var_pos)
                log_likelihood = -0.5 * (
                    torch.sum(((z_pos_noisy - mu_pos) / std_pos) ** 2, dim=1) + 
                    torch.sum(torch.log(2 * np.pi * std_pos ** 2), dim=1)
                )
                
                pos_noisy_versions.append(z_pos_noisy)
                pos_likelihoods.append(log_likelihood)
            
            # 为负样本生成多个噪声版本
            neg_noisy_versions = []
            neg_likelihoods = []
            for _ in range(n_noise):
                # 生成随机噪声
                noise_neg = torch.randn_like(z_neg) * noise_std - 0.5*noise_std
                z_neg_noisy = z_neg + noise_neg
                
                # 计算在VAE学到的分布下的似然
                std_neg = torch.exp(0.5 * log_var_neg)
                log_likelihood = -0.5 * (
                    torch.sum(((z_neg_noisy - mu_neg) / std_neg) ** 2, dim=1) + 
                    torch.sum(torch.log(2 * np.pi * std_neg ** 2), dim=1)
                )
                
                neg_noisy_versions.append(z_neg_noisy)
                neg_likelihoods.append(log_likelihood)
            
            # 选择最符合VAE分布的top num_variants个噪声版本
            pos_likelihoods = torch.stack(pos_likelihoods, dim=0)  # [n_noise, batch_size]
            neg_likelihoods = torch.stack(neg_likelihoods, dim=0)  # [n_noise, batch_size]
            
            # 对每个样本选择最可能的噪声版本
            for i in range(min(num_variants, n_noise)):
                # 计算所有正样本噪声版本与所有负样本噪声版本的余弦相似度
                best_cos_sim = torch.zeros(pos_batch.size(0)).to(device) - float('inf')  # 初始化为负无穷
                best_pos_idx = torch.zeros(pos_batch.size(0), dtype=torch.long).to(device)
                best_neg_idx = torch.zeros(neg_batch.size(0), dtype=torch.long).to(device)
                
                # 遍历所有可能的正负样本噪声版本组合
                for pos_idx in range(n_noise):
                    z_pos_current = pos_noisy_versions[pos_idx]
                    
                    for neg_idx in range(n_noise):
                        z_neg_current = neg_noisy_versions[neg_idx]
                        
                        # 计算每个样本对的余弦相似度
                        cos_sim = F.cosine_similarity(z_pos_current, z_neg_current, dim=1)
                        
                        # 更新最佳相似度和对应索引
                        update_mask = cos_sim > best_cos_sim
                        best_cos_sim[update_mask] = cos_sim[update_mask]
                        best_pos_idx[update_mask] = pos_idx
                        best_neg_idx[update_mask] = neg_idx
                
                # 根据选择的索引获取对应的噪声版本
                z_pos_noisy = torch.stack([pos_noisy_versions[best_pos_idx[sample_idx]][sample_idx] 
                                          for sample_idx in range(pos_batch.size(0))])
                z_neg_noisy = torch.stack([neg_noisy_versions[best_neg_idx[sample_idx]][sample_idx] 
                                          for sample_idx in range(neg_batch.size(0))])
                
                # 将已选择的版本从候选中移除
                for sample_idx in range(pos_batch.size(0)):
                    pos_likelihoods[best_pos_idx[sample_idx], sample_idx] = float('-inf')
                    neg_likelihoods[best_neg_idx[sample_idx], sample_idx] = float('-inf')
                
                # 重建回原始维度
                if use_shared_vae:
                    recon_pos = model.decode(z_pos_noisy)
                    recon_neg = model.decode(z_neg_noisy)
                else:
                    recon_pos = model.positive_vae.decode(z_pos_noisy)
                    recon_neg = model.negative_vae.decode(z_neg_noisy)
                
                pos_variants.append(recon_pos)
                neg_variants.append(recon_neg)
            
            # 生成所有可能的组合
            for i in range(len(pos_variants)):
                for j in range(len(neg_variants)):
                    generated_positive.append(pos_variants[i].cpu().numpy())
                    generated_negative.append(neg_variants[j].cpu().numpy())
    
    # 合并所有批次的结果
    generated_positive = np.concatenate(generated_positive, axis=0)
    generated_negative = np.concatenate(generated_negative, axis=0)
    
    return generated_positive, generated_negative




def evaluate_vae_distribution(model, positive_features, negative_features, batch_size=128, use_shared_vae=False):
    """
    评估VAE学到的均值和方差是否能很好地描述数据的分布
    
    参数:
        model: 训练好的VAE模型（DualVAE或SharedVAE）
        positive_features: 原始正样本特征
        negative_features: 原始负样本特征
        batch_size: 批处理大小
        use_shared_vae: 是否使用SharedVAE模型
    
    返回:
        dict: 包含评估结果的字典
    """
    device = next(model.parameters()).device
    model.eval()
    
    # 创建数据集和数据加载器
    dataset = EmbeddingDataset(positive_features, negative_features)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    # 收集所有样本的latent表示和VAE学到的均值和方差
    all_pos_latent = []
    all_neg_latent = []
    all_pos_mu = []
    all_pos_log_var = []
    all_neg_mu = []
    all_neg_log_var = []
    
    with torch.no_grad():
        for pos_batch, neg_batch in tqdm(dataloader, desc="收集latent表示和VAE参数"):
            pos_batch = pos_batch.to(device)
            neg_batch = neg_batch.to(device)
            
            if use_shared_vae:
                # 获取SharedVAE的均值和方差
                mu_pos, log_var_pos = model.encode_pos(pos_batch)
                mu_neg, log_var_neg = model.encode_neg(neg_batch)
                z_pos = model.reparameterize(mu_pos, log_var_pos)
                z_neg = model.reparameterize(mu_neg, log_var_neg)
            else:
                # 获取DualVAE的均值和方差
                mu_pos, log_var_pos = model.positive_vae.encode(pos_batch)
                mu_neg, log_var_neg = model.negative_vae.encode(neg_batch)
                z_pos = model.positive_vae.reparameterize(mu_pos, log_var_pos)
                z_neg = model.negative_vae.reparameterize(mu_neg, log_var_neg)
            
            all_pos_latent.append(z_pos.cpu().numpy())
            all_neg_latent.append(z_neg.cpu().numpy())
            all_pos_mu.append(mu_pos.cpu().numpy())
            all_pos_log_var.append(log_var_pos.cpu().numpy())
            all_neg_mu.append(mu_neg.cpu().numpy())
            all_neg_log_var.append(log_var_neg.cpu().numpy())
    
    # 合并所有批次的结果
    all_pos_latent = np.concatenate(all_pos_latent, axis=0)
    all_neg_latent = np.concatenate(all_neg_latent, axis=0)
    all_pos_mu = np.concatenate(all_pos_mu, axis=0)
    all_pos_log_var = np.concatenate(all_pos_log_var, axis=0)
    all_neg_mu = np.concatenate(all_neg_mu, axis=0)
    all_neg_log_var = np.concatenate(all_neg_log_var, axis=0)
    
    # 计算正样本和负样本的均值和协方差
    pos_mean = np.mean(all_pos_latent, axis=0)
    pos_cov = np.cov(all_pos_latent, rowvar=False)
    
    neg_mean = np.mean(all_neg_latent, axis=0)
    neg_cov = np.cov(all_neg_latent, rowvar=False)
    
    # 计算VAE学到的均值和方差的平均值
    pos_mu_mean = np.mean(all_pos_mu, axis=0)
    pos_var_mean = np.mean(np.exp(all_pos_log_var), axis=0)
    
    neg_mu_mean = np.mean(all_neg_mu, axis=0)
    neg_var_mean = np.mean(np.exp(all_neg_log_var), axis=0)
    
    # 计算VAE学到的均值和方差与实际分布之间的差异
    pos_mu_diff = np.mean(np.abs(pos_mu_mean - pos_mean))
    pos_var_diff = np.mean(np.abs(pos_var_mean - np.diag(pos_cov)))
    
    neg_mu_diff = np.mean(np.abs(neg_mu_mean - neg_mean))
    neg_var_diff = np.mean(np.abs(neg_var_mean - np.diag(neg_cov)))
    
    # 计算VAE学到的分布下的似然
    pos_log_likelihood = []
    neg_log_likelihood = []
    
    for i in range(len(all_pos_latent)):
        # Add a larger epsilon for numerical stability
        eps = 1e-4
        
        # Ensure covariance matrices are symmetric and positive definite
        pos_cov_matrix = np.diag(np.exp(all_pos_log_var[i])) + eps * np.eye(all_pos_log_var[i].shape[0])
        neg_cov_matrix = np.diag(np.exp(all_neg_log_var[i])) + eps * np.eye(all_neg_log_var[i].shape[0])
        
        # Calculate log likelihoods with allow_singular=True for safety
        try:
            pos_log_likelihood.append(multivariate_normal.logpdf(
                all_pos_latent[i], 
                mean=all_pos_mu[i], 
                cov=pos_cov_matrix,
                allow_singular=True
            ))
            
            neg_log_likelihood.append(multivariate_normal.logpdf(
                all_neg_latent[i], 
                mean=all_neg_mu[i], 
                cov=neg_cov_matrix,
                allow_singular=True
            ))
        except np.linalg.LinAlgError as e:
            print(f"Warning: LinAlgError encountered in sample {i}: {e}")
            pos_log_likelihood.append(float('-inf'))
            neg_log_likelihood.append(float('-inf'))
    
    # Calculate cross log likelihoods
    pos_in_neg_log_likelihood = []
    neg_in_pos_log_likelihood = []
    
    for i in range(len(all_pos_latent)):
        eps = 1e-4
        pos_cov_matrix = np.diag(np.exp(all_pos_log_var[i])) + eps * np.eye(all_pos_log_var[i].shape[0])
        neg_cov_matrix = np.diag(np.exp(all_neg_log_var[i])) + eps * np.eye(all_neg_log_var[i].shape[0])
        
        try:
            pos_in_neg_log_likelihood.append(multivariate_normal.logpdf(
                all_pos_latent[i], 
                mean=all_neg_mu[i], 
                cov=neg_cov_matrix,
                allow_singular=True
            ))
            
            neg_in_pos_log_likelihood.append(multivariate_normal.logpdf(
                all_neg_latent[i], 
                mean=all_pos_mu[i], 
                cov=pos_cov_matrix,
                allow_singular=True
            ))
        except np.linalg.LinAlgError as e:
            print(f"Warning: LinAlgError encountered in cross-likelihood sample {i}: {e}")
            pos_in_neg_log_likelihood.append(float('-inf'))
            neg_in_pos_log_likelihood.append(float('-inf'))
    
    # 计算分离度（separation）
    # 使用马氏距离（Mahalanobis distance）计算两个分布之间的距离
    diff = pos_mean - neg_mean
    inv_cov = np.linalg.inv((pos_cov + neg_cov) / 2)
    mahalanobis_dist = np.sqrt(np.dot(np.dot(diff, inv_cov), diff))
    
    # 可视化（如果latent维度为2）
    if all_pos_latent.shape[1] == 2:
        plt.figure(figsize=(12, 6))
        
        # 绘制正样本和负样本
        plt.subplot(1, 2, 1)
        plt.scatter(all_pos_latent[:, 0], all_pos_latent[:, 1], alpha=0.5, label='正样本')
        plt.scatter(all_neg_latent[:, 0], all_neg_latent[:, 1], alpha=0.5, label='负样本')
        
        # 绘制VAE学到的分布等高线
        x, y = np.mgrid[all_pos_latent[:, 0].min():all_pos_latent[:, 0].max():100j, 
                        all_pos_latent[:, 1].min():all_pos_latent[:, 1].max():100j]
        pos = np.dstack((x, y))
        
        # 使用VAE学到的均值和方差绘制分布
        rv_pos = multivariate_normal(pos_mu_mean, np.diag(pos_var_mean))
        rv_neg = multivariate_normal(neg_mu_mean, np.diag(neg_var_mean))
        
        plt.contour(x, y, rv_pos.pdf(pos), levels=5, colors='blue', alpha=0.5)
        plt.contour(x, y, rv_neg.pdf(pos), levels=5, colors='red', alpha=0.5)
        
        plt.title('VAE学到的分布')
        plt.legend()
        
        # 绘制对数似然分布
        plt.subplot(1, 2, 2)
        plt.hist(pos_log_likelihood, bins=30, alpha=0.5, label='正样本在VAE正样本分布下的对数似然')
        plt.hist(neg_log_likelihood, bins=30, alpha=0.5, label='负样本在VAE负样本分布下的对数似然')
        plt.hist(pos_in_neg_log_likelihood, bins=30, alpha=0.5, label='正样本在VAE负样本分布下的对数似然')
        plt.hist(neg_in_pos_log_likelihood, bins=30, alpha=0.5, label='负样本在VAE正样本分布下的对数似然')
        plt.title('VAE分布对数似然')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('vae_distribution_evaluation.png')
        plt.close()
    
    # 返回评估结果
    results = {
        'pos_mean': pos_mean,
        'pos_cov': pos_cov,
        'neg_mean': neg_mean,
        'neg_cov': neg_cov,
        'pos_mu_mean': pos_mu_mean,
        'pos_var_mean': pos_var_mean,
        'neg_mu_mean': neg_mu_mean,
        'neg_var_mean': neg_var_mean,
        'pos_mu_diff': pos_mu_diff,
        'pos_var_diff': pos_var_diff,
        'neg_mu_diff': neg_mu_diff,
        'neg_var_diff': neg_var_diff,
        'pos_log_likelihood_mean': np.mean(pos_log_likelihood),
        'neg_log_likelihood_mean': np.mean(neg_log_likelihood),
        'pos_in_neg_log_likelihood_mean': np.mean(pos_in_neg_log_likelihood),
        'neg_in_pos_log_likelihood_mean': np.mean(neg_in_pos_log_likelihood),
        'mahalanobis_distance': mahalanobis_dist
    }
    
    return results

def main():
    # 设置随机种子
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    
    parser = argparse.ArgumentParser(description='Generate noisy pairs using trained VAE')
    parser.add_argument('--model_path', type=str, default='', help='Path to the trained VAE model')
    parser.add_argument('--input_features', type=str, default='/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train_10k.npy', help='Path to the input features file')
    parser.add_argument('--output_dir', type=str, default='/nobackup2/taoleitian/rm/vae_results/hh_rlhf/llama_sft_10k_simple/generated_pairs', help='Output directory for generated pairs')
    parser.add_argument('--noise_std', type=float, default=0.01, help='Standard deviation of Gaussian noise')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for generation')
    parser.add_argument('--latent_dim', type=int, default=32, help='Latent dimension of VAE')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[128], help='Hidden layer dimensions')
    parser.add_argument('--num_variants', type=int, default=2, help='每个样本生成的变体数量')
    parser.add_argument('--n_noise', type=int, default=20, help='为每个样本生成的随机噪声数量，从中选择最符合VAE分布的top num_variants个')
    parser.add_argument('--use_shared_vae', action='store_true', help='使用SharedVAE模型而不是DualVAE')
    parser.add_argument('--evaluate_vae', action='store_true', help='评估VAE学到的分布')
    parser.add_argument('--n_components', type=int, default=1, help='GMM的组件数量')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--include_original_samples', type=str, default='false', choices=['true', 'false'], help='是否在生成的样本中包含原始样本')
    args = parser.parse_args()
    
    # 将字符串转换为布尔值
    args.include_original_samples = args.include_original_samples.lower() == 'true'
    
    # 使用命令行参数中的种子
    seed = args.seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载特征文件
    print("加载特征文件...")
    features = np.load(args.input_features)
    positive_features = features[:, 0, -1, :].astype(np.float32)
    negative_features = features[:, 1, -1, :].astype(np.float32)
    
    print(f"输入正样本形状: {positive_features.shape}")
    print(f"输入负样本形状: {negative_features.shape}")
    
    # 加载模型
    print("\n加载VAE模型...")
    input_dim = positive_features.shape[1]
    
    if args.use_shared_vae:
        print("使用SharedVAE模型")
        model = SharedVAE(input_dim, args.latent_dim, args.hidden_dims)
    else:
        print("使用DualVAE模型")
        model = DualVAE(input_dim, args.latent_dim, args.hidden_dims)
    
    model.load_state_dict(torch.load(args.model_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    

    
    # 评估VAE学到的分布
    if args.evaluate_vae:
        print("\n评估VAE学到的分布...")
        vae_results = evaluate_vae_distribution(
            model,
            positive_features,
            negative_features,
            batch_size=args.batch_size,
            use_shared_vae=args.use_shared_vae
        )
        
        print("\nVAE分布评估结果:")
        print("\n正样本分布参数:")
        print("均值:")
        print(vae_results['pos_mu_mean'])
        print("\n方差:")
        print(vae_results['pos_var_mean'])
        
        print("\n负样本分布参数:")
        print("均值:")
        print(vae_results['neg_mu_mean'])
        print("\n方差:")
        print(vae_results['neg_var_mean'])
        
        print(f"\n正样本均值差异: {vae_results['pos_mu_diff']:.4f}")
        print(f"正样本方差差异: {vae_results['pos_var_diff']:.4f}")
        print(f"负样本均值差异: {vae_results['neg_mu_diff']:.4f}")
        print(f"负样本方差差异: {vae_results['neg_var_diff']:.4f}")
        print(f"正样本在VAE正样本分布下的平均对数似然: {vae_results['pos_log_likelihood_mean']:.4f}")
        print(f"负样本在VAE负样本分布下的平均对数似然: {vae_results['neg_log_likelihood_mean']:.4f}")
        print(f"正样本在VAE负样本分布下的平均对数似然: {vae_results['pos_in_neg_log_likelihood_mean']:.4f}")
        print(f"负样本在VAE正样本分布下的平均对数似然: {vae_results['neg_in_pos_log_likelihood_mean']:.4f}")
        print(f"马氏距离: {vae_results['mahalanobis_distance']:.4f}")
        
        # 保存评估结果
        np.save(os.path.join(args.output_dir, "vae_distribution_evaluation_results.npy"), vae_results)
        print(f"VAE分布评估结果已保存到 {os.path.join(args.output_dir, 'vae_distribution_evaluation_results.npy')}")
    
    # 生成带噪声的样本对
    print("\n生成带噪声的样本对...")
    generated_positive, generated_negative = generate_noisy_pairs(
        model,
        positive_features,
        negative_features,
        noise_std=args.noise_std,
        batch_size=args.batch_size,
        num_variants=args.num_variants,
        n_noise=args.n_noise,
        use_shared_vae=args.use_shared_vae,
        include_original_samples=args.include_original_samples
    )
    
    # 计算每个样本生成的组合数量
    num_combinations = (args.num_variants + (1 if args.include_original_samples else 0)) * (args.num_variants + (1 if args.include_original_samples else 0))
    
    # 创建与原始features相同格式的数组
    generated_features = np.zeros((len(generated_positive), 2, 1, positive_features.shape[1]))
    generated_features[:, 0, -1, :] = generated_positive
    generated_features[:, 1, -1, :] = generated_negative
    
    # 保存生成的样本对
    output_path = os.path.join(args.output_dir, "generated_noisy_pairs.npy")
    np.save(output_path, generated_features)
    
    print(f"\n生成的样本对已保存到 {output_path}")
    print(f"生成特征形状: {generated_features.shape}")
    print(f"每个原始样本生成了 {num_combinations} 种组合")
    print(f"包含原始样本: {'是' if args.include_original_samples else '否'}")

if __name__ == "__main__":
    main() 