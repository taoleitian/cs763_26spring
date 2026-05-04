import os
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import argparse
import random

def set_seed(seed):
    """设置随机种子以确保结果可重复"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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
        # 正样本VAE
        recon_pos, mu_pos, log_var_pos = self.positive_vae(x_pos)
        # 负样本VAE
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

def wasserstein_distance(mu1, log_var1, mu2, log_var2):
    """
    计算两个高斯分布之间的Wasserstein距离（2-Wasserstein）
    
    参数:
        mu1: 第一个分布的均值 [batch_size, latent_dim]
        log_var1: 第一个分布的对数方差 [batch_size, latent_dim]
        mu2: 第二个分布的均值 [batch_size, latent_dim]
        log_var2: 第二个分布的对数方差 [batch_size, latent_dim]
    
    返回:
        wasserstein_dist: Wasserstein距离 [batch_size]
    """
    sigma1 = torch.exp(0.5 * log_var1)  # 标准差
    sigma2 = torch.exp(0.5 * log_var2)
    
    # 计算Wasserstein距离的平方
    term1 = torch.sum((mu1 - mu2)**2, dim=1)  # 均值差的平方和
    term2 = torch.sum((sigma1 - sigma2)**2, dim=1)  # 标准差差的平方和
    w2 = term1 + term2  # W_2^2
    
    return torch.sqrt(w2 + 1e-6)  # 防止数值不稳定

def contrastive_loss(z_pos, z_neg, temperature=0.5):
    """
    计算基于Wasserstein距离的对比损失，使正样本和负样本在潜在空间中的分布差异更大
    
    参数:
        z_pos: 正样本的潜在表示
        z_neg: 负样本的潜在表示
        temperature: 温度参数，控制分布的平滑程度
    
    返回:
        基于Wasserstein距离的对比损失
    """
    # 计算正样本和负样本的均值和方差
    mu_pos = torch.mean(z_pos, dim=0)
    log_var_pos = torch.log(torch.var(z_pos, dim=0, unbiased=False) + 1e-6)
    
    mu_neg = torch.mean(z_neg, dim=0)
    log_var_neg = torch.log(torch.var(z_neg, dim=0, unbiased=False) + 1e-6)
    
    # 扩展维度以匹配wasserstein_distance函数的输入要求
    mu_pos = mu_pos.unsqueeze(0)  # [1, latent_dim]
    log_var_pos = log_var_pos.unsqueeze(0)  # [1, latent_dim]
    mu_neg = mu_neg.unsqueeze(0)  # [1, latent_dim]
    log_var_neg = log_var_neg.unsqueeze(0)  # [1, latent_dim]
    
    # 计算Wasserstein距离
    wasserstein_dist = wasserstein_distance(mu_pos, log_var_pos, mu_neg, log_var_neg)
    
    # 使用温度参数缩放Wasserstein距离
    scaled_dist = wasserstein_dist / temperature
    
    # 最大化Wasserstein距离（通过最小化负距离）
    loss = -scaled_dist
    
    return loss

def vae_loss(recon_x, x, mu, log_var, kl_weight=0.1):
    """
    计算VAE的重构损失和KL散度损失
    
    参数:
        recon_x: 重建的输入
        x: 原始输入
        mu: 均值
        log_var: 对数方差
        kl_weight: KL散度损失的权重系数
    """
    # 计算余弦相似度损失 (1 - cosine_similarity)
    # 首先对向量进行归一化
    x_norm = torch.nn.functional.normalize(x, p=2, dim=1)
    recon_norm = torch.nn.functional.normalize(recon_x, p=2, dim=1)
    # 计算余弦相似度
    cosine_sim = torch.sum(x_norm * recon_norm, dim=1)
    # 转换为损失 (1 - cosine_sim)
    recon_loss = torch.mean(1 - cosine_sim)
    # 计算L2距离损失
    #recon_loss = torch.mean(torch.sum((recon_x - x) ** 2, dim=1))    
    # KL散度损失
    kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
    
    return recon_loss, kl_loss, recon_loss + kl_weight * kl_loss

def train_vae(train_positive, train_negative, val_positive=None, val_negative=None,
              latent_dim=32, hidden_dims=[256, 128], batch_size=128, epochs=50,
              lr=1e-4, temperature=0.5, contrastive_weight=1.0, kl_weight=1.0, output_dir="vae_results",
              use_shared_vae=False):
    """
    训练VAE模型
    
    参数:
        train_positive: 训练集正样本特征
        train_negative: 训练集负样本特征
        val_positive: 验证集正样本特征
        val_negative: 验证集负样本特征
        latent_dim: 潜在空间维度
        hidden_dims: 隐藏层维度列表
        batch_size: 批次大小
        epochs: 训练轮数
        lr: 学习率
        temperature: 对比损失的温度参数
        contrastive_weight: 对比损失的权重
        kl_weight: KL散度的权重
        output_dir: 输出目录
        use_shared_vae: 是否使用共享VAE
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建数据集和数据加载器
    train_dataset = EmbeddingDataset(train_positive, train_negative)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    if val_positive is not None and val_negative is not None:
        val_dataset = EmbeddingDataset(val_positive, val_negative)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 创建模型
    input_dim = train_positive.shape[1]
    if use_shared_vae:
        model = SharedVAE(input_dim, latent_dim, hidden_dims, temperature)
    else:
        model = DualVAE(input_dim, latent_dim, hidden_dims, temperature)
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练循环
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    for epoch in range(epochs):
        # 计算当前epoch的对比损失权重（warmup机制）
        if epoch < 2:  # 前两个epoch进行warmup
            current_contrastive_weight = contrastive_weight * (epoch + 1) / 2
        else:
            current_contrastive_weight = contrastive_weight
            
        # 训练阶段
        model.train()
        train_loss = 0
        train_recon_loss = 0
        train_kl_loss = 0
        train_contrastive_loss = 0
        
        for pos_batch, neg_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            pos_batch = pos_batch.to(device)
            neg_batch = neg_batch.to(device)
            
            optimizer.zero_grad()
            
            # 前向传播
            (recon_pos, mu_pos, log_var_pos), (recon_neg, mu_neg, log_var_neg) = model(pos_batch, neg_batch)
            
            # 计算VAE损失（包含重构损失和KL损失）
            recon_loss_pos, kl_loss_pos, vae_loss_pos = vae_loss(recon_pos, pos_batch, mu_pos, log_var_pos, kl_weight)
            recon_loss_neg, kl_loss_neg, vae_loss_neg = vae_loss(recon_neg, neg_batch, mu_neg, log_var_neg, kl_weight)
            vae_loss_total = vae_loss_pos + vae_loss_neg
            recon_loss_total = recon_loss_pos + recon_loss_neg
            kl_loss_total = kl_loss_pos + kl_loss_neg
            
            # 计算对比损失
            z_pos, z_neg = model.get_latent(pos_batch, neg_batch)
            cont_loss = contrastive_loss(z_pos, z_neg, temperature)
            
            # 总损失
            loss = vae_loss_total + current_contrastive_weight * cont_loss
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_recon_loss += recon_loss_total.item()
            train_kl_loss += kl_loss_total.item()
            train_contrastive_loss += cont_loss.item()
        
        train_loss /= len(train_loader)
        train_recon_loss /= len(train_loader)
        train_kl_loss /= len(train_loader)
        train_contrastive_loss /= len(train_loader)
        
        # 验证阶段
        if val_positive is not None and val_negative is not None:
            model.eval()
            val_loss = 0
            val_recon_loss = 0
            val_kl_loss = 0
            val_contrastive_loss = 0
            
            with torch.no_grad():
                for pos_batch, neg_batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                    pos_batch = pos_batch.to(device)
                    neg_batch = neg_batch.to(device)
                    
                    (recon_pos, mu_pos, log_var_pos), (recon_neg, mu_neg, log_var_neg) = model(pos_batch, neg_batch)
                    
                    # 计算VAE损失（包含重构损失和KL损失）
                    recon_loss_pos, kl_loss_pos, vae_loss_pos = vae_loss(recon_pos, pos_batch, mu_pos, log_var_pos, kl_weight)
                    recon_loss_neg, kl_loss_neg, vae_loss_neg = vae_loss(recon_neg, neg_batch, mu_neg, log_var_neg, kl_weight)
                    vae_loss_total = vae_loss_pos + vae_loss_neg
                    recon_loss_total = recon_loss_pos + recon_loss_neg
                    kl_loss_total = kl_loss_pos + kl_loss_neg
                    
                    # 计算对比损失
                    z_pos, z_neg = model.get_latent(pos_batch, neg_batch)
                    cont_loss = contrastive_loss(z_pos, z_neg, temperature)
                    
                    # 总损失
                    loss = vae_loss_total + current_contrastive_weight * cont_loss
                    
                    val_loss += loss.item()
                    val_recon_loss += recon_loss_total.item()
                    val_kl_loss += kl_loss_total.item()
                    val_contrastive_loss += cont_loss.item()
            
            val_loss /= len(val_loader)
            val_recon_loss /= len(val_loader)
            val_kl_loss /= len(val_loader)
            val_contrastive_loss /= len(val_loader)
            
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_loss:.4f} (Recon: {train_recon_loss:.4f}, KL: {train_kl_loss:.4f}, Cont: {train_contrastive_loss:.4f}) - "
                  f"Val Loss: {val_loss:.4f} (Recon: {val_recon_loss:.4f}, KL: {val_kl_loss:.4f}, Cont: {val_contrastive_loss:.4f}) - "
                  f"Contrastive Weight: {current_contrastive_weight:.2f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # 保存最佳模型
                torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pt"))
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
        else:
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_loss:.4f} (Recon: {train_recon_loss:.4f}, KL: {train_kl_loss:.4f}, Cont: {train_contrastive_loss:.4f}) - "
                  f"Contrastive Weight: {current_contrastive_weight:.2f}")
    
    return model

def main():
    parser = argparse.ArgumentParser(description='Train VAE with contrastive loss')
    parser.add_argument('--latent_dim', type=int, default=256, help='Latent dimension')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[1024], help='Hidden layer dimensions')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--temperature', type=float, default=1.0, help='Temperature for contrastive loss')
    parser.add_argument('--contrastive_weight', type=float, default=0.0, help='Weight for contrastive loss')
    parser.add_argument('--kl_weight', type=float, default=0.0, help='Weight for KL divergence loss')
    parser.add_argument('--output_dir', type=str, default='/nobackup2/taoleitian/rm/vae_results/hh_rlhf/llama_sft_10k_simple', help='Output directory')
    parser.add_argument('--use_shared_vae', action='store_true', help='Use shared encoder and decoder for positive and negative samples')
    parser.add_argument('--train_features_path', type=str, default='/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/train_10k.npy', help='Path to training features file')
    parser.add_argument('--test_features_path', type=str, default='/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/test.npy', help='Path to test features file')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--num_train_samples', type=int, default=1, help='Number of training samples to use (-1 for all)')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建输出目录
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = f"vae_results_latent{args.latent_dim}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存实验配置
    with open(f'{output_dir}/experiment_config.txt', 'w') as f:
        f.write("实验配置\n")
        f.write("=" * 50 + "\n\n")
        for arg in vars(args):
            f.write(f"{arg}: {getattr(args, arg)}\n")
    
    # 加载特征文件
    print("加载特征文件...")
    train_features = np.load(args.train_features_path)
    test_features = np.load(args.test_features_path)
    #test_features = train_features
    
    # 提取最后一层特征
    train_positive = train_features[:, 0, -1, :].astype(np.float32)
    train_negative = train_features[:, 1, -1, :].astype(np.float32)
    test_positive = test_features[:, 0, -1, :].astype(np.float32)
    test_negative = test_features[:, 1, -1, :].astype(np.float32)
    
    # 如果指定了训练样本数量，则进行采样
    if args.num_train_samples > 0 and args.num_train_samples < len(train_positive):
        print(f"Using {args.num_train_samples} training samples.")
        indices = np.arange(len(train_positive))
        np.random.shuffle(indices)
        sample_indices = indices[:args.num_train_samples]
        train_positive = train_positive[sample_indices]
        train_negative = train_negative[sample_indices]
    
    print(f"训练集正样本形状: {train_positive.shape}")
    print(f"训练集负样本形状: {train_negative.shape}")
    print(f"测试集正样本形状: {test_positive.shape}")
    print(f"测试集负样本形状: {test_negative.shape}")
    
    # 训练模型
    print("\n开始训练VAE模型...")
    model = train_vae(
        train_positive,
        train_negative,
        val_positive=test_positive,
        val_negative=test_negative,
        latent_dim=args.latent_dim,
        hidden_dims=args.hidden_dims,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        temperature=args.temperature,
        contrastive_weight=args.contrastive_weight,
        kl_weight=args.kl_weight,
        output_dir=output_dir,
        use_shared_vae=args.use_shared_vae
    )
    
    print(f"\n训练完成！结果已保存到 {output_dir}")
    
    # 加载最佳模型并保存重建的embedding
    print("\n保存重建的embedding...")
    best_model_path = os.path.join(output_dir, "best_model.pt")
    model.load_state_dict(torch.load(best_model_path))
    model.eval()
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # 使用DataLoader分批处理训练数据
    train_dataset = EmbeddingDataset(train_positive, train_negative)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    
    reconstructed_positive = []
    reconstructed_negative = []
    
    with torch.no_grad():
        for pos_batch, neg_batch in tqdm(train_loader, desc="重建训练集embedding"):
            pos_batch = pos_batch.to(device)
            neg_batch = neg_batch.to(device)
            
            # 重建正样本和负样本
            (recon_pos, _, _), (recon_neg, _, _) = model(pos_batch, neg_batch)
            reconstructed_positive.append(recon_pos.cpu().numpy())
            reconstructed_negative.append(recon_neg.cpu().numpy())
    
    # 合并所有批次的结果
    reconstructed_positive = np.concatenate(reconstructed_positive, axis=0)
    reconstructed_negative = np.concatenate(reconstructed_negative, axis=0)
    
    # 创建与原始train_features相同格式的数组
    reconstructed_features = np.zeros_like(train_features)
    reconstructed_features[:, 0, -1, :] = reconstructed_positive
    reconstructed_features[:, 1, -1, :] = reconstructed_negative
    
    # 保存重建的embedding
    np.save(os.path.join(output_dir, "reconstructed_train_features.npy"), reconstructed_features)
    
    print(f"重建的embedding已保存到 {output_dir}")
    print(f"重建特征形状: {reconstructed_features.shape}")

if __name__ == "__main__":
    main() 