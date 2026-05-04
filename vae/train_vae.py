import os
os.environ['CUDA_VISIBLE_DEVICES'] = '4'
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import argparse

class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[256, 128]):
        super(VAE, self).__init__()
        
        # 编码器
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim)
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
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim)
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

class ContrastiveVAE(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[256, 128], temperature=0.5):
        super(ContrastiveVAE, self).__init__()
        self.vae = VAE(input_dim, latent_dim, hidden_dims)
        self.temperature = temperature
        
    def forward(self, x):
        return self.vae(x)
    
    def get_latent(self, x):
        mu, _ = self.vae.encode(x)
        return mu

class EmbeddingDataset(Dataset):
    def __init__(self, positive_features, negative_features):
        self.positive_features = torch.FloatTensor(positive_features)
        self.negative_features = torch.FloatTensor(negative_features)
        
    def __len__(self):
        return len(self.positive_features)
    
    def __getitem__(self, idx):
        return self.positive_features[idx], self.negative_features[idx]

def contrastive_loss(z_pos, z_neg, temperature=0.5):
    """
    计算对比损失，使正样本和负样本在潜在空间中距离更大
    """
    # 计算正样本和负样本之间的欧氏距离
    dist = torch.cdist(z_pos, z_neg)
    # 使用温度参数缩放距离
    scaled_dist = dist / temperature
    # 最小化距离（通过最大化负距离）
    loss = torch.mean(scaled_dist)
    return loss

def vae_loss(recon_x, x, mu, log_var):
    """
    计算VAE的重构损失和KL散度损失
    """
    # 重构损失
    recon_loss = nn.MSELoss(reduction='mean')(recon_x, x)
    
    # KL散度损失
    kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
    
    return recon_loss + kl_loss

def train_vae(train_positive, train_negative, val_positive=None, val_negative=None,
              latent_dim=32, hidden_dims=[256, 128], batch_size=128, epochs=50,
              lr=1e-4, temperature=0.5, contrastive_weight=1.0, output_dir="vae_results"):
    """
    训练带有对比损失的VAE模型
    
    参数:
        contrastive_weight: 对比损失的权重，默认为1.0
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
    model = ContrastiveVAE(input_dim, latent_dim, hidden_dims, temperature)
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练循环
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0
        train_recon_loss = 0
        train_contrastive_loss = 0
        
        for pos_batch, neg_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            pos_batch = pos_batch.to(device)
            neg_batch = neg_batch.to(device)
            
            optimizer.zero_grad()
            
            # 前向传播
            recon_pos, mu_pos, log_var_pos = model(pos_batch)
            recon_neg, mu_neg, log_var_neg = model(neg_batch)
            
            # 计算损失
            vae_loss_pos = vae_loss(recon_pos, pos_batch, mu_pos, log_var_pos)
            vae_loss_neg = vae_loss(recon_neg, neg_batch, mu_neg, log_var_neg)
            vae_loss_total = vae_loss_pos + vae_loss_neg
            
            # 计算对比损失
            z_pos = model.get_latent(pos_batch)
            z_neg = model.get_latent(neg_batch)
            cont_loss = contrastive_loss(z_pos, z_neg, temperature)
            
            # 总损失
            loss = vae_loss_total + contrastive_weight * cont_loss
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_recon_loss += vae_loss_total.item()
            train_contrastive_loss += cont_loss.item()
        
        train_loss /= len(train_loader)
        train_recon_loss /= len(train_loader)
        train_contrastive_loss /= len(train_loader)
        
        # 验证阶段
        if val_positive is not None and val_negative is not None:
            model.eval()
            val_loss = 0
            val_recon_loss = 0
            val_contrastive_loss = 0
            
            with torch.no_grad():
                for pos_batch, neg_batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                    pos_batch = pos_batch.to(device)
                    neg_batch = neg_batch.to(device)
                    
                    recon_pos, mu_pos, log_var_pos = model(pos_batch)
                    recon_neg, mu_neg, log_var_neg = model(neg_batch)
                    
                    vae_loss_pos = vae_loss(recon_pos, pos_batch, mu_pos, log_var_pos)
                    vae_loss_neg = vae_loss(recon_neg, neg_batch, mu_neg, log_var_neg)
                    vae_loss_total = vae_loss_pos + vae_loss_neg
                    
                    z_pos = model.get_latent(pos_batch)
                    z_neg = model.get_latent(neg_batch)
                    cont_loss = contrastive_loss(z_pos, z_neg, temperature)
                    
                    loss = vae_loss_total + cont_loss
                    
                    val_loss += loss.item()
                    val_recon_loss += vae_loss_total.item()
                    val_contrastive_loss += cont_loss.item()
            
            val_loss /= len(val_loader)
            val_recon_loss /= len(val_loader)
            val_contrastive_loss /= len(val_loader)
            
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_loss:.4f} (Recon: {train_recon_loss:.4f}, Cont: {train_contrastive_loss:.4f}) - "
                  f"Val Loss: {val_loss:.4f} (Recon: {val_recon_loss:.4f}, Cont: {val_contrastive_loss:.4f})")
            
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
                  f"Train Loss: {train_loss:.4f} (Recon: {train_recon_loss:.4f}, Cont: {train_contrastive_loss:.4f})")
    
    return model

def main():
    parser = argparse.ArgumentParser(description='Train VAE with contrastive loss')
    parser.add_argument('--latent_dim', type=int, default=32, help='Latent dimension')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[512,256, 128], help='Hidden layer dimensions')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--temperature', type=float, default=0.5, help='Temperature for contrastive loss')
    parser.add_argument('--contrastive_weight', type=float, default=10.0, help='Weight for contrastive loss')
    parser.add_argument('--output_dir', type=str, default='/nobackup2/taoleitian/rm/vae_results/hh_rlhf/llama_sft_10k_single', help='Output directory')
    args = parser.parse_args()
    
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
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train_10k.npy")
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/test.npy")
    
    # 提取最后一层特征
    train_positive = train_features[:, 0, -1, :].astype(np.float32)
    train_negative = train_features[:, 1, -1, :].astype(np.float32)
    test_positive = test_features[:, 0, -1, :].astype(np.float32)
    test_negative = test_features[:, 1, -1, :].astype(np.float32)
    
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
        output_dir=output_dir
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
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    
    reconstructed_positive = []
    reconstructed_negative = []
    
    with torch.no_grad():
        for pos_batch, neg_batch in tqdm(train_loader, desc="重建训练集embedding"):
            pos_batch = pos_batch.to(device)
            neg_batch = neg_batch.to(device)
            
            # 重建正样本
            recon_pos, _, _ = model(pos_batch)
            reconstructed_positive.append(recon_pos.cpu().numpy())
            
            # 重建负样本
            recon_neg, _, _ = model(neg_batch)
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