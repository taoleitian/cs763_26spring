import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from train_vae_dual import SharedVAE, vae_loss, EmbeddingDataset
import argparse
import random # Added for seed setting consistency

def set_seed(seed):
    """设置随机种子以确保结果可重复"""
    random.seed(seed) # Added for consistency
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# --- Copied from train_vae_dual.py ---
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
# --- End copied functions ---


def train_vae_with_n_samples(train_positive, train_negative, test_positive, test_negative, n_samples,
                           latent_dim=32, hidden_dims=[256, 128],
                           batch_size=128, epochs=50, lr=1e-4, kl_weight=1.0, temperature=0.5,
                           contrastive_weight=1.0): # Added contrastive_weight
    """
    使用指定数量的样本训练SharedVAE（包含对比损失），并在测试集上评估最终损失
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 随机选择n_samples个训练样本
    indices = np.random.choice(len(train_positive), n_samples, replace=False)
    selected_positive = train_positive[indices]
    selected_negative = train_negative[indices]

    # 创建训练数据集和数据加载器
    train_dataset = EmbeddingDataset(selected_positive, selected_negative)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 创建测试数据集和数据加载器
    test_dataset = EmbeddingDataset(test_positive, test_negative)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False) # 测试集不需要 shuffle

    # 初始化模型
    input_dim = train_positive.shape[-1]
    # Pass temperature to SharedVAE constructor
    model = SharedVAE(input_dim, latent_dim, hidden_dims, temperature)
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)

    # 训练循环
    for epoch in range(epochs):
        # Simple contrastive weight warmup
        if epoch < 2:
             current_contrastive_weight = contrastive_weight * (epoch + 1) / 2
        else:
            current_contrastive_weight = contrastive_weight

        model.train()
        for batch_pos, batch_neg in train_dataloader:
            batch_pos = batch_pos.to(device)
            batch_neg = batch_neg.to(device)

            optimizer.zero_grad()

            # 前向传播
            (recon_pos, mu_pos, log_var_pos), (recon_neg, mu_neg, log_var_neg) = model(batch_pos, batch_neg)

            # 计算VAE损失
            recon_loss_pos, kl_loss_pos, _ = vae_loss(recon_pos, batch_pos, mu_pos, log_var_pos, kl_weight)
            recon_loss_neg, kl_loss_neg, _ = vae_loss(recon_neg, batch_neg, mu_neg, log_var_neg, kl_weight)

            # 计算对比损失
            # Get latent representations (using mu for stability, as in train_vae_dual)
            z_pos, z_neg = model.get_latent(batch_pos, batch_neg)
            cont_loss = contrastive_loss(z_pos, z_neg, temperature)

            # 总损失
            loss = (recon_loss_pos + recon_loss_neg +
                    kl_weight * (kl_loss_pos + kl_loss_neg) +
                    current_contrastive_weight * cont_loss)

            loss.backward()
            optimizer.step()

    # 在测试集上计算最终的损失
    model.eval()
    total_recon_loss_sum = 0 # Accumulate sum over samples
    total_kl_loss_sum = 0    # Accumulate sum over samples
    total_contrastive_loss_sum = 0 # Accumulate sum over samples
    n_test_samples = 0 # Get total number of test samples dynamically

    with torch.no_grad():
        # 修改：使用 test_dataloader 进行评估
        for batch_pos, batch_neg in test_dataloader:
            batch_pos = batch_pos.to(device)
            batch_neg = batch_neg.to(device)
            current_batch_size = len(batch_pos) # Get current batch size
            n_test_samples += current_batch_size # Accumulate total samples

            (recon_pos, mu_pos, log_var_pos), (recon_neg, mu_neg, log_var_neg) = model(batch_pos, batch_neg)

            # vae_loss returns MEAN loss for the batch
            recon_loss_pos_mean, kl_loss_pos_mean, _ = vae_loss(recon_pos, batch_pos, mu_pos, log_var_pos, kl_weight)
            recon_loss_neg_mean, kl_loss_neg_mean, _ = vae_loss(recon_neg, batch_neg, mu_neg, log_var_neg, kl_weight)

            # 计算对比损失 (on test set) - returns a SINGLE value for the batch
            z_pos, z_neg = model.get_latent(batch_pos, batch_neg)
            cont_loss_batch_val = contrastive_loss(z_pos, z_neg, temperature)

            # Accumulate the SUM over samples in the batch
            total_recon_loss_sum += (recon_loss_pos_mean + recon_loss_neg_mean).item() * current_batch_size
            total_kl_loss_sum += (kl_loss_pos_mean + kl_loss_neg_mean).item() * current_batch_size
            # Accumulate contrastive loss (original logic was already scaling by batch size)
            total_contrastive_loss_sum += cont_loss_batch_val.item() * current_batch_size

    # 修改：使用 test set 的样本数量计算平均损失 (per sample)
    # Avoid division by zero if test set is empty
    if n_test_samples > 0:
        avg_recon_loss_per_sample = total_recon_loss_sum / n_test_samples
        avg_kl_loss_per_sample = total_kl_loss_sum / n_test_samples
        avg_contrastive_loss_per_sample = total_contrastive_loss_sum / n_test_samples # Calculate average contrastive loss per sample
    else:
        avg_recon_loss_per_sample = 0
        avg_kl_loss_per_sample = 0
        avg_contrastive_loss_per_sample = 0

    # 计算总损失 (per sample, including contrastive)
    # Use the final contrastive_weight (not warmed-up version for evaluation)
    avg_total_loss_per_sample = avg_recon_loss_per_sample + kl_weight * avg_kl_loss_per_sample + contrastive_weight * avg_contrastive_loss_per_sample

    return avg_total_loss_per_sample # 返回每个样本的平均总损失

def main():
    parser = argparse.ArgumentParser(description='Verify N^{-p} relationship in SharedVAE training with Contrastive Loss') # Updated description
    parser.add_argument('--train_features_path', type=str, default='/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/train_100k.npy', help='Path to training features file')
    parser.add_argument('--test_features_path', type=str, default='/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/test.npy', help='Path to training features file')
    parser.add_argument('--output_dir', type=str, default='n_power_results_contrastive', help='Output directory') # Updated default
    parser.add_argument('--latent_dim', type=int, default=16, help='Latent dimension')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[64], help='Hidden layer dimensions')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--kl_weight', type=float, default=1.0, help='Weight for KL divergence loss')
    parser.add_argument('--temperature', type=float, default=1.0, help='Temperature for contrastive learning')
    parser.add_argument('--contrastive_weight', type=float, default=0.00, help='Weight for contrastive loss') # Added argument
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 加载训练特征文件
    print("Loading training features...")
    train_features = np.load(args.train_features_path)
    train_positive = train_features[:, 0, -1, :].astype(np.float32)
    train_negative = train_features[:, 1, -1, :].astype(np.float32)

    # 加载测试特征文件
    print("Loading testing features...")
    test_features = np.load(args.test_features_path)
    test_positive = test_features[:, 0, -1, :].astype(np.float32)
    test_negative = test_features[:, 1, -1, :].astype(np.float32)

    # 定义不同的样本数量
    # Remove duplicate 1000 and sort the list
    n_samples_list = sorted(list(set([100, 1000, 500, 1000, 2000, 5000, 7000, 10000]))) # Adjusted sample list
    n_runs = 2  # 每个样本数量运行多次以获取更稳定的结果

    # 存储结果
    results = {
        'n_samples': [],
        'total_loss': [], # 修改：存储总损失
        'total_loss_std': [] # 修改：存储总损失的标准差
    }

    # 对每个样本数量进行多次实验
    for n_samples in n_samples_list:
        print(f"Training with {n_samples} samples...")
        total_losses = [] # 修改：存储每次运行的总损失

        for run in range(n_runs):
            print(f"Run {run+1}/{n_runs}")
            # 修改：接收总损失
            total_loss = train_vae_with_n_samples(
                train_positive, train_negative,
                test_positive, test_negative, # 传递测试集数据
                n_samples,
                latent_dim=args.latent_dim,
                hidden_dims=args.hidden_dims,
                batch_size=args.batch_size,
                epochs=args.epochs,
                lr=args.lr,
                kl_weight=args.kl_weight,
                temperature=args.temperature,
                contrastive_weight=args.contrastive_weight # Pass contrastive weight
            )
            print(f"  Run {run+1} Total Loss: {total_loss:.4f}") # Existing print statement
            total_losses.append(total_loss) # 修改：存储总损失

        # 计算平均值和标准差
        results['n_samples'].append(n_samples)
        results['total_loss'].append(np.mean(total_losses)) # 修改：存储总损失均值
        results['total_loss_std'].append(np.std(total_losses)) # 修改：存储总损失标准差

    # 绘制结果
    plt.figure(figsize=(8, 6)) # 修改：调整图形大小为单个图

    # 修改：绘制总损失 (现在是每个样本的平均损失)
    plt.errorbar(results['n_samples'], results['total_loss'],
                yerr=results['total_loss_std'], fmt='o-', capsize=5)
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Number of samples (N)')
    plt.ylabel('Avg Total Loss per Sample (VAE + Contrastive)') # 修改：Y轴标签
    plt.title('Avg Loss per Sample (on Test Set) vs N') # 修改：标题

    plt.tight_layout()
    # Updated filename to reflect contrastive loss
    plt.savefig(os.path.join(args.output_dir, 'total_loss_contrastive_n_power.png'))

    # 保存结果
    np.save(os.path.join(args.output_dir, 'results_contrastive.npy'), results) # Updated filename

    # 计算p值
    # Filter out potential NaN/inf values if loss becomes very small or N=1 problematic
    valid_indices = ~np.isnan(results['total_loss']) & ~np.isinf(results['total_loss']) & (np.array(results['total_loss']) > 0)
    if len(results['n_samples']) > 1 and np.sum(valid_indices) > 1:
        log_n = np.log(np.array(results['n_samples'])[valid_indices])
        log_total_loss = np.log(np.array(results['total_loss'])[valid_indices]) # 修改：使用总损失计算p值

        # Get both the slope and intercept
        poly_coeffs = np.polyfit(log_n, log_total_loss, 1)
        slope = poly_coeffs[0]
        intercept = poly_coeffs[1]
        p_total = -slope  # 修改：计算总损失的p值

        print(f"\nEstimated p value for average total loss per sample (evaluated on test set):") # 修改：输出信息
        print(f"Avg Total Loss (VAE + Contrastive): p = {p_total:.4f}") # 修改：输出信息
        print(f"Linear coefficients: slope = {slope:.4f}, intercept = {intercept:.4f}")
        print(f"The fitted equation is: log(Loss) = {slope:.4f} * log(N) + {intercept:.4f}")
        print(f"Or equivalently: Loss = {np.exp(intercept):.4e} * N^{slope:.4f}")

        # 保存p值
        with open(os.path.join(args.output_dir, 'p_values_contrastive.txt'), 'w') as f: # Updated filename
            f.write(f"Avg Total Loss per Sample (VAE + Contrastive, evaluated on test set): p = {p_total:.4f}\n") # 修改：保存总损失的p值 (测试集评估)
            f.write(f"Linear coefficients: slope = {slope:.4f}, intercept = {intercept:.4f}\n")
            f.write(f"The fitted equation is: log(Loss) = {slope:.4f} * log(N) + {intercept:.4f}\n")
            f.write(f"Or equivalently: Loss = {np.exp(intercept):.4e} * N^{slope:.4f}\n")
    else:
        print("\nCould not calculate p-value due to insufficient valid data points.")


if __name__ == "__main__":
    main() 