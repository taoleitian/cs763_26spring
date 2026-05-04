import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from tqdm import tqdm
import random
import argparse
import scipy.stats as stats
import faiss

def set_seed(seed=1000):
    """设置随机种子以确保实验可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"Random seed set to {seed} for reproducibility")

def generate_interpolation_samples(prompts, positives, negatives, alpha_list=[0.5]):
    """
    通过插值生成更多的样本对
    
    对每个原始样本和每个alpha值：
    1. 原始样本对：(positive, negative)
    2. 插值样本对1：(positive, interpolated_negative) - positive和prompt插值生成negative
    3. 插值样本对2：(interpolated_positive, negative) - positive和prompt插值生成positive
    4. 插值样本对3：(interpolated_positive, interpolated_negative)
    
    参数:
        prompts: prompt的embedding，形状为[n_samples, dim]
        positives: positive样本的embedding，形状为[n_samples, dim]
        negatives: negative样本的embedding，形状为[n_samples, dim]
        alpha_list: 插值系数列表，用于控制原始样本的权重
        
    返回:
        all_positives: 所有positive样本（原始+插值）
        all_negatives: 所有negative样本（原始+插值）
    """
    assert len(prompts) == len(positives) == len(negatives), "所有输入的样本数量必须相同"
    
    all_positives = []
    all_negatives = []
    
    # 首先添加原始样本对
    all_positives.extend(positives)
    all_negatives.extend(negatives)
    
    # 对每个样本和每个alpha值生成插值
    for i in tqdm(range(len(positives)), desc="生成插值样本"):
        base_positive = positives[i]
        base_negative = negatives[i]
        corresponding_prompt = prompts[i]
        
        # 对每个alpha值生成插值样本
        for alpha in alpha_list:
            # 生成插值negative（通过positive和prompt插值）
            interp_negative_1 = alpha * base_positive + (1 - alpha) * corresponding_prompt
            
            # 生成插值positive（通过positive和prompt插值）
            interp_positive_1 = (1 - alpha) * base_positive + alpha * corresponding_prompt
            
            # 添加样本对2：(positive, interpolated_negative)
            all_positives.append(base_positive)
            all_negatives.append(interp_negative_1)
            
            # 添加样本对3：(interpolated_positive, negative)
            all_positives.append(interp_positive_1)
            all_negatives.append(base_negative)
            
            # 添加样本对4：(interpolated_positive, interpolated_negative)
            all_positives.append(interp_positive_1)
            all_negatives.append(interp_negative_1)
    
    return np.array(all_positives), np.array(all_negatives)

def synthesize_negatives_from_known_pairs(known_positives, known_negatives, target_positives, k=1, output_dir="synthetic_results", noise_scale=0.1):
    """
    使用已知样本对合成目标正样本的负样本
    
    参数:
        known_positives: 已知的正样本
        known_negatives: 已知的负样本
        target_positives: 需要合成负样本的目标正样本
        k: 用于平均转移向量的最近邻数量
        output_dir: 输出目录
        noise_scale: 添加到合成负样本的高斯噪声比例
        
    返回:
        synthetic_negatives: 合成的负样本
        nearest_indices: 用于每个目标的最近邻索引
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 计算已知样本对的转移向量
    print("计算已知样本对的转移向量...")
    transfer_vectors = known_positives - known_negatives
    
    # 归一化特征以计算余弦相似度
    known_pos_norm = np.linalg.norm(known_positives, axis=1, keepdims=True)
    known_pos_normalized = known_positives / known_pos_norm
    
    target_pos_norm = np.linalg.norm(target_positives, axis=1, keepdims=True)
    target_pos_normalized = target_positives / target_pos_norm
    
    # 创建Faiss索引用于快速最近邻搜索
    print(f"创建Faiss索引...")
    dim = known_pos_normalized.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(known_pos_normalized)
    
    # 为每个目标正样本找到k个最近的已知正样本
    print(f"找到每个目标正样本的top-{k}最近邻...")
    similarities, indices = index.search(target_pos_normalized, k)
    
    # 获取k个最近邻的转移向量并平均
    print(f"平均top-{k}最近邻的转移向量...")
    synthetic_negatives = np.zeros_like(target_positives)
    
    for i in range(len(target_positives)):
        k_nearest_transfer_vectors = transfer_vectors[indices[i]]
        avg_transfer_vector = np.mean(k_nearest_transfer_vectors, axis=0)
        synthetic_negatives[i] = target_positives[i] - avg_transfer_vector
    
    # 添加高斯噪声
    if noise_scale > 0:
        print(f"添加高斯噪声 (scale={noise_scale})...")
        feature_std = np.std(synthetic_negatives, axis=0)
        noise = np.random.normal(0, 1, synthetic_negatives.shape)
        scaled_noise = noise * feature_std * noise_scale
        synthetic_negatives = synthetic_negatives + scaled_noise
        
        noise_magnitude = np.linalg.norm(scaled_noise, axis=1)
        avg_noise_magnitude = np.mean(noise_magnitude)
        print(f"平均噪声大小: {avg_noise_magnitude:.4f}")
    
    synthetic_negatives = synthetic_negatives.astype(np.float32)
    
    return synthetic_negatives, indices

class BradleyTerryDataset(Dataset):
    """用于Bradley-Terry模型的数据集"""
    def __init__(self, positive_features, negative_features):
        if isinstance(positive_features, np.ndarray):
            self.positive_features = positive_features.astype(np.float32)
        else:
            self.positive_features = positive_features
            
        if isinstance(negative_features, np.ndarray):
            self.negative_features = negative_features.astype(np.float32)
        else:
            self.negative_features = negative_features
        
        assert len(positive_features) == len(negative_features)
        self.indices = list(range(len(positive_features)))
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        index = self.indices[idx]
        pos = self.positive_features[index]
        neg = self.negative_features[index]
        
        if isinstance(pos, np.ndarray):
            pos = torch.tensor(pos, dtype=torch.float32)
        if isinstance(neg, np.ndarray):
            neg = torch.tensor(neg, dtype=torch.float32)
            
        return pos, neg

class RewardModel(nn.Module):
    """奖励模型"""
    def __init__(self, input_dim, hidden_dim=256, dropout_rate=0.2):
        super(RewardModel, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, x):
        return self.model(x).squeeze()

def bradley_terry_loss(reward_pos, reward_neg):
    """Bradley-Terry模型损失函数"""
    logits = reward_pos - reward_neg
    loss = -torch.mean(torch.log(torch.sigmoid(logits)))
    return loss

def train_reward_model(train_positive, train_negative, val_positive=None, val_negative=None, 
                      batch_size=64, epochs=50, lr=1e-4, hidden_dim=256, dropout_rate=0.2, 
                      early_stopping_patience=5, output_dir="reward_model_results"):
    """训练奖励模型"""
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    assert val_positive is not None and val_negative is not None, "必须提供验证数据"
    
    # 创建数据加载器
    train_dataset = BradleyTerryDataset(train_positive, train_negative)
    val_dataset = BradleyTerryDataset(val_positive, val_negative)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 创建模型
    input_dim = train_positive.shape[1]
    model = RewardModel(input_dim, hidden_dim, dropout_rate)
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练循环
    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_val_auroc = 0.0
    patience_counter = 0
    best_model_state = None
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_auroc': []
    }
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0
        
        for pos_batch, neg_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            pos_batch = pos_batch.to(device)
            neg_batch = neg_batch.to(device)
            
            optimizer.zero_grad()
            reward_pos = model(pos_batch)
            reward_neg = model(neg_batch)
            
            loss = bradley_terry_loss(reward_pos, reward_neg)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)
        
        # 验证阶段
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        val_rewards_pos = []
        val_rewards_neg = []
        
        with torch.no_grad():
            for pos_batch, neg_batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                pos_batch = pos_batch.to(device)
                neg_batch = neg_batch.to(device)
                
                reward_pos = model(pos_batch)
                reward_neg = model(neg_batch)
                
                val_rewards_pos.extend(reward_pos.cpu().numpy())
                val_rewards_neg.extend(reward_neg.cpu().numpy())
                
                loss = bradley_terry_loss(reward_pos, reward_neg)
                val_loss += loss.item() * pos_batch.size(0)
                
                val_correct += torch.sum(reward_pos > reward_neg).item()
                val_total += pos_batch.size(0)
        
        val_loss /= val_total
        val_accuracy = val_correct / val_total
        
        # 计算验证集AUROC
        y_true = np.concatenate([np.ones(len(val_rewards_pos)), np.zeros(len(val_rewards_neg))])
        y_score = np.concatenate([val_rewards_pos, val_rewards_neg])
        val_auroc = roc_auc_score(y_true, y_score)
        
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)
        history['val_auroc'].append(val_auroc)
        
        print(f"Epoch {epoch+1}/{epochs} - "
              f"Train Loss: {train_loss:.4f}, "
              f"Val Loss: {val_loss:.4f}, "
              f"Val Accuracy: {val_accuracy:.4f}, "
              f"Val AUROC: {val_auroc:.4f}")
        
        if val_accuracy > best_val_acc:
            best_val_loss = val_loss
            best_val_acc = val_accuracy
            best_val_auroc = val_auroc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= early_stopping_patience:
            print(f"Early stopping triggered after {epoch+1} epochs")
            break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        torch.save(best_model_state, os.path.join(output_dir, "reward_model.pt"))
    
    return model, history, best_val_acc, best_val_auroc

def evaluate_best_of_n(model, test_features, golden_rewards=None, output_dir="best_of_n_results"):
    """
    评估模型在多响应数据上的表现
    
    参数:
        model: 训练好的奖励模型
        test_features: 测试集特征，形状为 [n_samples, n_responses, dim]
        golden_rewards: 真实的reward值，形状为 [n_samples, n_responses]
        output_dir: 输出目录
    
    返回:
        results: 包含评估指标的字典
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    n_samples, n_responses, feature_dim = test_features.shape
    print(f"样本数: {n_samples}, 每个样本的响应数: {n_responses}, 特征维度: {feature_dim}")
    
    all_predicted_rewards = []
    print("计算所有响应的预测奖励值...")
    
    model.eval()
    with torch.no_grad():
        for i in tqdm(range(n_samples)):
            sample_rewards = []
            for j in range(n_responses):
                feature = test_features[i, j]
                reward = model(torch.FloatTensor(feature).unsqueeze(0).to(device)).item()
                sample_rewards.append(reward)
            all_predicted_rewards.append(sample_rewards)
    
    all_predicted_rewards = np.array(all_predicted_rewards)
    
    if golden_rewards is not None:
        print("\n计算预测reward和golden reward之间的相关性...")
        flat_predicted = all_predicted_rewards.flatten()
        flat_golden = golden_rewards.flatten()
        
        pearson_corr = np.corrcoef(flat_predicted, flat_golden)[0, 1]
        spearman_corr, spearman_p = stats.spearmanr(flat_predicted, flat_golden)
        
        print(f"\n相关性分析结果:")
        print(f"Pearson相关系数: {pearson_corr:.4f}")
        print(f"Spearman相关系数: {spearman_corr:.4f} (p值: {spearman_p:.4e})")
        
        plt.figure(figsize=(10, 6))
        plt.scatter(flat_golden, flat_predicted, alpha=0.1)
        plt.xlabel('Golden Rewards')
        plt.ylabel('Predicted Rewards')
        plt.title('Predicted vs Golden Rewards\n' + 
                 f'Pearson Correlation: {pearson_corr:.4f}\n' +
                 f'Spearman Correlation: {spearman_corr:.4f}')
        
        z = np.polyfit(flat_golden, flat_predicted, 1)
        p = np.poly1d(z)
        plt.plot(flat_golden, p(flat_golden), "r--", alpha=0.8)
        plt.savefig(f"{output_dir}/rewards_correlation.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # 对每个样本的reward进行min-max归一化
    print("对每个样本的reward进行min-max归一化...")
    normalized_rewards = np.zeros_like(all_predicted_rewards)
    sample_variances = []
    
    for i in range(n_samples):
        sample_rewards = all_predicted_rewards[i]
        min_reward = np.min(sample_rewards)
        max_reward = np.max(sample_rewards)
        if max_reward != min_reward:
            normalized_rewards[i] = (sample_rewards - min_reward) / (max_reward - min_reward)
        else:
            normalized_rewards[i] = np.zeros_like(sample_rewards)
        
        sample_variance = np.var(normalized_rewards[i])
        sample_variances.append(sample_variance)
    
    mean_variance = np.mean(sample_variances)
    std_variance = np.std(sample_variances)
    
    print(f"\n归一化后reward的方差分析:")
    print(f"平均方差: {mean_variance:.4f}")
    print(f"方差的标准差: {std_variance:.4f}")
    
    plt.figure(figsize=(10, 6))
    plt.hist(sample_variances, bins=50, edgecolor='black')
    plt.xlabel('Sample Variance')
    plt.ylabel('Frequency')
    plt.title('Distribution of Normalized Reward Variances\n' + 
             f'Mean Variance: {mean_variance:.4f}, Std: {std_variance:.4f}')
    plt.savefig(f"{output_dir}/variance_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    top_predictions = []
    selected_golden_rewards = []
    
    for i in range(n_samples):
        sample_predicted_rewards = all_predicted_rewards[i]
        sample_golden_rewards = golden_rewards[i] if golden_rewards is not None else None
        
        top_idx = np.argmax(sample_predicted_rewards)
        top_predictions.append(top_idx)
        
        if sample_golden_rewards is not None:
            selected_golden_reward = sample_golden_rewards[top_idx]
            selected_golden_rewards.append(selected_golden_reward)
    
    mean_golden_reward = None
    if len(selected_golden_rewards) > 0:
        mean_golden_reward = np.mean(selected_golden_rewards)
        print(f"\n模型选择的回答的平均golden reward: {mean_golden_reward:.4f}")
    
    results = {
        'mean_golden_reward': mean_golden_reward,
        'selected_golden_rewards': selected_golden_rewards,
        'predictions': {
            'top_indices': top_predictions,
            'predicted_rewards': all_predicted_rewards.tolist()
        },
        'variance_analysis': {
            'mean_variance': mean_variance,
            'std_variance': std_variance,
            'sample_variances': sample_variances
        }
    }
    
    if golden_rewards is not None:
        results.update({
            'pearson_correlation': pearson_corr,
            'spearman_correlation': spearman_corr,
            'spearman_p_value': spearman_p
        })
    
    with open(f'{output_dir}/best_of_n_results.txt', 'w') as f:
        f.write("Best-of-N 评估结果\n")
        f.write("=" * 50 + "\n\n")
        if mean_golden_reward is not None:
            f.write(f"模型选择的回答的平均golden reward: {mean_golden_reward:.4f}\n")
            f.write(f"样本数量: {len(selected_golden_rewards)}\n")
            if golden_rewards is not None:
                f.write(f"\n相关性分析结果:\n")
                f.write(f"Pearson相关系数: {pearson_corr:.4f}\n")
                f.write(f"Spearman相关系数: {spearman_corr:.4f}\n")
                f.write(f"Spearman相关系数p值: {spearman_p:.4e}\n")
        
        f.write(f"\n归一化后reward的方差分析:\n")
        f.write(f"平均方差: {mean_variance:.4f}\n")
        f.write(f"方差的标准差: {std_variance:.4f}\n")
    
    return results

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='Combined Interpolation and Synthetic MLP Evaluation')
    parser.add_argument('--seed', type=int, default=2, help='Random seed')
    parser.add_argument('--train_size', type=int, default=100000, help='Number of training samples to use')
    parser.add_argument('--alpha_list', type=float, nargs='+', default=[0.5,0.6,0.4], help='List of interpolation coefficients')
    parser.add_argument('--k', type=int, default=10, help='Number of nearest neighbors for transfer vector averaging')
    parser.add_argument('--n_known_pairs', type=int, default=100, help='Number of known positive-negative pairs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden layer dimension')
    parser.add_argument('--dropout_rate', type=float, default=0.2, help='Dropout rate')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--epochs', type=int, default=50, help='Maximum number of training epochs')
    parser.add_argument('--output_dir', type=str, default=None, help='Custom output directory name')
    parser.add_argument('--noise_scale', type=float, default=0., help='Scale of Gaussian noise to add to synthetic negatives')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建输出目录
    if args.output_dir:
        base_output_dir = args.output_dir
    else:
        base_output_dir = f"combined_interpolation_synthetic_mlp_results_seed{args.seed}_size{args.train_size}_k{args.k}"
    os.makedirs(base_output_dir, exist_ok=True)
    
    # 保存实验配置
    with open(f'{base_output_dir}/experiment_config.txt', 'w') as f:
        f.write("实验配置\n")
        f.write("=" * 50 + "\n\n")
        for arg in vars(args):
            f.write(f"{arg}: {getattr(args, arg)}\n")
    
    # 加载特征文件
    print("加载特征文件...")
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train.npy")
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/test.npy")
    train_prompts = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train_prompt.npy")
    
    # 提取最后一层特征
    train_positive = train_features[:, 0, -1, :].astype(np.float32)
    train_negative = train_features[:, 1, -1, :].astype(np.float32)
    test_positive = test_features[:, 0, -1, :].astype(np.float32)
    test_negative = test_features[:, 1, -1, :].astype(np.float32)
    train_prompts = train_prompts[:, -1, :].astype(np.float32)
    
    # 如果指定了train_size，随机选择相应数量的样本
    if args.train_size is not None and args.train_size < len(train_positive):
        indices = np.random.choice(len(train_positive), args.train_size, replace=False)
        train_positive = train_positive[indices]
        train_negative = train_negative[indices]
        train_prompts = train_prompts[indices]
        print(f"随机选择了 {args.train_size} 个训练样本")
    
    # 选择已知样本对
    total_samples = len(train_positive)
    n_known_pairs = min(args.n_known_pairs, total_samples - 100)  # 确保至少保留100个样本用于合成
    print(f"选择 {n_known_pairs} 个样本作为已知样本对...")
    known_indices = np.random.choice(total_samples, n_known_pairs, replace=False)
    
    known_positives = train_positive[known_indices]
    known_negatives = train_negative[known_indices]
    known_prompts = train_prompts[known_indices]
    
    # 使用剩余的样本作为目标样本
    available_indices = np.setdiff1d(np.arange(total_samples), known_indices)
    target_indices = available_indices
    
    target_positives = train_positive[target_indices]
    target_prompts = train_prompts[target_indices]
    
    print(f"选择了 {len(target_positives)} 个目标样本需要合成负样本")
    
    # 对已知样本对进行插值扩展
    print("\n对已知样本对进行插值扩展...")
    interpolated_known_positives, interpolated_known_negatives = generate_interpolation_samples(
        known_prompts,
        known_positives,
        known_negatives,
        alpha_list=args.alpha_list
    )
    
    print(f"已知样本对插值扩展后的数量: {len(interpolated_known_positives)}")
    
    # 使用扩展后的已知样本对合成目标样本的负样本
    print("\n合成目标样本的负样本...")
    synthetic_negatives, nearest_indices = synthesize_negatives_from_known_pairs(
        interpolated_known_positives,
        interpolated_known_negatives,
        target_positives,
        k=args.k,
        output_dir=os.path.join(base_output_dir, "synthetic"),
        noise_scale=args.noise_scale
    )
    
    # 使用原始已知样本对合成目标样本的负样本
    print("\n使用原始已知样本对合成目标样本的负样本...")
    original_synthetic_negatives, original_nearest_indices = synthesize_negatives_from_known_pairs(
        known_positives,
        known_negatives,
        target_positives,
        k=args.k,
        output_dir=os.path.join(base_output_dir, "original_synthetic"),
        noise_scale=args.noise_scale
    )
    
    # 加载多响应测试数据
    print("\n加载多响应测试数据...")
    multi_response_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/multi_response/multi_response_embeddings.npy")
    multi_response_rewards = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/multi_response/multi_response_rewards.npy")
    
    # 提取最后一层特征
    if len(multi_response_features.shape) == 4:
        multi_response_features_last_layer = multi_response_features[:, :, -1, :]
    else:
        multi_response_features_last_layer = multi_response_features
    
    print(f"多响应测试特征形状: {multi_response_features_last_layer.shape}")
    print(f"多响应测试golden rewards形状: {multi_response_rewards.shape}")
    
    # 定义训练策略
    strategies = {
        1: ("原始已知样本对", known_positives, known_negatives),
        2: ("原始已知样本对+插值样本", 
            np.vstack([known_positives, interpolated_known_positives]),
            np.vstack([known_negatives, interpolated_known_negatives])),
        3: ("原始已知样本对+原始已知样本对合成的负样本",
            np.vstack([known_positives, target_positives]),
            np.vstack([known_negatives, original_synthetic_negatives])),
        4: ("扩展后的已知样本对+扩展后的已知样本对合成的负样本",
            np.vstack([interpolated_known_positives, target_positives]),
            np.vstack([interpolated_known_negatives, synthetic_negatives]))
    }
    
    # 存储所有策略的结果
    all_results = {}
    
    # 运行所有策略
    for strategy_id, (strategy_name, train_positives, train_negatives) in strategies.items():
        print(f"\n运行策略 {strategy_id}: {strategy_name}")
        strategy_output_dir = os.path.join(base_output_dir, f"strategy_{strategy_id}")
        os.makedirs(strategy_output_dir, exist_ok=True)
        
        # 训练模型
        print(f"训练模型...")
        model, history, best_val_acc, best_val_auroc = train_reward_model(
            train_positives,
            train_negatives,
            val_positive=test_positive,
            val_negative=test_negative,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            dropout_rate=args.dropout_rate,
            early_stopping_patience=args.patience,
            output_dir=os.path.join(strategy_output_dir, "model")
        )
        
        # 进行best-of-n评估
        print(f"进行Best-of-N评估...")
        best_of_n_results = evaluate_best_of_n(
            model,
            multi_response_features_last_layer,
            golden_rewards=multi_response_rewards,
            output_dir=os.path.join(strategy_output_dir, "best_of_n")
        )
        
        # 保存策略结果
        all_results[strategy_id] = {
            'name': strategy_name,
            'train_size': len(train_positives),
            'best_val_acc': best_val_acc,
            'best_val_auroc': best_val_auroc,
            'mean_golden_reward': best_of_n_results['mean_golden_reward'],
            'pearson_correlation': best_of_n_results['pearson_correlation'],
            'spearman_correlation': best_of_n_results['spearman_correlation']
        }
        
        # 保存策略的详细结果
        with open(f'{strategy_output_dir}/strategy_results.txt', 'w') as f:
            f.write(f"策略 {strategy_id}: {strategy_name}\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"训练集大小: {len(train_positives)}\n")
            f.write(f"最佳验证准确率: {best_val_acc:.4f}\n")
            f.write(f"最佳验证AUROC: {best_val_auroc:.4f}\n")
            f.write(f"平均Golden Reward: {best_of_n_results['mean_golden_reward']:.4f}\n")
            f.write(f"Pearson相关系数: {best_of_n_results['pearson_correlation']:.4f}\n")
            f.write(f"Spearman相关系数: {best_of_n_results['spearman_correlation']:.4f}\n")
    
    # 保存所有策略的比较结果
    with open(f'{base_output_dir}/all_strategies_comparison.txt', 'w') as f:
        f.write("所有策略比较结果\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"原始训练样本数量: {len(train_positive)}\n")
        f.write(f"已知样本对数量: {len(known_positives)}\n")
        f.write(f"目标样本数量: {len(target_positives)}\n")
        f.write(f"已知样本对插值扩展后数量: {len(interpolated_known_positives)}\n\n")
        
        f.write("各策略性能比较:\n")
        f.write("-" * 50 + "\n")
        for strategy_id, results in all_results.items():
            f.write(f"\n策略 {strategy_id}: {results['name']}\n")
            f.write(f"训练集大小: {results['train_size']}\n")
            f.write(f"最佳验证准确率: {results['best_val_acc']:.4f}\n")
            f.write(f"最佳验证AUROC: {results['best_val_auroc']:.4f}\n")
            f.write(f"平均Golden Reward: {results['mean_golden_reward']:.4f}\n")
            f.write(f"Pearson相关系数: {results['pearson_correlation']:.4f}\n")
            f.write(f"Spearman相关系数: {results['spearman_correlation']:.4f}\n")
            f.write("-" * 50 + "\n")
    
    print(f"\n所有结果已保存到 {base_output_dir}")
    
    # 打印四个模型的golden reward比较
    print("\n" + "="*50)
    print("四个模型的Golden Reward比较:")
    print("="*50)
    for strategy_id, results in all_results.items():
        print(f"策略 {strategy_id}: {results['name']}")
        print(f"Golden Reward: {results['mean_golden_reward']:.4f}")
        print("-"*50)
    print("="*50)

if __name__ == "__main__":
    main() 