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
    print(f"随机种子设置为 {seed} 以确保实验可重复性")

def generate_pos_neg_interpolation_samples(positives, negatives, alpha_thresholds=[0.1, 0.3, 0.7, 0.9]):
    """
    通过positive和negative插值生成样本，并根据alpha阈值分配标签
    
    参数:
        positives: positive样本的embedding，形状为[n_samples, dim]
        negatives: negative样本的embedding，形状为[n_samples, dim]
        alpha_thresholds: alpha阈值列表，用于控制插值程度和标签分配
                         [low_pos, high_pos, low_neg, high_neg]
                         
    返回:
        all_samples: 所有生成样本（原始+插值）
        all_labels: 所有样本的标签（1表示positive，0表示negative）
    """
    assert len(positives) == len(negatives), "所有输入的样本数量必须相同"
    assert len(alpha_thresholds) == 4, "alpha阈值必须包含4个值: [low_pos, high_pos, low_neg, high_neg]"
    
    low_pos, high_pos, low_neg, high_neg = alpha_thresholds
    
    all_samples = []
    all_labels = []
    
    # 首先添加原始样本
    all_samples.extend(positives)
    all_labels.extend([1] * len(positives))  # 原始positive样本标签为1
    
    all_samples.extend(negatives)
    all_labels.extend([0] * len(negatives))  # 原始negative样本标签为0
    
    # 对每个样本对生成插值
    print("生成positive-negative插值样本...")
    for i in tqdm(range(len(positives))):
        base_positive = positives[i]
        base_negative = negatives[i]
        
        # 生成正样本插值 (接近positive的插值)
        alphas_pos = np.linspace(low_pos, high_pos, num=5)
        for alpha in alphas_pos:
            # 插值公式: alpha * positive + (1 - alpha) * negative
            # alpha接近1时，更接近positive
            interp_sample = alpha * base_positive + (1 - alpha) * base_negative
            all_samples.append(interp_sample)
            all_labels.append(1)  # 标记为正样本
        
        # 生成负样本插值 (接近negative的插值)
        alphas_neg = np.linspace(low_neg, high_neg, num=5)
        for alpha in alphas_neg:
            # 插值公式: (1 - alpha) * positive + alpha * negative
            # alpha接近1时，更接近negative
            interp_sample = (1 - alpha) * base_positive + alpha * base_negative
            all_samples.append(interp_sample)
            all_labels.append(0)  # 标记为负样本
    
    return np.array(all_samples), np.array(all_labels)

class RewardDataset(Dataset):
    """奖励模型数据集"""
    def __init__(self, features, labels):
        if isinstance(features, np.ndarray):
            self.features = features.astype(np.float32)
        else:
            self.features = features
            
        if isinstance(labels, np.ndarray):
            self.labels = labels.astype(np.float32)
        else:
            self.labels = labels
        
        assert len(features) == len(labels)
        self.indices = list(range(len(features)))
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        index = self.indices[idx]
        feature = self.features[index]
        label = self.labels[index]
        
        if isinstance(feature, np.ndarray):
            feature = torch.tensor(feature, dtype=torch.float32)
        if isinstance(label, (np.ndarray, np.integer, np.floating)):
            label = torch.tensor(label, dtype=torch.float32)
            
        return feature, label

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

def train_reward_model(train_features, train_labels, val_features=None, val_labels=None, 
                      batch_size=64, epochs=50, lr=1e-4, hidden_dim=256, dropout_rate=0.2, 
                      early_stopping_patience=5, output_dir="reward_model_results"):
    """训练奖励模型"""
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    assert val_features is not None and val_labels is not None, "必须提供验证数据"
    
    # 创建数据加载器
    train_dataset = RewardDataset(train_features, train_labels)
    val_dataset = RewardDataset(val_features, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 创建模型
    input_dim = train_features.shape[1]
    model = RewardModel(input_dim, hidden_dim, dropout_rate)
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    
    # 训练循环
    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0
        
        for features, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            features = features.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # 验证阶段
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for features, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                features = features.to(device)
                labels = labels.to(device)
                
                outputs = model(features)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * features.size(0)
                
                predictions = (torch.sigmoid(outputs) > 0.5).float()
                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)
                
                all_preds.extend(torch.sigmoid(outputs).cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_loss /= val_total
        val_accuracy = val_correct / val_total
        
        # 计算AUC
        val_auc = roc_auc_score(all_labels, all_preds)
        
        print(f"Epoch {epoch+1}/{epochs} - "
              f"Train Loss: {train_loss:.4f}, "
              f"Val Loss: {val_loss:.4f}, "
              f"Val Accuracy: {val_accuracy:.4f}, "
              f"Val AUC: {val_auc:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_accuracy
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
    
    return model, best_val_acc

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
                logit = model(torch.FloatTensor(feature).unsqueeze(0).to(device)).item()
                reward = torch.sigmoid(torch.tensor(logit)).item()  # 将logit转换为概率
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
    for i in range(n_samples):
        sample_rewards = all_predicted_rewards[i]
        min_reward = np.min(sample_rewards)
        max_reward = np.max(sample_rewards)
        if max_reward != min_reward:
            normalized_rewards[i] = (sample_rewards - min_reward) / (max_reward - min_reward)
        else:
            normalized_rewards[i] = np.zeros_like(sample_rewards)
    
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
    
    return results

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='Positive-Negative Interpolation MLP Evaluation')
    parser.add_argument('--seed', type=int, default=20, help='Random seed')
    parser.add_argument('--train_size', type=int, default=100, help='Number of training samples to use')
    parser.add_argument('--alpha_thresholds', type=float, nargs='+', default=[0.1, 0.3, 0.7, 0.9], 
                        help='Alpha thresholds for interpolation [low_pos, high_pos, low_neg, high_neg]')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden layer dimension')
    parser.add_argument('--dropout_rate', type=float, default=0., help='Dropout rate')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--epochs', type=int, default=50, help='Maximum number of training epochs')
    parser.add_argument('--output_dir', type=str, default=None, help='Custom output directory name')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建输出目录
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = f"pos_neg_interpolation_mlp_results_seed{args.seed}_size{args.train_size}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存实验配置
    with open(f'{output_dir}/experiment_config.txt', 'w') as f:
        f.write("实验配置\n")
        f.write("=" * 50 + "\n\n")
        for arg in vars(args):
            f.write(f"{arg}: {getattr(args, arg)}\n")
    
    # 加载特征文件
    print("加载特征文件...")
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train.npy")
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/test.npy")
    
    # 提取最后一层特征
    train_positive = train_features[:, 0, -1, :].astype(np.float32)
    train_negative = train_features[:, 1, -1, :].astype(np.float32)
    test_positive = test_features[:, 0, -1, :].astype(np.float32)
    test_negative = test_features[:, 1, -1, :].astype(np.float32)
    
    # 构造原始验证数据集
    val_features = np.vstack([test_positive, test_negative])
    val_labels = np.concatenate([np.ones(len(test_positive)), np.zeros(len(test_negative))])
    
    # 如果指定了train_size，随机选择相应数量的样本
    if args.train_size is not None and args.train_size < len(train_positive):
        indices = np.random.choice(len(train_positive), args.train_size, replace=False)
        train_positive = train_positive[indices]
        train_negative = train_negative[indices]
        print(f"随机选择了 {args.train_size} 个训练样本")
    
    # 首先训练基线模型（不使用插值）
    print("\n训练基线模型（不使用插值）...")
    baseline_features = np.vstack([train_positive, train_negative])
    baseline_labels = np.concatenate([np.ones(len(train_positive)), np.zeros(len(train_negative))])
    
    baseline_model, baseline_val_acc = train_reward_model(
        baseline_features,
        baseline_labels,
        val_features=val_features,
        val_labels=val_labels,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout_rate=args.dropout_rate,
        early_stopping_patience=args.patience,
        output_dir=os.path.join(output_dir, "baseline_model")
    )
    
    # 生成插值样本
    print("\n生成插值样本...")
    all_features, all_labels = generate_pos_neg_interpolation_samples(
        train_positive,
        train_negative,
        alpha_thresholds=args.alpha_thresholds
    )
    
    print(f"原始样本数量: {len(train_positive) + len(train_negative)}")
    print(f"生成后的总样本数量: {len(all_features)}")
    
    # 训练使用插值数据的模型
    print("\n训练插值模型...")
    interpolation_model, interpolation_val_acc = train_reward_model(
        all_features,
        all_labels,
        val_features=val_features,
        val_labels=val_labels,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout_rate=args.dropout_rate,
        early_stopping_patience=args.patience,
        output_dir=os.path.join(output_dir, "interpolation_model")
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
    
    # 对基线模型进行best-of-n评估
    print("\n对基线模型进行Best-of-N评估...")
    baseline_best_of_n_results = evaluate_best_of_n(
        baseline_model,
        multi_response_features_last_layer,
        golden_rewards=multi_response_rewards,
        output_dir=os.path.join(output_dir, "baseline_model", "best_of_n")
    )
    
    # 对插值模型进行best-of-n评估
    print("\n对插值模型进行Best-of-N评估...")
    interpolation_best_of_n_results = evaluate_best_of_n(
        interpolation_model,
        multi_response_features_last_layer,
        golden_rewards=multi_response_rewards,
        output_dir=os.path.join(output_dir, "interpolation_model", "best_of_n")
    )
    
    # 保存最终结果
    with open(f'{output_dir}/final_results.txt', 'w') as f:
        f.write("最终结果\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"原始训练样本数量: {len(train_positive) + len(train_negative)}\n")
        f.write(f"生成后的总样本数量: {len(all_features)}\n\n")
        
        f.write("基线模型（不使用插值）:\n")
        f.write(f"验证准确率: {baseline_val_acc:.4f}\n")
        f.write(f"平均Golden Reward: {baseline_best_of_n_results['mean_golden_reward']:.4f}\n")
        f.write(f"Pearson相关系数: {baseline_best_of_n_results['pearson_correlation']:.4f}\n")
        f.write(f"Spearman相关系数: {baseline_best_of_n_results['spearman_correlation']:.4f}\n\n")
        
        f.write("插值模型:\n")
        f.write(f"验证准确率: {interpolation_val_acc:.4f}\n")
        f.write(f"平均Golden Reward: {interpolation_best_of_n_results['mean_golden_reward']:.4f}\n")
        f.write(f"Pearson相关系数: {interpolation_best_of_n_results['pearson_correlation']:.4f}\n")
        f.write(f"Spearman相关系数: {interpolation_best_of_n_results['spearman_correlation']:.4f}\n")
    
    # 绘制对比图
    plt.figure(figsize=(15, 5))
    
    # 绘制Golden Reward分布对比
    plt.subplot(1, 2, 1)
    plt.hist(baseline_best_of_n_results['selected_golden_rewards'], bins=30, alpha=0.5, label='Baseline')
    plt.hist(interpolation_best_of_n_results['selected_golden_rewards'], bins=30, alpha=0.5, label='Interpolation')
    plt.xlabel('Golden Reward')
    plt.ylabel('Frequency')
    plt.title('Selected Golden Rewards Distribution')
    plt.legend()
    
    # 绘制相关系数对比
    plt.subplot(1, 2, 2)
    models = ['Baseline', 'Interpolation']
    pearson_corrs = [baseline_best_of_n_results['pearson_correlation'], 
                     interpolation_best_of_n_results['pearson_correlation']]
    spearman_corrs = [baseline_best_of_n_results['spearman_correlation'],
                      interpolation_best_of_n_results['spearman_correlation']]
    
    x = np.arange(len(models))
    width = 0.35
    
    plt.bar(x - width/2, pearson_corrs, width, label='Pearson')
    plt.bar(x + width/2, spearman_corrs, width, label='Spearman')
    plt.xticks(x, models)
    plt.ylabel('Correlation')
    plt.title('Correlation Coefficients Comparison')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n所有结果已保存到 {output_dir}")

if __name__ == "__main__":
    main() 