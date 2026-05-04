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
import faiss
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
    print(f"Random seed set to {seed} for reproducibility")

def interpolate_positive_negative(positives, negatives, alphas=[0.5, 0.7, 0.9]):
    """
    通过在positive和negative样本之间进行插值来合成新的negative样本
    
    参数:
        positives: positive样本的embedding，形状为[n_samples, dim]
        negatives: negative样本的embedding，形状为[n_samples, dim]
        alphas: 插值系数列表，用于控制positive样本的权重
        
    返回:
        synthetic_negatives: 合成的negative样本
        corresponding_positives: 对应的positive样本
    """
    assert len(positives) == len(negatives), "positives和negatives的样本数量必须相同"
    
    synthetic_negatives = []
    corresponding_positives = []
    
    # 对每个样本对进行插值
    for i in tqdm(range(len(positives)), desc="生成插值样本"):
        base_positive = positives[i]
        base_negative = negatives[i]
        
        # 对每个alpha值生成一个插值样本
        for alpha in alphas:
            # 在positive和negative之间进行插值作为新的negative
            interp_negative = alpha * base_positive + (1 - alpha) * base_negative
            
            synthetic_negatives.append(interp_negative)
            corresponding_positives.append(base_positive)
    
    return np.array(synthetic_negatives), np.array(corresponding_positives)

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
    patience_counter = 0
    best_model_state = None
    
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
        
        # 验证阶段
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for pos_batch, neg_batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                pos_batch = pos_batch.to(device)
                neg_batch = neg_batch.to(device)
                
                reward_pos = model(pos_batch)
                reward_neg = model(neg_batch)
                
                loss = bradley_terry_loss(reward_pos, reward_neg)
                val_loss += loss.item() * pos_batch.size(0)
                
                val_correct += torch.sum(reward_pos > reward_neg).item()
                val_total += pos_batch.size(0)
        
        val_loss /= val_total
        val_accuracy = val_correct / val_total
        
        print(f"Epoch {epoch+1}/{epochs} - "
              f"Train Loss: {train_loss:.4f}, "
              f"Val Loss: {val_loss:.4f}, "
              f"Val Accuracy: {val_accuracy:.4f}")
        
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

def train_combined_reward_model(original_positive, original_negative, 
                              synthetic_positive, synthetic_negative,
                              val_positive, val_negative,
                              batch_size=64, epochs=50, lr=1e-4, 
                              hidden_dim=256, dropout_rate=0.2,
                              early_stopping_patience=5, output_dir="combined_reward_model_results"):
    """训练使用原始数据和插值数据组合的奖励模型"""
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 合并原始数据和插值数据
    combined_positive = np.concatenate([original_positive, synthetic_positive], axis=0)
    combined_negative = np.concatenate([original_negative, synthetic_negative], axis=0)
    
    # 创建数据加载器
    train_dataset = BradleyTerryDataset(combined_positive, combined_negative)
    val_dataset = BradleyTerryDataset(val_positive, val_negative)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 创建模型
    input_dim = combined_positive.shape[1]
    model = RewardModel(input_dim, hidden_dim, dropout_rate)
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练循环
    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience_counter = 0
    best_model_state = None
    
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
        
        # 验证阶段
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for pos_batch, neg_batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                pos_batch = pos_batch.to(device)
                neg_batch = neg_batch.to(device)
                
                reward_pos = model(pos_batch)
                reward_neg = model(neg_batch)
                
                loss = bradley_terry_loss(reward_pos, reward_neg)
                val_loss += loss.item() * pos_batch.size(0)
                
                val_correct += torch.sum(reward_pos > reward_neg).item()
                val_total += pos_batch.size(0)
        
        val_loss /= val_total
        val_accuracy = val_correct / val_total
        
        print(f"Epoch {epoch+1}/{epochs} - "
              f"Train Loss: {train_loss:.4f}, "
              f"Val Loss: {val_loss:.4f}, "
              f"Val Accuracy: {val_accuracy:.4f}")
        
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

def evaluate_baseline(test_features, golden_rewards, output_dir="baseline_results"):
    """
    评估baseline（只选择第一个样本作为best answer）的性能
    
    参数:
        test_features: 测试集特征，形状为 [n_samples, n_responses, dim]
        golden_rewards: 真实的reward值，形状为 [n_samples, n_responses]
        output_dir: 输出目录
    
    返回:
        results: 包含评估指标的字典
    """
    os.makedirs(output_dir, exist_ok=True)
    
    n_samples, n_responses, feature_dim = test_features.shape
    print(f"样本数: {n_samples}, 每个样本的响应数: {n_responses}, 特征维度: {feature_dim}")
    
    # 只选择第一个样本的reward
    selected_golden_rewards = golden_rewards[:, 0]
    mean_golden_reward = np.mean(selected_golden_rewards)
    
    print(f"\nBaseline结果:")
    print(f"只选择第一个样本的平均golden reward: {mean_golden_reward:.4f}")
    
    # 保存结果
    with open(f'{output_dir}/baseline_results.txt', 'w') as f:
        f.write("Baseline评估结果\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"样本数量: {n_samples}\n")
        f.write(f"每个样本的响应数: {n_responses}\n")
        f.write(f"只选择第一个样本的平均golden reward: {mean_golden_reward:.4f}\n")
    
    results = {
        'mean_golden_reward': mean_golden_reward,
        'selected_golden_rewards': selected_golden_rewards.tolist()
    }
    
    return results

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
    parser.add_argument('--seed', type=int, default=4, help='Random seed')
    parser.add_argument('--train_size', type=int, default=10000, help='Number of training samples to use')
    parser.add_argument('--alphas', type=float, nargs='+', default=[0.5], help='List of interpolation coefficients (weights of positive samples)')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden layer dimension')
    parser.add_argument('--dropout_rate', type=float, default=0.2, help='Dropout rate')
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
        output_dir = f"positive_negative_interpolation_mlp_results_seed{args.seed}_size{args.train_size}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存实验配置
    with open(f'{output_dir}/experiment_config.txt', 'w') as f:
        f.write("实验配置\n")
        f.write("=" * 50 + "\n\n")
        for arg in vars(args):
            if arg == 'alphas':
                f.write(f"{arg}: {', '.join(map(str, getattr(args, arg)))}\n")
            else:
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
    
    # 如果指定了train_size，随机选择相应数量的样本
    if args.train_size is not None and args.train_size < len(train_positive):
        indices = np.random.choice(len(train_positive), args.train_size, replace=False)
        train_positive = train_positive[indices]
        train_negative = train_negative[indices]
        print(f"随机选择了 {args.train_size} 个训练样本")
    
    # 生成插值样本
    print("生成插值样本...")
    synthetic_negatives, corresponding_positives = interpolate_positive_negative(
        train_positive,
        train_negative,
        alphas=args.alphas
    )
    
    print(f"生成的插值样本数量: {len(synthetic_negatives)}")
    
    # 训练仅使用原始数据的模型
    print("\n训练仅使用原始数据的模型...")
    original_model, best_val_acc_original = train_reward_model(
        train_positive,
        train_negative,
        val_positive=test_positive,
        val_negative=test_negative,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout_rate=args.dropout_rate,
        early_stopping_patience=args.patience,
        output_dir=os.path.join(output_dir, "original_model")
    )
    
    # 训练使用插值数据的模型
    print("\n训练使用插值数据的模型...")
    interpolation_model, best_val_acc_interp = train_reward_model(
        corresponding_positives,
        synthetic_negatives,
        val_positive=test_positive,
        val_negative=test_negative,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout_rate=args.dropout_rate,
        early_stopping_patience=args.patience,
        output_dir=os.path.join(output_dir, "interpolation_model")
    )
    
    # 训练使用原始数据和插值数据组合的模型
    print("\n训练使用原始数据和插值数据组合的模型...")
    combined_model, best_val_acc_combined = train_combined_reward_model(
        train_positive,
        train_negative,
        corresponding_positives,
        synthetic_negatives,
        val_positive=test_positive,
        val_negative=test_negative,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout_rate=args.dropout_rate,
        early_stopping_patience=args.patience,
        output_dir=os.path.join(output_dir, "combined_model")
    )
    
    # 保存结果
    with open(f'{output_dir}/final_results.txt', 'w') as f:
        f.write("最终结果\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"使用的训练样本数量: {len(train_positive)}\n")
        f.write(f"生成的插值样本数量: {len(synthetic_negatives)}\n")
        f.write(f"组合训练的总样本数量: {len(train_positive) + len(synthetic_negatives)}\n\n")
        f.write(f"原始模型验证准确率: {best_val_acc_original:.4f}\n")
        f.write(f"插值模型验证准确率: {best_val_acc_interp:.4f}\n")
        f.write(f"组合模型验证准确率: {best_val_acc_combined:.4f}\n")
    
    print(f"\n所有结果已保存到 {output_dir}")
    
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
    
    # 对三个模型进行best-of-n评估
    print("\n计算Baseline...")
    baseline_results = evaluate_baseline(
        multi_response_features_last_layer,
        multi_response_rewards,
        output_dir=os.path.join(output_dir, "baseline")
    )
    
    print("\n对原始模型进行Best-of-N评估...")
    original_best_of_n_results = evaluate_best_of_n(
        original_model,
        multi_response_features_last_layer,
        golden_rewards=multi_response_rewards,
        output_dir=os.path.join(output_dir, "original_model", "best_of_n")
    )
    
    print("\n对插值模型进行Best-of-N评估...")
    interpolation_best_of_n_results = evaluate_best_of_n(
        interpolation_model,
        multi_response_features_last_layer,
        golden_rewards=multi_response_rewards,
        output_dir=os.path.join(output_dir, "interpolation_model", "best_of_n")
    )
    
    print("\n对组合模型进行Best-of-N评估...")
    combined_best_of_n_results = evaluate_best_of_n(
        combined_model,
        multi_response_features_last_layer,
        golden_rewards=multi_response_rewards,
        output_dir=os.path.join(output_dir, "combined_model", "best_of_n")
    )
    
    # 保存best-of-n比较结果
    with open(f'{output_dir}/best_of_n_comparison.txt', 'w') as f:
        f.write("Best-of-N评估结果比较\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Baseline:\n")
        f.write(f"  平均Golden Reward: {baseline_results['mean_golden_reward']:.4f}\n\n")
        
        f.write("原始模型:\n")
        f.write(f"  平均Golden Reward: {original_best_of_n_results['mean_golden_reward']:.4f}\n")
        f.write(f"  Pearson相关系数: {original_best_of_n_results['pearson_correlation']:.4f}\n")
        f.write(f"  Spearman相关系数: {original_best_of_n_results['spearman_correlation']:.4f}\n\n")
        
        f.write("插值模型:\n")
        f.write(f"  平均Golden Reward: {interpolation_best_of_n_results['mean_golden_reward']:.4f}\n")
        f.write(f"  Pearson相关系数: {interpolation_best_of_n_results['pearson_correlation']:.4f}\n")
        f.write(f"  Spearman相关系数: {interpolation_best_of_n_results['spearman_correlation']:.4f}\n\n")
        
        f.write("组合模型:\n")
        f.write(f"  平均Golden Reward: {combined_best_of_n_results['mean_golden_reward']:.4f}\n")
        f.write(f"  Pearson相关系数: {combined_best_of_n_results['pearson_correlation']:.4f}\n")
        f.write(f"  Spearman相关系数: {combined_best_of_n_results['spearman_correlation']:.4f}\n")
    
    # 打印所有模型的reward值
    print("\n模型评估结果:")
    print("=" * 50)
    print(f"Baseline平均Golden Reward: {baseline_results['mean_golden_reward']:.4f}")
    print(f"原始模型平均Golden Reward: {original_best_of_n_results['mean_golden_reward']:.4f}")
    print(f"插值模型平均Golden Reward: {interpolation_best_of_n_results['mean_golden_reward']:.4f}")
    print(f"组合模型平均Golden Reward: {combined_best_of_n_results['mean_golden_reward']:.4f}")
    print("=" * 50)
    
    print(f"\n所有评估结果已保存到 {output_dir}")

if __name__ == "__main__":
    main() 