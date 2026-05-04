import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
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

# 设置随机种子，确保实验可重复性
def set_seed(seed=1000):
    """
    Set random seed for reproducibility
    
    Parameters:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"Random seed set to {seed} for reproducibility")

class BradleyTerryDataset(Dataset):
    """
    Dataset for Bradley-Terry model
    Pairs positive and negative examples by index
    """
    def __init__(self, positive_features, negative_features, num_pairs=None):
        # 确保数据类型是float32
        if isinstance(positive_features, np.ndarray):
            self.positive_features = positive_features.astype(np.float32)
        else:
            self.positive_features = positive_features
            
        if isinstance(negative_features, np.ndarray):
            self.negative_features = negative_features.astype(np.float32)
        else:
            self.negative_features = negative_features
        
        # Ensure equal number of positive and negative examples
        assert len(positive_features) == len(negative_features), "Number of positive and negative examples must be equal"
        
        # Pair by index, each positive example corresponds to a negative example with the same index
        self.indices = list(range(len(positive_features)))
        
        # If number of pairs is specified, only take the first num_pairs
        if num_pairs is not None and num_pairs < len(self.indices):
            self.indices = self.indices[:num_pairs]
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        index = self.indices[idx]
        pos = self.positive_features[index]
        neg = self.negative_features[index]
        
        # 如果是numpy数组，转换为torch.tensor并确保是float32类型
        if isinstance(pos, np.ndarray):
            pos = torch.tensor(pos, dtype=torch.float32)
        if isinstance(neg, np.ndarray):
            neg = torch.tensor(neg, dtype=torch.float32)
            
        return pos, neg

class RewardModel(nn.Module):
    """
    Reward model that outputs a scalar reward value
    """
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
    """
    Bradley-Terry model loss function
    """
    logits = reward_pos - reward_neg
    loss = -torch.mean(torch.log(torch.sigmoid(logits)))
    return loss

def get_nearest_neighbor_pairs(positive_features, negative_features, k=1, mode='kth', output_dir="nearest_neighbor_results"):
    """
    获取基于最近邻的训练对
    
    Parameters:
        positive_features: 正样本特征
        negative_features: 负样本特征
        k: 最近邻数量
        mode: 'kth' 或 'topk'，分别表示使用第k个最近邻或使用所有k个最近邻的均值
        output_dir: 输出目录
        
    Returns:
        selected_positives: 选中的正样本
        selected_negatives: 对应的负样本
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 归一化特征用于余弦相似度计算
    pos_norm = np.linalg.norm(positive_features, axis=1, keepdims=True)
    pos_normalized = positive_features / pos_norm
    
    # 创建Faiss索引
    print(f"创建Faiss索引...")
    dim = pos_normalized.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(pos_normalized)
    
    # 找到每个样本的k个最近邻
    print(f"查找每个样本的{k}个最近邻...")
    similarities, indices = index.search(pos_normalized, k + 1)  # +1是因为包含自身
    
    # 移除自身（第一个最近邻）
    indices = indices[:, 1:]
    similarities = similarities[:, 1:]
    
    # 根据模式选择负样本
    if mode == 'kth':
        # 使用第k个最近邻的负样本
        selected_indices = indices[:, -1]  # 取最后一个（第k个）最近邻
        selected_positives = positive_features
        selected_negatives = negative_features[selected_indices]
        
        # 记录选择结果
        with open(f'{output_dir}/selection_info.txt', 'w') as f:
            f.write(f"使用第{k}个最近邻的负样本\n")
            f.write(f"总样本数: {len(selected_positives)}\n")
            f.write(f"平均相似度: {np.mean(similarities[:, -1]):.4f}\n")
            f.write(f"相似度标准差: {np.std(similarities[:, -1]):.4f}\n")
    else:  # mode == 'topk'
        # 使用所有k个最近邻的均值作为负样本
        selected_positives = positive_features
        selected_negatives = np.zeros_like(positive_features)
        
        # 计算每个样本的k个最近邻的均值
        for i in range(len(positive_features)):
            k_nearest_negatives = negative_features[indices[i]]
            selected_negatives[i] = np.mean(k_nearest_negatives, axis=0)
        
        # 记录选择结果
        with open(f'{output_dir}/selection_info.txt', 'w') as f:
            f.write(f"使用{k}个最近邻的均值作为负样本\n")
            f.write(f"总样本数: {len(selected_positives)}\n")
            f.write(f"平均相似度: {np.mean(similarities):.4f}\n")
            f.write(f"相似度标准差: {np.std(similarities):.4f}\n")
    
    # 绘制相似度分布图
    plt.figure(figsize=(10, 6))
    if mode == 'kth':
        plt.hist(similarities[:, -1], bins=50, edgecolor='black')
        plt.title(f'Distribution of Similarities with {k}-th Nearest Neighbor')
    else:
        plt.hist(similarities.flatten(), bins=50, edgecolor='black')
        plt.title(f'Distribution of Similarities with Top-{k} Nearest Neighbors')
    plt.xlabel('Cosine Similarity')
    plt.ylabel('Frequency')
    plt.savefig(f'{output_dir}/similarity_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return selected_positives, selected_negatives

def train_reward_model(train_positive, train_negative, val_positive=None, val_negative=None, 
                      batch_size=64, epochs=50, lr=1e-4, hidden_dim=256, dropout_rate=0.2, 
                      early_stopping_patience=5, output_dir="reward_model_results", num_pairs=None):
    """
    Train a Bradley-Terry reward model
    
    Parameters:
        train_positive: Training set positive examples
        train_negative: Training set negative examples
        val_positive: Validation set positive examples
        val_negative: Validation set negative examples
        batch_size: Batch size
        epochs: Number of training epochs
        lr: Learning rate
        hidden_dim: Hidden layer dimension
        dropout_rate: Dropout rate
        early_stopping_patience: Early stopping patience
        output_dir: Output directory
        num_pairs: Number of training pairs, if None use all possible pairs
        
    Returns:
        model: Trained model
        history: Training history
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Ensure validation data is provided
    assert val_positive is not None and val_negative is not None, "Validation data must be provided"
    
    # Create datasets and data loaders
    train_dataset = BradleyTerryDataset(train_positive, train_negative, num_pairs)
    val_dataset = BradleyTerryDataset(val_positive, val_negative, num_pairs)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    input_dim = train_positive.shape[1]
    model = RewardModel(input_dim, hidden_dim, dropout_rate)
    model.to(device)
    
    # Define optimizer
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Training loop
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
    
    print("\nStarting training...")
    for epoch in range(epochs):
        # Training phase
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
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        # Data for AUROC calculation
        val_rewards_pos = []
        val_rewards_neg = []
        
        with torch.no_grad():
            for pos_batch, neg_batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                pos_batch = pos_batch.to(device)
                neg_batch = neg_batch.to(device)
                
                reward_pos = model(pos_batch)
                reward_neg = model(neg_batch)
                
                # Save rewards for AUROC calculation
                val_rewards_pos.extend(reward_pos.cpu().numpy())
                val_rewards_neg.extend(reward_neg.cpu().numpy())
                
                loss = bradley_terry_loss(reward_pos, reward_neg)
                val_loss += loss.item() * pos_batch.size(0)
                
                val_correct += torch.sum(reward_pos > reward_neg).item()
                val_total += pos_batch.size(0)
        
        val_loss /= val_total
        val_accuracy = val_correct / val_total
        
        # Calculate validation AUROC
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
        
        # Early stopping check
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
            print(f"Best validation loss: {best_val_loss:.4f}")
            print(f"Best validation accuracy: {best_val_acc:.4f}")
            print(f"Best validation AUROC: {best_val_auroc:.4f}")
            model.load_state_dict(best_model_state)
            break
    
    # If training completed without early stopping but we have a best model, load it
    if patience_counter < early_stopping_patience:
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            print("Loading best model from training")
    
    # Save model
    torch.save(best_model_state, os.path.join(output_dir, "reward_model.pt"))
    print(f"Best model saved to {os.path.join(output_dir, 'reward_model.pt')}")
    
    # Plot training history
    plt.figure(figsize=(15, 5))
    
    # Loss curve
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    
    # Accuracy curve
    plt.subplot(1, 3, 2)
    plt.plot(history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Validation Accuracy')
    plt.legend()
    
    # AUROC curve
    plt.subplot(1, 3, 3)
    plt.plot(history['val_auroc'], label='Validation AUROC')
    plt.xlabel('Epoch')
    plt.ylabel('AUROC')
    plt.title('Validation AUROC')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/training_history.png', dpi=300)
    
    return model, history, best_val_acc, best_val_auroc

def evaluate_reward_model(model, test_positive, test_negative, output_dir="reward_model_results"):
    """
    Evaluate reward model performance
    
    Parameters:
        model: Trained reward model
        test_positive: Test set positive examples
        test_negative: Test set negative examples
        output_dir: Output directory
        
    Returns:
        results: Dictionary containing accuracy and AUROC
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    # Ensure test set has equal number of positive and negative examples
    assert len(test_positive) == len(test_negative), "Test set must have equal number of positive and negative examples"
    
    # Convert to tensor
    test_positive_tensor = torch.tensor(test_positive, dtype=torch.float32).to(device)
    test_negative_tensor = torch.tensor(test_negative, dtype=torch.float32).to(device)
    
    # Calculate rewards
    with torch.no_grad():
        rewards_positive = model(test_positive_tensor).cpu().numpy()
        rewards_negative = model(test_negative_tensor).cpu().numpy()
    
    # Calculate pairwise comparison accuracy
    correct_pairs = np.sum(rewards_positive > rewards_negative)
    pair_accuracy = correct_pairs / len(test_positive)
    
    # Calculate AUROC
    y_true = np.concatenate([np.ones(len(test_positive)), np.zeros(len(test_negative))])
    y_score = np.concatenate([rewards_positive, rewards_negative])
    auroc = roc_auc_score(y_true, y_score)
    
    # Plot reward distribution
    plt.figure(figsize=(10, 6))
    plt.hist(rewards_positive, bins=50, alpha=0.5, label='Positive')
    plt.hist(rewards_negative, bins=50, alpha=0.5, label='Negative')
    plt.xlabel('Reward Value')
    plt.ylabel('Frequency')
    plt.title('Reward Model Test Set Reward Distribution')
    plt.legend()
    plt.savefig(f'{output_dir}/reward_distribution.png', dpi=300)
    
    # Plot ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, label=f'AUROC = {auroc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('ROC Curve')
    plt.legend()
    plt.savefig(f'{output_dir}/roc_curve.png', dpi=300)
    
    # Save evaluation results
    results = {
        'pair_accuracy': pair_accuracy,
        'auroc': auroc,
        'correct_pairs': correct_pairs,
        'total_pairs': len(test_positive)
    }
    
    with open(f'{output_dir}/evaluation_results.txt', 'w') as f:
        f.write("Reward Model Evaluation Results\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Pairwise Comparison Accuracy: {pair_accuracy:.4f}\n")
        f.write(f"AUROC: {auroc:.4f}\n")
        f.write(f"Correctly Predicted Pairs: {correct_pairs} / {len(test_positive)}\n")
    
    print(f"Evaluation results saved to '{output_dir}/evaluation_results.txt'")
    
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
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 获取样本数和每个样本的响应数
    n_samples, n_responses, feature_dim = test_features.shape
    print(f"样本数: {n_samples}, 每个样本的响应数: {n_responses}, 特征维度: {feature_dim}")
    
    # 计算每个样本的每个响应的奖励值
    all_predicted_rewards = []
    
    print("计算所有响应的预测奖励值...")
    for i in tqdm(range(n_samples)):
        sample_rewards = []
        
        for j in range(n_responses):
            # 获取特征
            feature = test_features[i, j]
            
            # 计算奖励值
            reward = model(torch.FloatTensor(feature).unsqueeze(0).to(device)).item()
            sample_rewards.append(reward)
        
        all_predicted_rewards.append(sample_rewards)
    
    all_predicted_rewards = np.array(all_predicted_rewards)
    
    # 计算预测reward和golden reward之间的相关性
    if golden_rewards is not None:
        print("\n计算预测reward和golden reward之间的相关性...")
        
        # 将预测值和真实值展平为一维数组
        flat_predicted = all_predicted_rewards.flatten()
        flat_golden = golden_rewards.flatten()
        
        # 计算Pearson相关系数
        pearson_corr = np.corrcoef(flat_predicted, flat_golden)[0, 1]
        
        # 计算Spearman相关系数
        spearman_corr, spearman_p = stats.spearmanr(flat_predicted, flat_golden)
        
        print(f"\n相关性分析结果:")
        print(f"Pearson相关系数: {pearson_corr:.4f}")
        print(f"Spearman相关系数: {spearman_corr:.4f} (p值: {spearman_p:.4e})")
        
        # 绘制散点图
        plt.figure(figsize=(10, 6))
        plt.scatter(flat_golden, flat_predicted, alpha=0.1)
        plt.xlabel('Golden Rewards')
        plt.ylabel('Predicted Rewards')
        plt.title('Predicted vs Golden Rewards\n' + 
                 f'Pearson Correlation: {pearson_corr:.4f}\n' +
                 f'Spearman Correlation: {spearman_corr:.4f}')
        
        # 添加趋势线
        z = np.polyfit(flat_golden, flat_predicted, 1)
        p = np.poly1d(z)
        plt.plot(flat_golden, p(flat_golden), "r--", alpha=0.8)
        
        plt.savefig(f"{output_dir}/rewards_correlation.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # 对每个样本的reward进行min-max归一化
    print("对每个样本的reward进行min-max归一化...")
    normalized_rewards = np.zeros_like(all_predicted_rewards)
    sample_variances = []  # 存储每个样本的方差
    
    for i in range(n_samples):
        sample_rewards = all_predicted_rewards[i]
        min_reward = np.min(sample_rewards)
        max_reward = np.max(sample_rewards)
        if max_reward != min_reward:
            normalized_rewards[i] = (sample_rewards - min_reward) / (max_reward - min_reward)
        else:
            normalized_rewards[i] = np.zeros_like(sample_rewards)
        
        # 计算每个样本归一化后reward的方差
        sample_variance = np.var(normalized_rewards[i])
        sample_variances.append(sample_variance)
    
    # 计算所有样本的平均方差和方差的标准差
    mean_variance = np.mean(sample_variances)
    std_variance = np.std(sample_variances)
    
    print(f"\n归一化后reward的方差分析:")
    print(f"平均方差: {mean_variance:.4f}")
    print(f"方差的标准差: {std_variance:.4f}")
    
    # 绘制方差分布直方图
    plt.figure(figsize=(10, 6))
    plt.hist(sample_variances, bins=50, edgecolor='black')
    plt.xlabel('Sample Variance')
    plt.ylabel('Frequency')
    plt.title('Distribution of Normalized Reward Variances\n' + 
             f'Mean Variance: {mean_variance:.4f}, Std: {std_variance:.4f}')
    plt.savefig(f"{output_dir}/variance_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 对每个样本，找到预测reward最高的回答
    print("\n评估模型选择的回答的golden reward...")
    
    top_predictions = []
    selected_golden_rewards = []
    
    for i in range(n_samples):
        # 获取该样本的所有响应的预测奖励值和真实奖励值
        sample_predicted_rewards = all_predicted_rewards[i]
        sample_golden_rewards = golden_rewards[i] if golden_rewards is not None else None
        
        # 找到预测奖励值最高的响应的索引
        top_idx = np.argmax(sample_predicted_rewards)
        top_predictions.append(top_idx)
        
        # 记录被选中回答的golden reward
        if sample_golden_rewards is not None:
            selected_golden_reward = sample_golden_rewards[top_idx]
            selected_golden_rewards.append(selected_golden_reward)
    
    # 计算平均golden reward
    if len(selected_golden_rewards) > 0:
        mean_golden_reward = np.mean(selected_golden_rewards)
        print(f"\n模型选择的回答的平均golden reward: {mean_golden_reward:.4f}")
    
    # 记录结果
    results = {
        'mean_golden_reward': mean_golden_reward if len(selected_golden_rewards) > 0 else None,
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
    
    # 保存详细结果
    with open(f'{output_dir}/best_of_n_results.txt', 'w') as f:
        f.write("Best-of-N 评估结果\n")
        f.write("=" * 50 + "\n\n")
        if len(selected_golden_rewards) > 0:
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
    parser = argparse.ArgumentParser(description='Nearest Neighbor MLP Evaluation')
    parser.add_argument('--seed', type=int, default=23, help='Random seed')
    parser.add_argument('--k', type=int, default=1, help='Number of nearest neighbors')
    parser.add_argument('--mode', type=str, default='topk', choices=['kth', 'topk'], help='Mode for selecting negative samples: kth (k-th nearest neighbor) or topk (all k nearest neighbors)')
    parser.add_argument('--n_train_pairs', type=int, default=10000, help='Number of training pairs to use')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden layer dimension')
    parser.add_argument('--dropout_rate', type=float, default=0., help='Dropout rate')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--epochs', type=int, default=50, help='Maximum number of training epochs')
    parser.add_argument('--output_dir', type=str, default=None, help='Custom output directory name (optional)')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 设置超参数
    k_neighbors = args.k
    mode = args.mode
    
    # Create output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = f"nearest_neighbor_mlp_results_seed{args.seed}_k{args.k}_mode{mode}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存实验配置信息
    with open(f'{output_dir}/experiment_config.txt', 'w') as f:
        f.write("Experiment Configuration\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Random seed: {args.seed}\n")
        f.write(f"Number of nearest neighbors: {k_neighbors}\n")
        f.write(f"Mode: {mode}\n")
        f.write(f"Number of training pairs: {args.n_train_pairs}\n")
        f.write(f"Model architecture: MLP with {args.hidden_dim} hidden units\n")
        f.write(f"Dropout rate: {args.dropout_rate}\n")
        f.write(f"Learning rate: {args.lr}\n")
        f.write(f"Batch size: {args.batch_size}\n")
        f.write(f"Early stopping patience: {args.patience}\n")
        f.write(f"Maximum epochs: {args.epochs}\n")
        f.write("Validation: Using test set as validation set\n")
    
    # Load feature files
    print("Loading feature files...")
    
    # Load merged feature files (samples, 2, dim, feature_dim)
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train.npy").astype(np.float32)
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/test.npy").astype(np.float32)
    print(f"Training set features shape: {train_features.shape}")
    print(f"Test set features shape: {test_features.shape}")
    
    # Extract positive and negative examples
    train_positive_features = train_features[:, 0]  # Positive examples
    train_negative_features = train_features[:, 1]  # Negative examples
    test_positive_features = test_features[:, 0]  # Positive examples
    test_negative_features = test_features[:, 1]  # Negative examples
    
    print(f"Training set positive features shape: {train_positive_features.shape}")
    print(f"Training set negative features shape: {train_negative_features.shape}")
    print(f"Test set positive features shape: {test_positive_features.shape}")
    print(f"Test set negative features shape: {test_negative_features.shape}")
    
    # Get last layer features
    last_layer_idx = -1
    
    train_positive_last_layer = train_positive_features[:, last_layer_idx, :].astype(np.float32)
    train_negative_last_layer = train_negative_features[:, last_layer_idx, :].astype(np.float32)
    test_positive_last_layer = test_positive_features[:, last_layer_idx, :].astype(np.float32)
    test_negative_last_layer = test_negative_features[:, last_layer_idx, :].astype(np.float32)
    
    print(f"Using last layer (layer {last_layer_idx}) features for calculation")
    
    # 选择训练样本
    total_samples = len(train_positive_last_layer)
    if args.n_train_pairs < total_samples:
        print(f"Selecting {args.n_train_pairs} samples for training...")
        train_indices = np.random.choice(total_samples, args.n_train_pairs, replace=False)
        train_positive_last_layer = train_positive_last_layer[train_indices]
        train_negative_last_layer = train_negative_last_layer[train_indices]
    
    # 获取基于最近邻的训练对
    print(f"Getting training pairs based on {mode} mode with k={k_neighbors}...")
    selected_positives, selected_negatives = get_nearest_neighbor_pairs(
        train_positive_last_layer,
        train_negative_last_layer,
        k=k_neighbors,
        mode=mode,
        output_dir=os.path.join(output_dir, "nearest_neighbor_selection")
    )
    
    print(f"Selected {len(selected_positives)} training pairs")
    
    # 定义三种训练数据组合
    training_configs = [
        {
            'name': 'original',
            'pos': train_positive_last_layer,
            'neg': train_negative_last_layer,
            'desc': '使用原有数据训练'
        },
        {
            'name': 'nearest_neighbor',
            'pos': selected_positives,
            'neg': selected_negatives,
            'desc': '使用新配对的数据训练'
        },
        {
            'name': 'combined',
            'pos': None,  # 将在下面设置
            'neg': None,  # 将在下面设置
            'desc': '将两种数据合在一起训练'
        }
    ]
    
    # 为combined配置准备shuffle后的合并数据
    combined_pos = np.concatenate([train_positive_last_layer, selected_positives], axis=0)
    combined_neg = np.concatenate([train_negative_last_layer, selected_negatives], axis=0)
    
    # 创建shuffle索引
    shuffle_indices = np.random.permutation(len(combined_pos))
    combined_pos = combined_pos[shuffle_indices]
    combined_neg = combined_neg[shuffle_indices]
    
    # 设置combined配置的数据
    training_configs[2]['pos'] = combined_pos
    training_configs[2]['neg'] = combined_neg
    
    # 存储所有模型的结果
    all_results = {}
    
    # 对每种训练配置进行实验
    for config in training_configs:
        print(f"\n开始实验: {config['desc']}")
        config_output_dir = os.path.join(output_dir, config['name'])
        
        # Train MLP model
        print(f"\n训练MLP模型...")
        model, history, best_val_acc, best_val_auroc = train_reward_model(
            config['pos'],
            config['neg'],
            val_positive=test_positive_last_layer,
            val_negative=test_negative_last_layer,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            dropout_rate=args.dropout_rate,
            early_stopping_patience=args.patience,
            output_dir=os.path.join(config_output_dir, "reward_model")
        )
        
        # Evaluate model
        print(f"\n评估MLP模型...")
        # 重新创建模型并加载最佳模型状态
        input_dim = config['pos'].shape[1]
        model_eval = RewardModel(input_dim, args.hidden_dim, args.dropout_rate)
        model_eval.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        model_eval.load_state_dict(torch.load(os.path.join(config_output_dir, "reward_model", "reward_model.pt")))
        
        results = evaluate_reward_model(
            model_eval,
            test_positive_last_layer,
            test_negative_last_layer,
            os.path.join(config_output_dir, "reward_model")
        )
        
        # 进行best-of-n评估
        print(f"\n进行Best-of-N评估...")
        # 加载多响应测试特征
        multi_response_features_file = '/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/multi_response/multi_response_embeddings.npy'
        multi_response_rewards_file = '/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/multi_response/multi_response_rewards.npy'
        
        print(f"\n加载多响应测试数据...")
        multi_response_features = np.load(multi_response_features_file)
        multi_response_rewards = np.load(multi_response_rewards_file)
        
        print(f"多响应测试特征形状: {multi_response_features.shape}")
        print(f"多响应测试golden rewards形状: {multi_response_rewards.shape}")
        
        # 准备多响应测试数据
        if len(multi_response_features.shape) == 4:
            # 形状为 [n_samples, n_responses, n_layers, dim]
            multi_response_features_last_layer = multi_response_features[:, :, -1, :]
            print(f"使用最后一层特征，形状: {multi_response_features_last_layer.shape}")
        else:
            # 形状为 [n_samples, n_responses, dim]
            multi_response_features_last_layer = multi_response_features
        
        # 进行best-of-n评估
        best_of_n_results = evaluate_best_of_n(
            model_eval,
            multi_response_features_last_layer,
            golden_rewards=multi_response_rewards,
            output_dir=os.path.join(config_output_dir, "best_of_n")
        )
        
        # 存储该配置的结果
        all_results[config['name']] = {
            'val_acc': best_val_acc,
            'val_auroc': best_val_auroc,
            'test_acc': results['pair_accuracy'],
            'test_auroc': results['auroc'],
            'best_of_n_mean_golden_reward': best_of_n_results['mean_golden_reward'],
            'pearson_correlation': best_of_n_results.get('pearson_correlation'),
            'spearman_correlation': best_of_n_results.get('spearman_correlation')
        }
        
        # 打印该配置的结果
        print(f"\n{config['desc']}结果:")
        print(f"验证集准确率: {best_val_acc:.4f}")
        print(f"验证集AUROC: {best_val_auroc:.4f}")
        print(f"测试集准确率: {results['pair_accuracy']:.4f}")
        print(f"测试集AUROC: {results['auroc']:.4f}")
        print(f"Best-of-N平均Golden Reward: {best_of_n_results['mean_golden_reward']:.4f}")
        
        if 'pearson_correlation' in best_of_n_results:
            print(f"\n相关性分析结果:")
            print(f"Pearson相关系数: {best_of_n_results['pearson_correlation']:.4f}")
            print(f"Spearman相关系数: {best_of_n_results['spearman_correlation']:.4f}")
    
    # 保存所有配置的对比结果
    with open(f'{output_dir}/comparison_results.txt', 'w') as f:
        f.write("不同训练数据组合的对比结果\n")
        f.write("=" * 50 + "\n\n")
        
        for config in training_configs:
            results = all_results[config['name']]
            f.write(f"{config['desc']}:\n")
            f.write(f"验证集准确率: {results['val_acc']:.4f}\n")
            f.write(f"验证集AUROC: {results['val_auroc']:.4f}\n")
            f.write(f"测试集准确率: {results['test_acc']:.4f}\n")
            f.write(f"测试集AUROC: {results['test_auroc']:.4f}\n")
            f.write(f"Best-of-N平均Golden Reward: {results['best_of_n_mean_golden_reward']:.4f}\n")
            if results['pearson_correlation'] is not None:
                f.write(f"Pearson相关系数: {results['pearson_correlation']:.4f}\n")
                f.write(f"Spearman相关系数: {results['spearman_correlation']:.4f}\n")
            f.write("\n")
    
    # 打印最终对比结果
    print("\n所有配置的对比结果:")
    for config in training_configs:
        results = all_results[config['name']]
        print(f"\n{config['desc']}:")
        print(f"验证集准确率: {results['val_acc']:.4f}")
        print(f"验证集AUROC: {results['val_auroc']:.4f}")
        print(f"测试集准确率: {results['test_acc']:.4f}")
        print(f"测试集AUROC: {results['test_auroc']:.4f}")
        print(f"Best-of-N平均Golden Reward: {results['best_of_n_mean_golden_reward']:.4f}")
        if results['pearson_correlation'] is not None:
            print(f"Pearson相关系数: {results['pearson_correlation']:.4f}")
            print(f"Spearman相关系数: {results['spearman_correlation']:.4f}")

if __name__ == "__main__":
    main() 