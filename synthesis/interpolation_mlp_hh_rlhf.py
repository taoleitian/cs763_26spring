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

def interpolate_samples(known_positives, known_negatives, k_th=5, n_interpolations=5, alpha=0.5):
    """
    通过更精确的插值方法合成新的样本对
    
    步骤：
    1. 先只对正样本进行插值合成
    2. 对每个合成的正样本，找到原始known pairs中的最近邻
    3. 使用最近邻对应的转移向量来生成对应的负样本
    
    参数:
        known_positives: 已知的正样本
        known_negatives: 对应的负样本
        k_th: 使用第k近的样本进行插值
        n_interpolations: 每对近邻要生成的插值样本数
        alpha: 插值系数，用于控制原始样本和近邻样本的权重
        
    返回:
        synthetic_positives: 合成的正样本
        synthetic_negatives: 合成的负样本
    """
    # 初始化faiss索引用于快速近邻搜索
    dim = known_positives.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(known_positives.astype(np.float32))
    
    # 为每个样本找到k_th个最近邻
    k = k_th + 1  # 加1是因为第一个最近邻是样本本身
    distances, indices = index.search(known_positives.astype(np.float32), k)
    
    synthetic_positives = []
    synthetic_negatives = []
    
    # 计算所有原始样本对的转移向量
    transfer_vectors = known_negatives - known_positives
    
    # 对每个原始样本
    for i in tqdm(range(len(known_positives)), desc="生成插值样本"):
        # 获取第k近的邻居
        k_th_neighbor_idx = indices[i][k_th]
        base_positive = known_positives[i]
        k_th_neighbor_positive = known_positives[k_th_neighbor_idx]
        
        # 生成n_interpolations个插值正样本
        for _ in range(n_interpolations):
            # 使用固定的alpha进行正样本插值
            interp_positive = alpha * base_positive + (1 - alpha) * k_th_neighbor_positive
            
            # 为新生成的正样本找到最近邻
            interp_positive_tensor = np.expand_dims(interp_positive.astype(np.float32), axis=0)
            _, nn_indices = index.search(interp_positive_tensor, 1)
            nearest_idx = nn_indices[0][0]
            
            # 使用最近邻对应的转移向量
            nearest_transfer_vector = transfer_vectors[nearest_idx]
            
            # 生成对应的负样本
            interp_negative = interp_positive + nearest_transfer_vector
            
            synthetic_positives.append(interp_positive)
            synthetic_negatives.append(interp_negative)
    
    return np.array(synthetic_positives), np.array(synthetic_negatives)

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
    
    print("\n开始训练...")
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
            model.load_state_dict(best_model_state)
            break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        torch.save(best_model_state, os.path.join(output_dir, "reward_model.pt"))
    
    # 绘制训练历史
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    
    plt.subplot(1, 3, 2)
    plt.plot(history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Validation Accuracy')
    plt.legend()
    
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
    """评估奖励模型性能"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    assert len(test_positive) == len(test_negative)
    
    test_positive_tensor = torch.tensor(test_positive, dtype=torch.float32).to(device)
    test_negative_tensor = torch.tensor(test_negative, dtype=torch.float32).to(device)
    
    with torch.no_grad():
        rewards_positive = model(test_positive_tensor).cpu().numpy()
        rewards_negative = model(test_negative_tensor).cpu().numpy()
    
    correct_pairs = np.sum(rewards_positive > rewards_negative)
    pair_accuracy = correct_pairs / len(test_positive)
    
    y_true = np.concatenate([np.ones(len(test_positive)), np.zeros(len(test_negative))])
    y_score = np.concatenate([rewards_positive, rewards_negative])
    auroc = roc_auc_score(y_true, y_score)
    
    plt.figure(figsize=(10, 6))
    plt.hist(rewards_positive, bins=50, alpha=0.5, label='Positive')
    plt.hist(rewards_negative, bins=50, alpha=0.5, label='Negative')
    plt.xlabel('Reward Value')
    plt.ylabel('Frequency')
    plt.title('Reward Distribution')
    plt.legend()
    plt.savefig(f'{output_dir}/reward_distribution.png', dpi=300)
    
    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, label=f'AUROC = {auroc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.savefig(f'{output_dir}/roc_curve.png', dpi=300)
    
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
    
    if len(selected_golden_rewards) > 0:
        mean_golden_reward = np.mean(selected_golden_rewards)
        print(f"\n模型选择的回答的平均golden reward: {mean_golden_reward:.4f}")
    
    results = {
        'mean_golden_reward': mean_golden_reward if len(selected_golden_rewards) > 0 else None,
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
        if len(selected_golden_rewards) > 0:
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
    parser = argparse.ArgumentParser(description='Interpolation-based MLP Evaluation')
    parser.add_argument('--seed', type=int, default=100, help='Random seed')
    parser.add_argument('--k_neighbors', type=int, default=5, help='The k-th nearest neighbor to use for interpolation')
    parser.add_argument('--n_known_pairs', type=int, default=100, help='Number of known positive-negative pairs')
    parser.add_argument('--n_interpolations', type=int, default=5, help='Number of interpolations per neighbor pair')
    parser.add_argument('--alpha', type=float, default=0.5, help='Interpolation coefficient (weight of original sample)')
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
        output_dir = f"interpolation_mlp_results_seed{args.seed}_k{args.k_neighbors}_pairs{args.n_known_pairs}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存实验配置
    with open(f'{output_dir}/experiment_config.txt', 'w') as f:
        f.write("实验配置\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"随机种子: {args.seed}\n")
        f.write(f"已知样本对数量: {args.n_known_pairs}\n")
        f.write(f"第k近邻: {args.k_neighbors}\n")
        f.write(f"每对近邻的插值数量: {args.n_interpolations}\n")
        f.write(f"插值系数alpha: {args.alpha}\n")
        f.write(f"隐藏层维度: {args.hidden_dim}\n")
        f.write(f"Dropout率: {args.dropout_rate}\n")
        f.write(f"学习率: {args.lr}\n")
        f.write(f"批次大小: {args.batch_size}\n")
        f.write(f"早停耐心值: {args.patience}\n")
        f.write(f"最大训练轮数: {args.epochs}\n")
    
    # 加载特征文件
    print("加载特征文件...")
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train.npy")
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/test.npy")
    
    # 提取最后一层特征
    train_positive = train_features[:, 0, -1, :].astype(np.float32)
    train_negative = train_features[:, 1, -1, :].astype(np.float32)
    test_positive = test_features[:, 0, -1, :].astype(np.float32)
    test_negative = test_features[:, 1, -1, :].astype(np.float32)
    
    # 随机选择n_known_pairs个样本对
    indices = np.random.choice(len(train_positive), args.n_known_pairs, replace=False)
    known_positives = train_positive[indices]
    known_negatives = train_negative[indices]
    
    # 生成插值样本
    print("生成插值样本...")
    synthetic_positives, synthetic_negatives = interpolate_samples(
        known_positives,
        known_negatives,
        k_th=args.k_neighbors,
        n_interpolations=args.n_interpolations,
        alpha=args.alpha
    )
    
    print(f"生成的插值样本数量: {len(synthetic_positives)}")
    
    # 训练仅使用原始数据的模型
    print("\n训练仅使用原始数据的模型...")
    original_model, original_history, best_val_acc_original, best_val_auroc_original = train_reward_model(
        known_positives,
        known_negatives,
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
    
    # 训练仅使用插值数据的模型
    print("\n训练仅使用插值数据的模型...")
    interpolation_model, interpolation_history, best_val_acc_interp, best_val_auroc_interp = train_reward_model(
        synthetic_positives,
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
    
    # 训练使用组合数据的模型
    print("\n训练使用组合数据的模型...")
    combined_positives = np.vstack([known_positives, synthetic_positives])
    combined_negatives = np.vstack([known_negatives, synthetic_negatives])
    
    combined_model, combined_history, best_val_acc_combined, best_val_auroc_combined = train_reward_model(
        combined_positives,
        combined_negatives,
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
    
    # 评估模型
    print("\n评估模型性能...")
    
    # 重新加载最佳模型状态
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = known_positives.shape[1]
    
    original_model_eval = RewardModel(input_dim, args.hidden_dim, args.dropout_rate).to(device)
    original_model_eval.load_state_dict(torch.load(os.path.join(output_dir, "original_model", "reward_model.pt")))
    
    interpolation_model_eval = RewardModel(input_dim, args.hidden_dim, args.dropout_rate).to(device)
    interpolation_model_eval.load_state_dict(torch.load(os.path.join(output_dir, "interpolation_model", "reward_model.pt")))
    
    combined_model_eval = RewardModel(input_dim, args.hidden_dim, args.dropout_rate).to(device)
    combined_model_eval.load_state_dict(torch.load(os.path.join(output_dir, "combined_model", "reward_model.pt")))
    
    # 在测试集上评估
    original_results = evaluate_reward_model(
        original_model_eval,
        test_positive,
        test_negative,
        os.path.join(output_dir, "original_model")
    )
    
    interpolation_results = evaluate_reward_model(
        interpolation_model_eval,
        test_positive,
        test_negative,
        os.path.join(output_dir, "interpolation_model")
    )
    
    combined_results = evaluate_reward_model(
        combined_model_eval,
        test_positive,
        test_negative,
        os.path.join(output_dir, "combined_model")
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
    
    # 对三个模型进行best-of-n评估
    print("\n对原始模型进行Best-of-N评估...")
    original_best_of_n_results = evaluate_best_of_n(
        original_model_eval,
        multi_response_features_last_layer,
        golden_rewards=multi_response_rewards,
        output_dir=os.path.join(output_dir, "original_model", "best_of_n")
    )
    
    print("\n对插值模型进行Best-of-N评估...")
    interpolation_best_of_n_results = evaluate_best_of_n(
        interpolation_model_eval,
        multi_response_features_last_layer,
        golden_rewards=multi_response_rewards,
        output_dir=os.path.join(output_dir, "interpolation_model", "best_of_n")
    )
    
    print("\n对组合模型进行Best-of-N评估...")
    combined_best_of_n_results = evaluate_best_of_n(
        combined_model_eval,
        multi_response_features_last_layer,
        golden_rewards=multi_response_rewards,
        output_dir=os.path.join(output_dir, "combined_model", "best_of_n")
    )
    
    # 保存best-of-n比较结果
    with open(f'{output_dir}/best_of_n_comparison.txt', 'w') as f:
        f.write("Best-of-N评估结果比较\n")
        f.write("=" * 50 + "\n\n")
        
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
    
    print(f"\n所有评估结果已保存到 {output_dir}")

if __name__ == "__main__":
    main() 