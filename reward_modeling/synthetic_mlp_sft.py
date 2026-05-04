# synthetic_mlp_evaluation.py

import os
os.environ['CUDA_VISIBLE_DEVICES'] = "4,5,6,7"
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
        self.positive_features = positive_features.astype(np.float32)
        self.negative_features = negative_features.astype(np.float32)
        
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
        return torch.tensor(self.positive_features[index], dtype=torch.float32), torch.tensor(self.negative_features[index], dtype=torch.float32)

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

def synthesize_negatives_from_known_pairs(known_positives, known_negatives, target_positives, k=1, 
                                          neighbor_strategy='top', percentiles=None, output_dir="synthetic_results"):
    """
    Synthesize negative samples for target positives using transfer vectors from known positive-negative pairs,
    with a flexible neighbor selection strategy.
    
    Parameters:
        known_positives: Known positive samples (numpy array)
        known_negatives: Known negative samples (numpy array) corresponding to known_positives
        target_positives: Positive samples that need synthetic negatives (numpy array)
        k: Number of neighbors to consider for averaging transfer vectors per percentile
        neighbor_strategy: Strategy for selecting neighbors from the candidate pool.
                           Options: 'top' (closest), 'middle', 'bottom' (least similar among candidates).
                           Ignored if percentiles is not None.
        percentiles: If not None, list of percentiles to sample neighbors from.
                    Each value should be between 0 and 100.
        output_dir: Output directory
        
    Returns:
        synthetic_negatives: Synthesized negative samples for target_positives (numpy array)
                            If percentiles is None, shape is same as target_positives
                            If percentiles is not None, shape is [len(target_positives) * len(percentiles), feature_dim]
        selected_indices: Indices of selected known positives used for each target (numpy array)
        target_indices: Indices mapping each synthetic negative back to its original target positive
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 确保输入数据是float32类型
    known_positives = known_positives.astype(np.float32)
    known_negatives = known_negatives.astype(np.float32)
    target_positives = target_positives.astype(np.float32)
    
    print("Calculating transfer vectors from known positive-negative pairs...")
    transfer_vectors = known_positives - known_negatives
    
    # Normalize features for cosine similarity
    known_pos_norm = np.linalg.norm(known_positives, axis=1, keepdims=True)
    known_pos_normalized = known_positives / known_pos_norm
    
    target_pos_norm = np.linalg.norm(target_positives, axis=1, keepdims=True)
    target_pos_normalized = target_positives / target_pos_norm
    
    # Create Faiss index for fast nearest neighbor search
    print("Creating Faiss index for known positives...")
    dim = known_pos_normalized.shape[1]
    index = faiss.IndexFlatIP(dim)  # Using inner product for cosine similarity (vectors are normalized)
    index.add(known_pos_normalized)
    
    # 使用所有known_pairs作为候选池
    pool_size = len(known_positives)
    print(f"Searching for all {pool_size} neighbors for each target positive...")
    similarities, indices = index.search(target_pos_normalized, pool_size)
    
    all_selected_indices = []
    
    if percentiles is not None:
        print(f"Selecting neighbors at multiple percentiles: {percentiles}")
        # 确保k*len(percentiles)不超过known_pairs的数量
        total_k = k * len(percentiles)
        if total_k > pool_size:
            raise ValueError(f"k*len(percentiles) = {total_k} exceeds number of known pairs = {pool_size}")
        
        # 为每个百分位创建一个合成负例，所以总数是 target_positives 的数量乘以百分位的数量
        n_targets = len(target_positives)
        n_percentiles = len(percentiles)
        synthetic_negatives = np.zeros((n_targets * n_percentiles, target_positives.shape[1]))
        target_indices = np.repeat(np.arange(n_targets), n_percentiles)
        
        for i in range(n_targets):
            candidate_indices = indices[i]
            selected_indices_for_sample = []
            
            for p_idx, percentile in enumerate(percentiles):
                # 计算对应百分位的索引
                percentile_idx = int(np.round((pool_size - 1) * (percentile / 100)))
                # 确保我们有足够的邻居
                start_idx = max(0, min(percentile_idx, pool_size - k))
                
                # 选择当前百分位的k个邻居
                selected = candidate_indices[start_idx:start_idx + k]
                selected_indices_for_sample.extend(selected)
                
                # 获取这些邻居的转移向量并计算当前百分位的平均转移向量
                current_percentile_vectors = transfer_vectors[selected]
                percentile_avg_vector = np.mean(current_percentile_vectors, axis=0)
                
                # 为当前百分位生成一个合成负例
                synthetic_idx = i * n_percentiles + p_idx
                synthetic_negatives[synthetic_idx] = target_positives[i] - percentile_avg_vector
            
            all_selected_indices.append(selected_indices_for_sample)
    else:
        # 原有的逻辑保持不变，但使用所有known_pairs作为候选池
        synthetic_negatives = np.zeros_like(target_positives)
        target_indices = np.arange(len(target_positives))
        
        print(f"Selecting neighbors using strategy: {neighbor_strategy} and averaging their transfer vectors...")
        for i in range(len(target_positives)):
            candidate_indices = indices[i]
            if neighbor_strategy == 'top':
                selected = candidate_indices[:k]
            elif neighbor_strategy == 'bottom':
                selected = candidate_indices[-k:]
            elif neighbor_strategy == 'middle':
                start = (pool_size - k) // 2
                selected = candidate_indices[start:start + k]
            else:
                raise ValueError("Invalid neighbor_strategy. Choose from 'top', 'middle', or 'bottom'.")
            
            all_selected_indices.append(selected)
            
            k_nearest_transfer_vectors = transfer_vectors[selected]
            avg_transfer_vector = np.mean(k_nearest_transfer_vectors, axis=0)
            synthetic_negatives[i] = target_positives[i] - avg_transfer_vector
    
    all_selected_indices = np.array(all_selected_indices)
    return synthetic_negatives, all_selected_indices, target_indices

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
    os.makedirs(output_dir, exist_ok=True)
    
    # 确保输入数据是float32类型
    train_positive = train_positive.astype(np.float32)
    train_negative = train_negative.astype(np.float32)
    if val_positive is not None:
        val_positive = val_positive.astype(np.float32)
    if val_negative is not None:
        val_negative = val_negative.astype(np.float32)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    assert val_positive is not None and val_negative is not None, "Validation data must be provided"
    
    train_dataset = BradleyTerryDataset(train_positive, train_negative, num_pairs)
    val_dataset = BradleyTerryDataset(val_positive, val_negative, num_pairs)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    input_dim = train_positive.shape[1]
    model = RewardModel(input_dim, hidden_dim, dropout_rate)
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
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
            print(f"Best validation loss: {best_val_loss:.4f}")
            print(f"Best validation accuracy: {best_val_acc:.4f}")
            print(f"Best validation AUROC: {best_val_auroc:.4f}")
            model.load_state_dict(best_model_state)
            break
    
    if patience_counter < early_stopping_patience and best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("Loading best model from training")
    
    torch.save(best_model_state, os.path.join(output_dir, "reward_model.pt"))
    print(f"Best model saved to {os.path.join(output_dir, 'reward_model.pt')}")
    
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
    
    # 确保输入数据是float32类型
    test_positive = test_positive.astype(np.float32)
    test_negative = test_negative.astype(np.float32)
    
    assert len(test_positive) == len(test_negative), "Test set must have equal number of positive and negative examples"
    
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
    plt.title('Reward Model Test Set Reward Distribution')
    plt.legend()
    plt.savefig(f'{output_dir}/reward_distribution.png', dpi=300)
    
    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, label=f'AUROC = {auroc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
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
    
    print(f"Evaluation results saved to '{output_dir}/evaluation_results.txt'")
    
    return results

def evaluate_best_of_n(model, test_features, scores=None, output_dir="best_of_n_results"):
    """
    评估best-of-n的准确率，只关注top1的结果
    
    参数:
        model: 训练好的奖励模型
        test_features: 测试集特征，形状为 [n_samples, n_responses, dim]
        scores: 分数数组，形状为 [n_samples, n_responses]，值为0或1，表示每个响应是否为正例
        output_dir: 输出目录
    
    返回:
        results: 包含评估指标的字典
    """
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    # 确保输入数据是float32类型
    test_features = test_features.astype(np.float32)
    
    n_samples, n_responses, feature_dim = test_features.shape
    print(f"样本数: {n_samples}, 每个样本的响应数: {n_responses}, 特征维度: {feature_dim}")
    
    if scores is None:
        print("未提供scores，假设每个样本的第一个响应是正例，其余是负例")
        scores = np.zeros((n_samples, n_responses), dtype=int)
        scores[:, 0] = 1
    else:
        print(f"使用提供的scores，形状: {scores.shape}")
    
    all_rewards = []
    
    print("计算所有响应的奖励值...")
    for i in tqdm(range(n_samples)):
        sample_rewards = []
        for j in range(n_responses):
            feature = test_features[i, j]
            with torch.no_grad():
                reward = model(torch.tensor(feature, dtype=torch.float32).unsqueeze(0).to(device)).item()
            sample_rewards.append(reward)
        all_rewards.append(sample_rewards)
    
    all_rewards = np.array(all_rewards)
    
    n = 1
    print(f"评估 best-of-{n}...")
    
    correct_count = 0
    for i in range(n_samples):
        sample_rewards = all_rewards[i]
        sample_scores = scores[i]
        reward_score_pairs = list(zip(sample_rewards, sample_scores))
        sorted_pairs = sorted(reward_score_pairs, key=lambda x: x[0], reverse=True)
        top_n = sorted_pairs[:n]
        if any(score == 1 for _, score in top_n):
            correct_count += 1
    
    accuracy = correct_count / n_samples
    
    results = {
        'accuracy': accuracy,
        'correct_count': correct_count,
        'total_count': n_samples
    }
    
    with open(f'{output_dir}/best_of_n_results.txt', 'w') as f:
        f.write("Best-of-N 准确率评估\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Best-of-{n}:\n")
        f.write(f"  准确率: {accuracy:.4f}\n")
        f.write(f"  正确数量: {correct_count} / {n_samples}\n")
    
    print(f"Best-of-N 评估结果已保存到 '{output_dir}/best_of_n_results.txt'")
    print(f"Best-of-{n} 准确率: {accuracy:.4f}")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Synthetic MLP Evaluation with Best-of-N')
    parser.add_argument('--seed', type=int, default=100, help='Random seed')
    parser.add_argument('--k', type=int, default=1, help='Number of neighbors for transfer vector averaging')
    parser.add_argument('--n_known_pairs', type=int, default=1000, help='Number of known positive-negative pairs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden layer dimension')
    parser.add_argument('--dropout_rate', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for synthetic/combined models')
    parser.add_argument('--original_batch_size', type=int, default=32, help='Batch size for original model')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--epochs', type=int, default=10, help='Maximum number of training epochs')
    parser.add_argument('--output_dir', type=str, default=None, help='Custom output directory name (optional)')
    parser.add_argument('--multi_response_features', type=str, default='/nobackup2/taoleitian/rm/embeddings/sft/qwen_base_100k_sft/olympiadbench_multi_response/math_code_embeddings.npy', help='Path to multi-response features file')
    parser.add_argument('--multi_response_scores', type=str, default='/nobackup2/taoleitian/rm/embeddings/sft/qwen_base_100k_sft/olympiadbench_multi_response/math_code_scores.npy', help='Path to multi-response scores file')
    parser.add_argument('--skip_training', action='store_true', help='Skip training and only perform evaluation')
    parser.add_argument('--model_path', type=str, default=None, help='Path to the trained model (only used if skip_training is True)')
    # 新增邻居选择策略参数
    parser.add_argument('--neighbor_strategy', type=str, default='top', choices=['top', 'middle', 'bottom'], help='Neighbor selection strategy for synthetic negative synthesis')
    # 新增百分位数参数
    parser.add_argument('--percentile', type=float, default=None, help='Percentile (0-100) for neighbor selection. If provided, overrides neighbor_strategy.')
    # 新增多百分位参数
    parser.add_argument('--percentiles', type=str, default=None, 
                        help='Comma-separated list of percentiles (0-100) for neighbor selection. '
                             'Example: "0,25,50,75,100". If provided, overrides percentile and neighbor_strategy.')
    # 新增训练样本数量参数
    parser.add_argument('--train_samples_k', type=int, default='100', 
                        help='Number of training samples to use in thousands (k). For example, 10 means use first 10k samples.')
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    k_neighbors = args.k
    n_known_pairs = args.n_known_pairs
    
    if args.output_dir:
        output_dir = args.output_dir
    else:
        # 如果使用百分位数，将其包含在输出目录名中
        if args.percentiles is not None:
            percentiles_str = args.percentiles.replace(',', '_')
            output_dir = f"synthetic_mlp_results_seed{args.seed}_k{args.k}_pairs{args.n_known_pairs}_percentiles{percentiles_str}"
        elif args.percentile is not None:
            output_dir = f"synthetic_mlp_results_seed{args.seed}_k{args.k}_pairs{args.n_known_pairs}_percentile{args.percentile}"
        else:
            output_dir = f"synthetic_mlp_results_seed{args.seed}_k{args.k}_pairs{args.n_known_pairs}"
        
        # 如果指定了训练样本数量，将其添加到输出目录名中
        if args.train_samples_k is not None:
            output_dir += f"_train{args.train_samples_k}k"
    
    os.makedirs(output_dir, exist_ok=True)
    
    best_of_n_dir = os.path.join(output_dir, "best_of_n_results")
    os.makedirs(best_of_n_dir, exist_ok=True)
    
    with open(f'{output_dir}/experiment_config.txt', 'w') as f:
        f.write("Experiment Configuration\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Random seed: {args.seed}\n")
        f.write(f"Known pairs: {n_known_pairs}\n")
        f.write("Target positives: All remaining samples after excluding known pairs\n")
        if args.percentiles is not None:
            f.write(f"Neighbor selection: Using multiple percentiles: {args.percentiles}\n")
        elif args.percentile is not None:
            f.write(f"Neighbor selection: Using {args.percentile}th percentile\n")
        else:
            f.write(f"Neighbor selection: {args.neighbor_strategy}\n")
        f.write(f"Number of neighbors to average: {k_neighbors}\n")
        f.write(f"Model architecture: MLP with {args.hidden_dim} hidden units\n")
        f.write(f"Dropout rate: {args.dropout_rate}\n")
        f.write(f"Learning rate: {args.lr}\n")
        f.write(f"Batch size: {args.batch_size} (synthetic/combined), {args.original_batch_size} (original)\n")
        f.write(f"Early stopping patience: {args.patience}\n")
        f.write(f"Maximum epochs: {args.epochs}\n")
        if args.train_samples_k is not None:
            f.write(f"Training samples: {args.train_samples_k}k\n")
        f.write("Validation: Using test set as validation set\n")
        f.write(f"Multi-response features file: {args.multi_response_features}\n")
        f.write(f"Multi-response scores file: {args.multi_response_scores}\n")
        f.write(f"Skip training: {args.skip_training}\n")
        if args.skip_training and args.model_path:
            f.write(f"Model path: {args.model_path}\n")
    
    print("Loading feature files...")
    train_features = np.load('/nobackup2/taoleitian/rm/embeddings/sft/qwen_base_100k_sft/train_100k.npy').astype(np.float32)
    test_features = np.load('/nobackup2/taoleitian/rm/embeddings/sft/qwen_base_100k_sft/test_2k.npy').astype(np.float32)
    
    # 如果指定了训练样本数量，则只使用前n个样本
    if args.train_samples_k is not None:
        train_samples = args.train_samples_k * 1000  # 转换为实际样本数
        if train_samples < len(train_features):
            print(f"Using first {args.train_samples_k}k training samples (total: {train_samples} samples)")
            train_features = train_features[:train_samples]
        else:
            print(f"Requested {args.train_samples_k}k samples, but only {len(train_features)} available. Using all samples.")
    
    print(f"Training set features shape: {train_features.shape}")
    print(f"Test set features shape: {test_features.shape}")
    
    print("Loading multi-response features and scores...")
    multi_response_features = np.load(args.multi_response_features).astype(np.float32)
    multi_response_scores = np.load(args.multi_response_scores)
    print(f"Multi-response features shape: {multi_response_features.shape}")
    print(f"Multi-response scores shape: {multi_response_scores.shape}")
    
    train_positive_features = train_features[:, 0]
    train_negative_features = train_features[:, 1]
    test_positive_features = test_features[:, 0]
    test_negative_features = test_features[:, 1]
    
    print(f"Training set positive features shape: {train_positive_features.shape}")
    print(f"Training set negative features shape: {train_negative_features.shape}")
    print(f"Test set positive features shape: {test_positive_features.shape}")
    print(f"Test set negative features shape: {test_negative_features.shape}")
    
    last_layer_idx = -1
    
    train_positive_last_layer = train_positive_features[:, last_layer_idx, :]
    train_negative_last_layer = train_negative_features[:, last_layer_idx, :]
    test_positive_last_layer = test_positive_features[:, last_layer_idx, :]
    test_negative_last_layer = test_negative_features[:, last_layer_idx, :]
    
    print(f"Using last layer (layer {last_layer_idx}) features for calculation")
    
    print("\nPreparing multi-response data for best-of-n evaluation...")
    if len(multi_response_features.shape) == 4:
        n_samples, n_responses, n_layers, feature_dim = multi_response_features.shape
        multi_response_features_last_layer = multi_response_features[:, :, -1, :]
        print(f"Using last layer features, shape: {multi_response_features_last_layer.shape}")
    else:
        multi_response_features_last_layer = multi_response_features
        feature_dim = multi_response_features_last_layer.shape[2]
    
    if args.skip_training:
        if args.model_path is None:
            raise ValueError("When skip_training is True, model_path must be provided")
        
        print(f"\nSkipping training, loading model from {args.model_path}...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = RewardModel(feature_dim, args.hidden_dim, args.dropout_rate)
        model.to(device)
        model.load_state_dict(torch.load(args.model_path))
        model.eval()
        
        print("\nPerforming Best-of-N evaluation...")
        results = evaluate_best_of_n(
            model,
            multi_response_features_last_layer,
            scores=multi_response_scores,
            output_dir=best_of_n_dir
        )
        
        print("\nEvaluation completed!")
        print(f"Best-of-1 Accuracy: {results['accuracy']:.4f}")
        print(f"Correct count: {results['correct_count']} / {results['total_count']}")
        return
    
    print(f"Selecting {n_known_pairs} samples as known positive-negative pairs...")
    total_samples = len(train_positive_last_layer)
    known_indices = np.random.choice(total_samples, n_known_pairs, replace=False)
    
    known_positives = train_positive_last_layer[known_indices]
    known_negatives = train_negative_last_layer[known_indices]
    
    available_indices = np.setdiff1d(np.arange(total_samples), known_indices)
    target_indices = available_indices
    
    target_positives = train_positive_last_layer[target_indices]
    
    print(f"Selected {len(target_positives)} target positives that need synthetic negatives")
    
    print("Synthesizing negative samples for target positives...")
    # 处理百分位参数
    percentiles = None
    if args.percentiles is not None:
        percentiles = [float(p) for p in args.percentiles.split(',')]
        print(f"Using multiple percentiles: {percentiles}")
    elif args.percentile is not None:
        percentiles = [args.percentile]
        print(f"Using single percentile: {args.percentile}")
    
    synthetic_negatives, nearest_indices, target_indices = synthesize_negatives_from_known_pairs(
        known_positives,
        known_negatives,
        target_positives,
        k=k_neighbors,
        neighbor_strategy=args.neighbor_strategy,
        percentiles=percentiles,
        output_dir=output_dir
    )
    
    # 如果使用了百分位，需要复制对应的正例以匹配生成的多个负例
    if percentiles is not None:
        expanded_target_positives = target_positives[target_indices]
        print(f"Generated {len(synthetic_negatives)} synthetic negatives for {len(target_positives)} target positives")
        print(f"Expanded target positives shape: {expanded_target_positives.shape}")
        print(f"Synthetic negatives shape: {synthetic_negatives.shape}")
    else:
        expanded_target_positives = target_positives
    
    print("\nTraining MLP model with synthetic data only...")
    synthetic_model, synthetic_history, best_val_acc_synthetic, best_val_auroc_synthetic = train_reward_model(
        expanded_target_positives,
        synthetic_negatives,
        val_positive=test_positive_last_layer,
        val_negative=test_negative_last_layer,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout_rate=args.dropout_rate,
        early_stopping_patience=args.patience,
        output_dir=os.path.join(output_dir, "synthetic_model")
    )
    
    print("\nEvaluating MLP model trained with synthetic data only...")
    input_dim = expanded_target_positives.shape[1]
    synthetic_model_eval = RewardModel(input_dim, args.hidden_dim, args.dropout_rate)
    synthetic_model_eval.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    synthetic_model_eval.load_state_dict(torch.load(os.path.join(output_dir, "synthetic_model", "reward_model.pt")))
    
    synthetic_results = evaluate_reward_model(
        synthetic_model_eval,
        test_positive_last_layer,
        test_negative_last_layer,
        os.path.join(output_dir, "synthetic_model")
    )
    
    print("\nPerforming Best-of-N evaluation for synthetic model...")
    synthetic_best_of_n_results = evaluate_best_of_n(
        synthetic_model_eval,
        multi_response_features_last_layer,
        scores=multi_response_scores,
        output_dir=os.path.join(best_of_n_dir, "synthetic_model")
    )
    
    print(f"\nTraining MLP model with original {n_known_pairs} known pairs only...")
    original_model, original_history, best_val_acc_original, best_val_auroc_original = train_reward_model(
        known_positives,
        known_negatives,
        val_positive=test_positive_last_layer,
        val_negative=test_negative_last_layer,
        batch_size=args.original_batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout_rate=args.dropout_rate,
        early_stopping_patience=args.patience,
        output_dir=os.path.join(output_dir, "original_model")
    )
    
    print(f"\nEvaluating MLP model trained with original {n_known_pairs} known pairs only...")
    input_dim = known_positives.shape[1]
    original_model_eval = RewardModel(input_dim, args.hidden_dim, args.dropout_rate)
    original_model_eval.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    original_model_eval.load_state_dict(torch.load(os.path.join(output_dir, "original_model", "reward_model.pt")))
    
    original_results = evaluate_reward_model(
        original_model_eval,
        test_positive_last_layer,
        test_negative_last_layer,
        os.path.join(output_dir, "original_model")
    )
    
    print("\nPerforming Best-of-N evaluation for original model...")
    original_best_of_n_results = evaluate_best_of_n(
        original_model_eval,
        multi_response_features_last_layer,
        scores=multi_response_scores,
        output_dir=os.path.join(best_of_n_dir, "original_model")
    )
    
    print("\nTraining MLP model with combined original and synthetic data...")
    if percentiles is not None:
        combined_positives = np.vstack([known_positives, expanded_target_positives])
        combined_negatives = np.vstack([known_negatives, synthetic_negatives])
    else:
        combined_positives = np.vstack([known_positives, target_positives])
        combined_negatives = np.vstack([known_negatives, synthetic_negatives])
    
    print(f"Combined training data size: {len(combined_positives)} pairs")
    
    combined_model, combined_history, best_val_acc_combined, best_val_auroc_combined = train_reward_model(
        combined_positives,
        combined_negatives,
        val_positive=test_positive_last_layer,
        val_negative=test_negative_last_layer,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout_rate=args.dropout_rate,
        early_stopping_patience=args.patience,
        output_dir=os.path.join(output_dir, "combined_model")
    )
    
    print("\nEvaluating MLP model trained with combined data...")
    input_dim = combined_positives.shape[1]
    combined_model_eval = RewardModel(input_dim, args.hidden_dim, args.dropout_rate)
    combined_model_eval.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    combined_model_eval.load_state_dict(torch.load(os.path.join(output_dir, "combined_model", "reward_model.pt")))
    
    combined_results = evaluate_reward_model(
        combined_model_eval,
        test_positive_last_layer,
        test_negative_last_layer,
        os.path.join(output_dir, "combined_model")
    )
    
    print("\nPerforming Best-of-N evaluation for combined model...")
    combined_best_of_n_results = evaluate_best_of_n(
        combined_model_eval,
        multi_response_features_last_layer,
        scores=multi_response_scores,
        output_dir=os.path.join(best_of_n_dir, "combined_model")
    )
    
    print("\nComparison of Results:")
    print(f"Model trained with {n_known_pairs} known pairs only - Best Accuracy: {best_val_acc_original:.4f}, Best AUROC: {best_val_auroc_original:.4f}")
    print(f"Model trained with synthetic data (neighbor strategy '{args.neighbor_strategy}', k={k_neighbors}) only - Best Accuracy: {best_val_acc_synthetic:.4f}, Best AUROC: {best_val_auroc_synthetic:.4f}")
    print(f"Model trained with combined data - Best Accuracy: {best_val_acc_combined:.4f}, Best AUROC: {best_val_auroc_combined:.4f}")
    
    print("\nBest-of-N Results:")
    print(f"Original model - Best-of-1 Accuracy: {original_best_of_n_results['accuracy']:.4f}")
    print(f"Synthetic model - Best-of-1 Accuracy: {synthetic_best_of_n_results['accuracy']:.4f}")
    print(f"Combined model - Best-of-1 Accuracy: {combined_best_of_n_results['accuracy']:.4f}")
    
    with open(f'{output_dir}/comparison_results.txt', 'w') as f:
        f.write("Comparison of MLP Models\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Experiment Parameters:\n")
        f.write(f"  Seed: {args.seed}\n")
        f.write(f"  Known pairs: {n_known_pairs}\n")
        if args.train_samples_k is not None:
            f.write(f"  Training samples: {args.train_samples_k}k\n")
        f.write(f"  Neighbor selection: {args.neighbor_strategy}\n")
        f.write(f"  Number of neighbors: {k_neighbors}\n")
        f.write(f"  Hidden dimension: {args.hidden_dim}\n")
        f.write(f"  Dropout rate: {args.dropout_rate}\n")
        f.write(f"  Learning rate: {args.lr}\n")
        f.write(f"  Batch size: {args.batch_size} (synthetic/combined), {args.original_batch_size} (original)\n")
        f.write(f"  Early stopping patience: {args.patience}\n")
        f.write(f"  Maximum epochs: {args.epochs}\n\n")
        
        f.write(f"Model trained with {n_known_pairs} known pairs only:\n")
        f.write(f"  Best Validation Accuracy: {best_val_acc_original:.4f}\n")
        f.write(f"  Best Validation AUROC: {best_val_auroc_original:.4f}\n")
        f.write(f"  Evaluation Accuracy: {original_results['pair_accuracy']:.4f}\n")
        f.write(f"  Evaluation AUROC: {original_results['auroc']:.4f}\n")
        f.write(f"  Correctly Predicted Pairs: {original_results['correct_pairs']} / {original_results['total_pairs']}\n")
        f.write(f"  Best-of-1 Accuracy: {original_best_of_n_results['accuracy']:.4f}\n\n")
        
        f.write(f"Model trained with synthetic data (strategy '{args.neighbor_strategy}', k={k_neighbors}):\n")
        f.write(f"  Best Validation Accuracy: {best_val_acc_synthetic:.4f}\n")
        f.write(f"  Best Validation AUROC: {best_val_auroc_synthetic:.4f}\n")
        f.write(f"  Evaluation Accuracy: {synthetic_results['pair_accuracy']:.4f}\n")
        f.write(f"  Evaluation AUROC: {synthetic_results['auroc']:.4f}\n")
        f.write(f"  Correctly Predicted Pairs: {synthetic_results['correct_pairs']} / {synthetic_results['total_pairs']}\n")
        f.write(f"  Best-of-1 Accuracy: {synthetic_best_of_n_results['accuracy']:.4f}\n\n")
        
        f.write("Model trained with combined data:\n")
        f.write(f"  Best Validation Accuracy: {best_val_acc_combined:.4f}\n")
        f.write(f"  Best Validation AUROC: {best_val_auroc_combined:.4f}\n")
        f.write(f"  Evaluation Accuracy: {combined_results['pair_accuracy']:.4f}\n")
        f.write(f"  Evaluation AUROC: {combined_results['auroc']:.4f}\n")
        f.write(f"  Correctly Predicted Pairs: {combined_results['correct_pairs']} / {combined_results['total_pairs']}\n")
        f.write(f"  Best-of-1 Accuracy: {combined_best_of_n_results['accuracy']:.4f}\n")
    
    print(f"Comparison results saved to '{output_dir}/comparison_results.txt'")

if __name__ == "__main__":
    main()
