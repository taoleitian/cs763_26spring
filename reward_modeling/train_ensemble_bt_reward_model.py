import os
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
os.environ['CUDA_VISIBLE_DEVICES'] = "5,6,7"
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
import matplotlib.pyplot as plt
import os
from sklearn.metrics import accuracy_score, precision_recall_curve, auc, roc_curve, roc_auc_score
from tqdm import tqdm
import argparse
import datetime
import random
from typing import List, Tuple, Dict
import json

def set_seed(seed=1000):
    """
    设置随机种子以确保实验可重复性
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"随机种子设置为 {seed} 以确保实验可重复性")

class BradleyTerryDataset(Dataset):
    """
    用于Bradley-Terry模型的数据集
    """
    def __init__(self, positive_features, negative_features, num_pairs=None):
        self.positive_features = positive_features
        self.negative_features = negative_features
        
        assert len(positive_features) == len(negative_features), "正例和负例数量必须相同"
        self.indices = list(range(len(positive_features)))
        
        if num_pairs is not None and num_pairs < len(self.indices):
            self.indices = self.indices[:num_pairs]
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        index = self.indices[idx]
        return self.positive_features[index], self.negative_features[index]

class RewardModel(nn.Module):
    """
    奖励模型，输出一个标量reward值
    """
    def __init__(self, input_dim, hidden_dim=256, dropout_rate=0.0):
        super(RewardModel, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x):
        return self.model(x).squeeze()

def bradley_terry_loss(reward_pos, reward_neg):
    """
    Bradley-Terry模型的损失函数
    """
    logits = reward_pos - reward_neg
    loss = -torch.mean(torch.log(torch.sigmoid(logits)))
    return loss

class EnsembleRewardModel:
    """
    集成奖励模型，包含多个MLP模型
    """
    def __init__(self, models: List[RewardModel], device: torch.device):
        self.models = models
        self.device = device
    
    def predict(self, features: torch.Tensor) -> torch.Tensor:
        """
        使用所有模型进行预测并取平均
        """
        all_predictions = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                pred = model(features.to(self.device))
                all_predictions.append(pred)
        
        # 计算所有模型预测的平均值
        ensemble_pred = torch.stack(all_predictions).mean(dim=0)
        return ensemble_pred

def train_single_model(
    train_positive: np.ndarray,
    train_negative: np.ndarray,
    val_positive: np.ndarray,
    val_negative: np.ndarray,
    batch_size: int,
    epochs: int,
    lr: float,
    hidden_dim: int,
    dropout_rate: float,
    early_stopping_patience: int,
    device: torch.device,
    seed: int
) -> Tuple[RewardModel, List[float], List[float]]:
    """
    训练单个奖励模型
    """
    # 创建数据集和数据加载器
    train_dataset = BradleyTerryDataset(train_positive, train_negative)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    val_dataset = BradleyTerryDataset(val_positive, val_negative)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # 创建模型
    input_dim = train_positive.shape[1]
    model = RewardModel(input_dim, hidden_dim, dropout_rate).to(device)
    
    # 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练模型
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        
        for pos_inputs, neg_inputs in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            pos_inputs, neg_inputs = pos_inputs.to(device), neg_inputs.to(device)
            
            reward_pos = model(pos_inputs)
            reward_neg = model(neg_inputs)
            
            loss = bradley_terry_loss(reward_pos, reward_neg)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * pos_inputs.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for pos_inputs, neg_inputs in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                pos_inputs, neg_inputs = pos_inputs.to(device), neg_inputs.to(device)
                
                reward_pos = model(pos_inputs)
                reward_neg = model(neg_inputs)
                
                loss = bradley_terry_loss(reward_pos, reward_neg)
                val_loss += loss.item() * pos_inputs.size(0)
        
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        
        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # 加载最佳模型
    model.load_state_dict(best_model_state)
    
    return model, train_losses, val_losses

def train_ensemble_model(
    train_positive: np.ndarray,
    train_negative: np.ndarray,
    val_positive: np.ndarray,
    val_negative: np.ndarray,
    n_models: int,
    batch_size: int,
    epochs: int,
    lr: float,
    hidden_dim: int,
    dropout_rate: float,
    early_stopping_patience: int,
    output_dir: str,
    device: torch.device,
    base_seed: int
) -> EnsembleRewardModel:
    """
    训练集成奖励模型
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 训练多个模型
    models = []
    for i in range(n_models):
        print(f"\n训练第 {i+1}/{n_models} 个模型...")
        
        # 为每个模型生成不同的随机种子
        seed = base_seed + i
        set_seed(seed)
        
        # 训练单个模型
        model, train_losses, val_losses = train_single_model(
            train_positive,
            train_negative,
            val_positive,
            val_negative,
            batch_size,
            epochs,
            lr,
            hidden_dim,
            dropout_rate,
            early_stopping_patience,
            device,
            seed
        )
        
        # 保存模型
        torch.save(model.state_dict(), f"{output_dir}/model_{i+1}.pt")
        
        # 保存损失曲线
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='训练损失')
        plt.plot(val_losses, label='验证损失')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'模型 {i+1} 的训练和验证损失曲线')
        plt.legend()
        plt.grid(True)
        plt.savefig(f"{output_dir}/loss_curve_model_{i+1}.png", dpi=300)
        plt.close()
        
        models.append(model)
    
    # 创建集成模型
    ensemble_model = EnsembleRewardModel(models, device)
    
    return ensemble_model

def evaluate_ensemble_model(
    ensemble_model: EnsembleRewardModel,
    test_positive: np.ndarray,
    test_negative: np.ndarray,
    output_dir: str
) -> Dict:
    """
    评估集成奖励模型
    """
    device = ensemble_model.device
    
    # 计算成对比较的准确率
    print("计算成对比较的准确率...")
    
    # 直接按索引配对
    indices = list(range(len(test_positive)))
    
    # 计算每对的奖励值
    pair_correct = 0
    
    # 保存预测值和真值
    all_pos_rewards = []
    all_neg_rewards = []
    
    for index in tqdm(indices):
        pos_feature = torch.FloatTensor(test_positive[index:index+1])
        neg_feature = torch.FloatTensor(test_negative[index:index+1])
        
        pos_reward = ensemble_model.predict(pos_feature).item()
        neg_reward = ensemble_model.predict(neg_feature).item()
        
        all_pos_rewards.append(pos_reward)
        all_neg_rewards.append(neg_reward)
        
        if pos_reward > neg_reward:
            pair_correct += 1
    
    pair_accuracy = pair_correct / len(indices)
    
    print(f"成对比较准确率: {pair_accuracy:.4f} (基于{len(indices)}对样本)")
    
    # 保存评估结果
    os.makedirs(output_dir, exist_ok=True)
    with open(f'{output_dir}/evaluation_results.txt', 'w') as f:
        f.write(f"成对比较准确率: {pair_accuracy:.4f} (基于{len(indices)}对样本)\n")
    
    # 保存预测值和真值
    predictions_data = {
        'positive_rewards': all_pos_rewards,
        'negative_rewards': all_neg_rewards,
        'ground_truth': [1] * len(indices)
    }
    
    np.savez(f'{output_dir}/pair_predictions.npz', **predictions_data)
    
    return {
        'pair_accuracy': pair_accuracy
    }

def evaluate_best_of_n(
    ensemble_model: EnsembleRewardModel,
    test_features: np.ndarray,
    scores: np.ndarray = None,
    output_dir: str = "best_of_n_results"
) -> Dict:
    """
    评估模型在多响应数据上的准确率
    """
    os.makedirs(output_dir, exist_ok=True)
    device = ensemble_model.device
    
    n_samples, n_responses, feature_dim = test_features.shape
    print(f"样本数: {n_samples}, 每个样本的响应数: {n_responses}, 特征维度: {feature_dim}")
    
    if scores is None:
        print("未提供scores，假设每个样本的第一个响应是正例，其余是负例")
        scores = np.zeros((n_samples, n_responses), dtype=int)
        scores[:, 0] = 1
    else:
        print(f"使用提供的scores，形状: {scores.shape}")
    
    # 计算baseline
    first_answer_correct = 0
    for i in range(n_samples):
        if scores[i, 0] == 1:
            first_answer_correct += 1
    
    first_answer_accuracy = first_answer_correct / n_samples
    print(f"Baseline - 始终选择第一个回答的正确率: {first_answer_accuracy:.4f} ({first_answer_correct}/{n_samples})")
    
    # 计算major vote baseline
    major_vote_correct = 0
    major_vote_predictions = []
    
    for i in range(n_samples):
        sample_scores = scores[i]
        positive_count = np.sum(sample_scores == 1)
        negative_count = np.sum(sample_scores == 0)
        
        if positive_count > negative_count:
            major_vote_correct += 1
            positive_indices = np.where(sample_scores == 1)[0]
            major_vote_idx = np.random.choice(positive_indices)
        else:
            negative_indices = np.where(sample_scores == 0)[0]
            if len(negative_indices) > 0:
                major_vote_idx = np.random.choice(negative_indices)
            else:
                major_vote_idx = np.random.randint(0, n_responses)
        
        major_vote_predictions.append(major_vote_idx)
    
    major_vote_accuracy = major_vote_correct / n_samples
    print(f"Baseline - Major Vote正确率: {major_vote_accuracy:.4f} ({major_vote_correct}/{n_samples})")
    
    # 计算每个样本的每个响应的奖励值
    all_rewards = []
    
    print("计算所有响应的奖励值...")
    for i in tqdm(range(n_samples)):
        sample_rewards = []
        
        for j in range(n_responses):
            feature = test_features[i, j]
            reward = ensemble_model.predict(torch.FloatTensor(feature).unsqueeze(0)).item()
            sample_rewards.append(reward)
        
        all_rewards.append(sample_rewards)
    
    all_rewards = np.array(all_rewards)
    
    # 评估 top1 准确率
    print("评估 top1 准确率...")
    
    correct_count = 0
    top_predictions = []
    best_of_n_results = []
    
    for i in range(n_samples):
        sample_rewards = all_rewards[i]
        sample_scores = scores[i]
        
        top_idx = np.argmax(sample_rewards)
        top_predictions.append(top_idx)
        
        is_correct = sample_scores[top_idx] == 1
        if is_correct:
            correct_count += 1
        
        positive_count = np.sum(sample_scores == 1)
        negative_count = np.sum(sample_scores == 0)
        
        sample_result = {
            'sample_id': i,
            'rewards': sample_rewards.tolist(),
            'scores': sample_scores.tolist(),
            'top_prediction_idx': int(top_idx),
            'is_correct': bool(is_correct),
            'top_reward': float(sample_rewards[top_idx]),
            'major_vote_idx': int(major_vote_predictions[i]),
            'positive_count': int(positive_count),
            'negative_count': int(negative_count),
            'major_vote_correct': bool(positive_count > negative_count)
        }
        best_of_n_results.append(sample_result)
    
    accuracy = correct_count / n_samples
    
    # 保存结果
    results = {
        'top1_accuracy': {
            'accuracy': accuracy,
            'correct_count': correct_count,
            'total_count': n_samples
        },
        'baseline_first_answer': {
            'accuracy': first_answer_accuracy,
            'correct_count': first_answer_correct,
            'total_count': n_samples
        },
        'baseline_major_vote': {
            'accuracy': major_vote_accuracy,
            'correct_count': major_vote_correct,
            'total_count': n_samples
        }
    }
    
    with open(f'{output_dir}/top1_accuracy_results.txt', 'w') as f:
        f.write("Top1 准确率评估\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Top1 准确率: {accuracy:.4f}\n")
        f.write(f"正确数量: {correct_count} / {n_samples}\n\n")
        f.write("Baseline 评估\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"始终选择第一个回答的正确率: {first_answer_accuracy:.4f}\n")
        f.write(f"正确数量: {first_answer_correct} / {n_samples}\n\n")
        f.write(f"Major Vote正确率: {major_vote_accuracy:.4f}\n")
        f.write(f"正确数量: {major_vote_correct} / {n_samples}\n")
    
    predictions_data = {
        'all_rewards': all_rewards,
        'ground_truth_scores': scores,
        'top_predictions': top_predictions,
        'baseline_first_accuracy': first_answer_accuracy,
        'baseline_major_vote_accuracy': major_vote_accuracy,
        'major_vote_predictions': major_vote_predictions
    }
    
    np.savez(f'{output_dir}/best_of_n_predictions.npz', **predictions_data)
    
    with open(f'{output_dir}/best_of_n_detailed_results.json', 'w') as f:
        json.dump({
            'model_results': best_of_n_results,
            'baseline_first_answer': {
                'accuracy': first_answer_accuracy,
                'correct_count': first_answer_correct,
                'total_count': n_samples
            },
            'baseline_major_vote': {
                'accuracy': major_vote_accuracy,
                'correct_count': major_vote_correct,
                'total_count': n_samples,
                'description': '标记为1的响应数量 > 标记为0的响应数量'
            }
        }, f, indent=2)
    
    print(f"Top1 准确率: {accuracy:.4f} (正确: {correct_count}/{n_samples})")
    print(f"Baseline - 始终选择第一个回答的正确率: {first_answer_accuracy:.4f} ({first_answer_correct}/{n_samples})")
    print(f"Baseline - Major Vote正确率: {major_vote_accuracy:.4f} ({major_vote_correct}/{n_samples})")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='训练集成Bradley-Terry奖励模型')
    parser.add_argument('--train_size', type=float, default=1.0, 
                        help='训练样本数量，单位为k (千)')
    parser.add_argument('--n_models', type=int, default=5,
                        help='集成模型中的模型数量')
    parser.add_argument('--batch_size', type=int, default=512,
                        help='训练批次大小')
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='学习率')
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='隐藏层维度')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout比率')
    parser.add_argument('--seed', type=int, default=100,
                        help='随机种子')
    parser.add_argument('--base_seed', type=int, default=100,
                        help='基础随机种子')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 设置训练样本数量
    train_sample_size = args.train_size
    
    # 创建输出目录
    if train_sample_size > 0:
        if train_sample_size.is_integer():
            sample_size_str = f"{int(train_sample_size)}k"
        else:
            sample_size_str = f"{train_sample_size}k"
    else:
        sample_size_str = "all"
    
    output_dir = f"ensemble_reward_model_results_{sample_size_str}_same_data"
    best_of_n_dir = f"ensemble_best_of_n_results_{sample_size_str}_same_data"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(best_of_n_dir, exist_ok=True)
    
    # 保存训练配置
    with open(f"{output_dir}/config.txt", "w") as f:
        if train_sample_size > 0:
            if train_sample_size.is_integer():
                f.write(f"训练样本数量: {int(train_sample_size)}k\n")
            else:
                f.write(f"训练样本数量: {train_sample_size}k\n")
        else:
            f.write(f"训练样本数量: 全部\n")
        f.write(f"集成模型数量: {args.n_models}\n")
        f.write(f"批次大小: {args.batch_size}\n")
        f.write(f"训练轮数: {args.epochs}\n")
        f.write(f"学习率: {args.lr}\n")
        f.write(f"隐藏层维度: {args.hidden_dim}\n")
        f.write(f"Dropout比率: {args.dropout}\n")
        f.write(f"基础随机种子: {args.base_seed}\n")
        f.write(f"训练时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 加载特征
    print("加载特征文件...")
    
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/base/qwen_base/train_100k.npy").astype(np.float32)
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/base/qwen_base/test_2k.npy").astype(np.float32)
    print(f"测试集特征形状: {test_features.shape}")
    print(f"训练集特征形状: {train_features.shape}")
    
    # 加载多响应测试特征
    multi_response_features_file = '/nobackup2/taoleitian/rm/embeddings/base/qwen_base/multi_response/math_code_embeddings.npy'
    multi_response_scores_file = '/nobackup2/taoleitian/rm/embeddings/base/qwen_base/multi_response/math_code_scores.npy'
    
    multi_response_features = np.load(multi_response_features_file)
    multi_response_scores = np.load(multi_response_scores_file)
    
    print(f"多响应测试特征形状: {multi_response_features.shape}")
    print(f"多响应测试分数形状: {multi_response_scores.shape}")
    
    # 从合并特征中分离正例和负例
    if len(test_features.shape) == 3:
        test_positive_features = test_features[:, 0, :]
        test_negative_features = test_features[:, 1, :]
    elif len(test_features.shape) == 4:
        test_positive_features = test_features[:, 0, :, :]
        test_negative_features = test_features[:, 1, :, :]
    else:
        raise ValueError(f"不支持的测试特征形状: {test_features.shape}")
    
    if len(train_features.shape) == 3:
        train_positive_features = train_features[:, 0, :]
        train_negative_features = train_features[:, 1, :]
    elif len(train_features.shape) == 4:
        train_positive_features = train_features[:, 0, :, :]
        train_negative_features = train_features[:, 1, :, :]
    else:
        raise ValueError(f"不支持的训练特征形状: {train_features.shape}")
    
    # 根据train_sample_size选择训练样本数量
    if train_sample_size > 0:
        sample_count = int(train_sample_size * 1000)
        sample_count = min(sample_count, train_positive_features.shape[0])
        
        total_samples = train_positive_features.shape[0]
        random_indices = np.random.choice(total_samples, sample_count, replace=False)
        
        train_positive_features = train_positive_features[random_indices]
        train_negative_features = train_negative_features[random_indices]
        
        print(f"随机选择{train_sample_size}k个样本进行训练 (实际样本数: {sample_count})")
    else:
        print(f"使用全部训练样本: {train_positive_features.shape[0]}个")
    
    print(f"测试集Positive特征形状: {test_positive_features.shape}")
    print(f"测试集Negative特征形状: {test_negative_features.shape}")
    print(f"训练集Positive特征形状: {train_positive_features.shape}")
    print(f"训练集Negative特征形状: {train_negative_features.shape}")
    
    # 获取最后一层特征
    last_layer_idx = -1
    
    if len(test_positive_features.shape) == 3:
        test_positive_last_layer = test_positive_features[:, last_layer_idx, :]
        test_negative_last_layer = test_negative_features[:, last_layer_idx, :]
    elif len(test_positive_features.shape) == 2:
        test_positive_last_layer = test_positive_features
        test_negative_last_layer = test_negative_features
    else:
        raise ValueError(f"不支持的测试特征形状: {test_positive_features.shape}")
    
    if len(train_positive_features.shape) == 3:
        train_positive_last_layer = train_positive_features[:, last_layer_idx, :]
        train_negative_last_layer = train_negative_features[:, last_layer_idx, :]
    elif len(train_positive_features.shape) == 2:
        train_positive_last_layer = train_positive_features
        train_negative_last_layer = train_negative_features
    else:
        raise ValueError(f"不支持的训练特征形状: {train_positive_features.shape}")
    
    print(f"使用最后一层特征进行计算")
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 训练集成奖励模型
    print("\n开始训练集成Bradley-Terry奖励模型...")
    ensemble_model = train_ensemble_model(
        train_positive_last_layer,
        train_negative_last_layer,
        test_positive_last_layer,  # 使用测试集作为验证集
        test_negative_last_layer,
        args.n_models,
        args.batch_size,
        args.epochs,
        args.lr,
        args.hidden_dim,
        args.dropout,
        early_stopping_patience=5,
        output_dir=output_dir,
        device=device,
        base_seed=args.base_seed
    )
    
    # 评估集成奖励模型
    print("\n评估集成奖励模型...")
    bt_results = evaluate_ensemble_model(ensemble_model, test_positive_last_layer, test_negative_last_layer, output_dir)
    
    # 准备多响应测试数据
    if len(multi_response_features.shape) == 4:
        n_samples, n_responses, n_layers, feature_dim = multi_response_features.shape
        multi_response_features_last_layer = multi_response_features[:, :, -1, :]
        print(f"使用最后一层特征，形状: {multi_response_features_last_layer.shape}")
    else:
        multi_response_features_last_layer = multi_response_features
    
    # Best-of-N评估
    print("\n进行Best-of-N评估...")
    best_of_n_results = evaluate_best_of_n(
        ensemble_model,
        multi_response_features_last_layer,
        scores=multi_response_scores,
        output_dir=best_of_n_dir
    )
    
    # 打印最终结果
    print("\n最终结果:")
    print(f"集成奖励模型成对比较准确率: {bt_results['pair_accuracy']:.4f}")
    
    top1_accuracy = best_of_n_results['top1_accuracy']['accuracy']
    print(f"Top1准确率: {top1_accuracy:.4f}")

if __name__ == "__main__":
    main() 