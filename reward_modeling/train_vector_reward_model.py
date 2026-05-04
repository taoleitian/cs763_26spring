import os
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
os.environ['CUDA_VISIBLE_DEVICES'] = "5,6"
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

class VectorRewardModel(nn.Module):
    """
    基于向量的奖励模型，学习两个向量分别表示正例和负例
    """
    def __init__(self, input_dim, train_positive=None, train_negative=None):
        super(VectorRewardModel, self).__init__()
        # 如果提供了训练数据，使用均值初始化
        if train_positive is not None and train_negative is not None:
            # 计算正例和负例的均值
            pos_mean = torch.mean(torch.FloatTensor(train_positive), dim=0)
            neg_mean = torch.mean(torch.FloatTensor(train_negative), dim=0)
            # 使用均值初始化向量
            self.positive_vector = nn.Parameter(pos_mean)
            self.negative_vector = nn.Parameter(neg_mean)
        else:
            # 如果没有提供训练数据，使用随机初始化
            self.positive_vector = nn.Parameter(torch.randn(input_dim))
            self.negative_vector = nn.Parameter(torch.randn(input_dim))
        
    def forward(self, x):
        # 计算输入与正例向量的余弦相似度
        pos_sim = torch.nn.functional.cosine_similarity(x, self.positive_vector.unsqueeze(0), dim=1)
        # 计算输入与负例向量的余弦相似度
        neg_sim = torch.nn.functional.cosine_similarity(x, self.negative_vector.unsqueeze(0), dim=1)
        # 返回相似度之差作为分数
        return pos_sim - neg_sim

def bradley_terry_loss(scores_pos, scores_neg):
    """
    Bradley-Terry模型的损失函数
    """
    # 计算正例相对于负例的偏好概率
    logits = scores_pos - scores_neg
    loss = -torch.mean(torch.log(torch.sigmoid(logits)))
    return loss

def train_vector_reward_model(train_positive, train_negative, val_positive=None, val_negative=None, 
                            epochs=50, lr=1e-4, early_stopping_patience=5, output_dir="vector_reward_model_results"):
    """
    训练基于向量的奖励模型
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 准备训练数据
    if val_positive is None or val_negative is None:
        # 从训练集中划分验证集
        val_ratio = 0.1
        val_pos_size = int(len(train_positive) * val_ratio)
        val_neg_size = int(len(train_negative) * val_ratio)
        
        val_positive = train_positive[-val_pos_size:]
        val_negative = train_negative[-val_neg_size:]
        
        train_positive = train_positive[:-val_pos_size]
        train_negative = train_negative[:-val_neg_size]
    
    # 创建数据集和数据加载器
    train_dataset = TensorDataset(
        torch.FloatTensor(train_positive),
        torch.FloatTensor(train_negative)
    )
    train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
    
    val_dataset = TensorDataset(
        torch.FloatTensor(val_positive),
        torch.FloatTensor(val_negative)
    )
    val_loader = DataLoader(val_dataset, batch_size=512)
    
    # 创建模型，使用训练数据均值初始化
    input_dim = train_positive.shape[1]
    model = VectorRewardModel(input_dim, train_positive, train_negative).to(device)
    
    # 打印初始化向量的统计信息
    print("\n初始化向量统计信息:")
    print(f"正例向量均值: {model.positive_vector.mean().item():.4f}")
    print(f"正例向量标准差: {model.positive_vector.std().item():.4f}")
    print(f"负例向量均值: {model.negative_vector.mean().item():.4f}")
    print(f"负例向量标准差: {model.negative_vector.std().item():.4f}")
    
    # 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练模型
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []
    
    print(f"\n开始训练，共{epochs}个epoch，每个epoch约{len(train_loader)}个batch")
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        
        for pos_inputs, neg_inputs in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            pos_inputs, neg_inputs = pos_inputs.to(device), neg_inputs.to(device)
            
            # 前向传播
            scores_pos = model(pos_inputs)
            scores_neg = model(neg_inputs)
            
            # 计算损失
            loss = bradley_terry_loss(scores_pos, scores_neg)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * pos_inputs.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for pos_inputs, neg_inputs in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                pos_inputs, neg_inputs = pos_inputs.to(device), neg_inputs.to(device)
                
                # 前向传播
                scores_pos = model(pos_inputs)
                scores_neg = model(neg_inputs)
                
                # 计算损失
                loss = bradley_terry_loss(scores_pos, scores_neg)
                
                val_loss += loss.item() * pos_inputs.size(0)
                
                # 计算准确率（正例分数应该大于负例）
                val_correct += torch.sum(scores_pos > scores_neg).item()
                val_total += pos_inputs.size(0)
        
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        val_accuracy = val_correct / val_total
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")
        
        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), f"{output_dir}/best_model.pt")
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # 绘制损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='训练损失')
    plt.plot(val_losses, label='验证损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('训练和验证损失曲线')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{output_dir}/loss_curve.png", dpi=300)
    plt.close()
    
    # 加载最佳模型
    model.load_state_dict(torch.load(f"{output_dir}/best_model.pt"))
    
    return model

def evaluate_vector_reward_model(model, test_positive, test_negative, output_dir="vector_reward_model_results"):
    """
    评估基于向量的奖励模型
    """
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 确保正负例数量相同
    assert len(test_positive) == len(test_negative), "测试集正例和负例数量必须相同"
    
    # 计算成对比较的准确率
    print("计算成对比较的准确率...")
    
    # 计算每对的分数
    pair_correct = 0
    
    # 保存预测值和真值
    all_pos_scores = []
    all_neg_scores = []
    
    for i in tqdm(range(len(test_positive))):
        pos_score = model(torch.FloatTensor(test_positive[i:i+1]).to(device)).item()
        neg_score = model(torch.FloatTensor(test_negative[i:i+1]).to(device)).item()
        
        all_pos_scores.append(pos_score)
        all_neg_scores.append(neg_score)
        
        if pos_score > neg_score:
            pair_correct += 1
    
    pair_accuracy = pair_correct / len(test_positive)
    
    print(f"成对比较准确率: {pair_accuracy:.4f} (基于{len(test_positive)}对样本)")
    
    # 将成对比较结果保存到评估结果文件
    os.makedirs(output_dir, exist_ok=True)
    with open(f'{output_dir}/evaluation_results.txt', 'w') as f:
        f.write(f"成对比较准确率: {pair_accuracy:.4f} (基于{len(test_positive)}对样本)\n")
    
    # 保存预测值和真值
    predictions_data = {
        'positive_scores': all_pos_scores,
        'negative_scores': all_neg_scores,
        'ground_truth': [1] * len(test_positive)  # 正例的真值为1
    }
    
    np.savez(f'{output_dir}/pair_predictions.npz', **predictions_data)
    print(f"成对比较的预测值和真值已保存到 '{output_dir}/pair_predictions.npz'")
    
    return {
        'pair_accuracy': pair_accuracy
    }

def evaluate_best_of_n(model, test_features, scores=None, output_dir="best_of_n_results"):
    """
    评估模型在多响应数据上的准确率，只计算 top1 的准确率
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 获取样本数和每个样本的响应数
    n_samples, n_responses, feature_dim = test_features.shape
    print(f"样本数: {n_samples}, 每个样本的响应数: {n_responses}, 特征维度: {feature_dim}")
    
    # 如果没有提供scores，则假设所有样本的第一个响应是正例，其余是负例
    if scores is None:
        print("未提供scores，假设每个样本的第一个响应是正例，其余是负例")
        scores = np.zeros((n_samples, n_responses), dtype=int)
        scores[:, 0] = 1
    else:
        print(f"使用提供的scores，形状: {scores.shape}")
    
    # 计算baseline：如果始终选择第一个回答的正确率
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
        # 获取该样本的所有响应的真实标签
        sample_scores = scores[i]
        
        # 计算标记为1的响应数量和标记为0的响应数量
        positive_count = np.sum(sample_scores == 1)
        negative_count = np.sum(sample_scores == 0)
        
        # 如果标记为1的响应数量多于标记为0的响应数量，则major vote判断为正确
        if positive_count > negative_count:
            major_vote_correct += 1
            # 随机选择一个标记为1的响应作为预测
            positive_indices = np.where(sample_scores == 1)[0]
            major_vote_idx = np.random.choice(positive_indices)
        else:
            # 随机选择一个标记为0的响应作为预测
            negative_indices = np.where(sample_scores == 0)[0]
            if len(negative_indices) > 0:
                major_vote_idx = np.random.choice(negative_indices)
            else:
                # 如果没有标记为0的响应，随机选择一个响应
                major_vote_idx = np.random.randint(0, n_responses)
        
        major_vote_predictions.append(major_vote_idx)
    
    major_vote_accuracy = major_vote_correct / n_samples
    print(f"Baseline - Major Vote正确率: {major_vote_accuracy:.4f} ({major_vote_correct}/{n_samples})")
    
    # 计算每个样本的每个响应的分数
    all_scores = []
    
    print("计算所有响应的分数...")
    for i in tqdm(range(n_samples)):
        sample_scores = []
        
        for j in range(n_responses):
            # 获取特征
            feature = test_features[i, j]
            
            # 计算分数
            score = model(torch.FloatTensor(feature).unsqueeze(0).to(device)).item()
            sample_scores.append(score)
        
        all_scores.append(sample_scores)
    
    all_scores = np.array(all_scores)
    
    # 只评估 top1 的准确率
    print("评估 top1 准确率...")
    
    correct_count = 0
    top_predictions = []
    best_of_n_results = []  # 保存每个样本的best-of-n结果
    
    for i in range(n_samples):
        # 获取该样本的所有响应的分数和正确标签
        sample_scores = all_scores[i]
        sample_scores_gt = scores[i]
        
        # 找到分数最高的响应的索引
        top_idx = np.argmax(sample_scores)
        top_predictions.append(top_idx)
        
        # 检查该响应是否为正例
        is_correct = sample_scores_gt[top_idx] == 1
        if is_correct:
            correct_count += 1
        
        # 计算该样本中标记为1和标记为0的响应数量
        positive_count = np.sum(sample_scores_gt == 1)
        negative_count = np.sum(sample_scores_gt == 0)
        
        # 保存该样本的best-of-n结果
        sample_result = {
            'sample_id': i,
            'scores': sample_scores.tolist(),
            'scores_gt': sample_scores_gt.tolist(),
            'top_prediction_idx': int(top_idx),
            'is_correct': bool(is_correct),
            'top_score': float(sample_scores[top_idx]),
            'major_vote_idx': int(major_vote_predictions[i]),
            'positive_count': int(positive_count),
            'negative_count': int(negative_count),
            'major_vote_correct': bool(positive_count > negative_count)
        }
        best_of_n_results.append(sample_result)
    
    accuracy = correct_count / n_samples
    
    # 记录结果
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
    
    # 保存准确率结果
    with open(f'{output_dir}/top1_accuracy_results.txt', 'w') as f:
        f.write("Top1 准确率评估\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Top1 准确率: {accuracy:.4f}\n")
        f.write(f"正确数量: {correct_count} / {n_samples}\n\n")
        f.write("Baseline 评估\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"始终选择第一个回答的正确率: {first_answer_accuracy:.4f}\n")
        f.write(f"正确数量: {first_answer_correct} / {n_samples}\n\n")
        f.write(f"Major Vote正确率 (标记为1的响应数量 > 标记为0的响应数量): {major_vote_accuracy:.4f}\n")
        f.write(f"正确数量: {major_vote_correct} / {n_samples}\n")
    
    # 保存预测值和真值
    predictions_data = {
        'all_scores': all_scores,
        'ground_truth_scores': scores,
        'top_predictions': top_predictions,
        'baseline_first_accuracy': first_answer_accuracy,
        'baseline_major_vote_accuracy': major_vote_accuracy,
        'major_vote_predictions': major_vote_predictions
    }
    
    np.savez(f'{output_dir}/best_of_n_predictions.npz', **predictions_data)
    
    # 保存详细的best-of-n结果
    import json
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
    
    print(f"Best-of-N的预测值和真值已保存到 '{output_dir}/best_of_n_predictions.npz'")
    print(f"详细的Best-of-N结果已保存到 '{output_dir}/best_of_n_detailed_results.json'")
    
    print(f"Top1 准确率: {accuracy:.4f} (正确: {correct_count}/{n_samples})")
    print(f"Baseline - 始终选择第一个回答的正确率: {first_answer_accuracy:.4f} ({first_answer_correct}/{n_samples})")
    print(f"Baseline - Major Vote正确率 (标记为1的响应数量 > 标记为0的响应数量): {major_vote_accuracy:.4f} ({major_vote_correct}/{n_samples})")
    print(f"评估结果已保存到 '{output_dir}/top1_accuracy_results.txt'")
    
    return results

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='训练基于向量的奖励模型')
    parser.add_argument('--train_size', type=float, default=10.0, 
                        help='训练样本数量，单位为k (千)。例如：10表示10k个数据，0.1表示100个数据，-1表示使用全部数据。')
    parser.add_argument('--epochs', type=int, default=50, 
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, 
                        help='学习率')
    parser.add_argument('--seed', type=int, default=100,
                        help='随机种子，用于确保实验可重复性')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 设置训练样本数量，单位为k (千)
    train_sample_size = args.train_size
    
    # 创建输出目录，包含训练样本数量信息
    if train_sample_size > 0:
        # 对于整数值，显示为"10k"；对于小数值，显示为"0.1k"
        if train_sample_size.is_integer():
            sample_size_str = f"{int(train_sample_size)}k"
        else:
            sample_size_str = f"{train_sample_size}k"
    else:
        sample_size_str = "all"
    
    output_dir = f"vector_reward_model_results_{sample_size_str}"
    best_of_n_dir = f"best_of_n_results_{sample_size_str}"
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
        f.write(f"训练轮数: {args.epochs}\n")
        f.write(f"学习率: {args.lr}\n")
        f.write(f"训练时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 加载特征
    print("加载特征文件...")
    
    # 加载合并的特征文件
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/base/qwen_base/train_100k.npy").astype(np.float32)
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/base/qwen_base/test_2k.npy").astype(np.float32)
    print(f"测试集特征形状: {test_features.shape}")
    print(f"训练集特征形状: {train_features.shape}")
    
    # 加载多响应测试特征（用于best-of-n评估）
    multi_response_features_file = '/nobackup2/taoleitian/rm/embeddings/base/qwen_base/multi_response/math_code_embeddings.npy'
    multi_response_scores_file = '/nobackup2/taoleitian/rm/embeddings/base/qwen_base/multi_response/math_code_scores.npy'
    
    multi_response_features = np.load(multi_response_features_file)
    multi_response_scores = np.load(multi_response_scores_file)
    
    print(f"多响应测试特征形状: {multi_response_features.shape}")
    print(f"多响应测试分数形状: {multi_response_scores.shape}")
    
    # 从合并特征中分离正例和负例
    # 检查测试特征的维度并相应地处理
    if len(test_features.shape) == 3:  # 形状为 (样本数, 正/负例, 特征维度)
        test_positive_features = test_features[:, 0, :]  # 提取所有测试集正例
        test_negative_features = test_features[:, 1, :]  # 提取所有测试集负例
    elif len(test_features.shape) == 4:  # 形状为 (样本数, 正/负例, 层数, 特征维度)
        test_positive_features = test_features[:, 0, :, :]  # 提取所有测试集正例
        test_negative_features = test_features[:, 1, :, :]  # 提取所有测试集负例
    else:
        raise ValueError(f"不支持的测试特征形状: {test_features.shape}")
    
    # 检查训练特征的维度并相应地处理
    if len(train_features.shape) == 3:  # 形状为 (样本数, 正/负例, 特征维度)
        train_positive_features = train_features[:, 0, :]  # 提取所有训练集正例
        train_negative_features = train_features[:, 1, :]  # 提取所有训练集负例
    elif len(train_features.shape) == 4:  # 形状为 (样本数, 正/负例, 层数, 特征维度)
        train_positive_features = train_features[:, 0, :, :]  # 提取所有训练集正例
        train_negative_features = train_features[:, 1, :, :]  # 提取所有训练集负例
    else:
        raise ValueError(f"不支持的训练特征形状: {train_features.shape}")
    
    # 根据train_sample_size选择训练样本数量
    if train_sample_size > 0:
        # 将k转换为实际样本数
        sample_count = int(train_sample_size * 1000)
        # 确保不超过可用样本数
        sample_count = min(sample_count, train_positive_features.shape[0])
        
        # 随机选择样本而不是取前若干个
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
    
    # 根据特征维度处理最后一层
    if len(test_positive_features.shape) == 3:  # 形状为 (样本数, 层数, 特征维度)
        test_positive_last_layer = test_positive_features[:, last_layer_idx, :]
        test_negative_last_layer = test_negative_features[:, last_layer_idx, :]
    elif len(test_positive_features.shape) == 2:  # 形状为 (样本数, 特征维度)
        test_positive_last_layer = test_positive_features
        test_negative_last_layer = test_negative_features
    else:
        raise ValueError(f"不支持的测试特征形状: {test_positive_features.shape}")
    
    if len(train_positive_features.shape) == 3:  # 形状为 (样本数, 层数, 特征维度)
        train_positive_last_layer = train_positive_features[:, last_layer_idx, :]
        train_negative_last_layer = train_negative_features[:, last_layer_idx, :]
    elif len(train_positive_features.shape) == 2:  # 形状为 (样本数, 特征维度)
        train_positive_last_layer = train_positive_features
        train_negative_last_layer = train_negative_features
    else:
        raise ValueError(f"不支持的训练特征形状: {train_positive_features.shape}")
    
    print(f"使用最后一层特征进行计算")
    
    # 训练奖励模型
    print("\n开始训练基于向量的奖励模型...")
    model = train_vector_reward_model(
        train_positive_last_layer, 
        train_negative_last_layer,
        epochs=args.epochs,
        lr=args.lr,
        output_dir=output_dir
    )
    
    # 评估奖励模型
    print("\n评估奖励模型...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # 传统的成对比较评估
    bt_results = evaluate_vector_reward_model(model, test_positive_last_layer, test_negative_last_layer, output_dir)
    
    # 准备多响应测试数据用于best-of-n评估
    # 将特征reshape为 [n_samples, n_responses, dim]
    print(f"多响应特征原始形状: {multi_response_features.shape}")
    
    # 检查特征的形状，确保正确reshape
    if len(multi_response_features.shape) == 4:
        # 形状为 [n_samples, n_responses, n_layers, dim]
        n_samples, n_responses, n_layers, feature_dim = multi_response_features.shape
        # 使用最后一层特征
        multi_response_features_last_layer = multi_response_features[:, :, -1, :]
        print(f"使用最后一层特征，形状: {multi_response_features_last_layer.shape}")
    else:
        # 形状为 [n_samples, n_responses, dim]
        multi_response_features_last_layer = multi_response_features
    
    # Best-of-N评估
    print("\n进行Best-of-N评估...")
    best_of_n_results = evaluate_best_of_n(model, multi_response_features_last_layer, scores=multi_response_scores, output_dir=best_of_n_dir)
    
    # 打印最终结果
    print("\n最终结果:")
    print(f"奖励模型成对比较准确率: {bt_results['pair_accuracy']:.4f}")
    
    # 打印Top1的准确率结果
    top1_accuracy = best_of_n_results['top1_accuracy']['accuracy']
    print(f"Top1准确率: {top1_accuracy:.4f}")

if __name__ == "__main__":
    main() 